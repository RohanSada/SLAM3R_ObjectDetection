#!/usr/bin/env python3
"""Find 3D boxes in a video of a room with the trained model.

  python inference/infer.py --video my_room.mp4         an ordinary video
  python inference/infer.py --video folder_of_photos    3 or more overlapping photos of one room, in name order
  python inference/infer.py --video 42446137            an ARKitScenes video id: downloaded from Apple (about 40-350 MB)
  python inference/infer.py --video some/42446137.zip   a downloaded ARKitScenes zip, or its unpacked folder

Writes to <out>/<name>/:
  boxes.json    "objects": one box per object, merged over the whole video, in one room-wide frame (metres, z up)
                "frames": the detections of every processed frame, in that frame's camera (x right, y down, z forward)
  frames/       every processed frame with its boxes drawn on it

ARKitScenes videos are prepared exactly as for the published scores, with their ARKit camera poses. For ordinary videos and
photos the camera tilt and path are estimated (ordinary_video.py), so the boxes are less exact. The first run downloads the
weights: SLAM3R (2.1 GB), DINOv2 (0.35 GB) and the trained model (0.39 GB).
"""
import argparse, gc, json, os, sys, tarfile, tempfile, zipfile
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')     # Apple GPUs lack one operation; it runs on the CPU instead
import torch
from torch.utils.data import default_collate

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'dataset_prep'), str(REPO / 'training'), str(REPO / 'inference')]
import arkit_dataset as D
from arkit_eval import fuse_scene
from ordinary_video import (FINE, PHOTO_TYPES, VIDEO_TYPES, InputError, camera_path, find_down, find_focal, fine_grid, line_up, link,
                            loop_candidates, neighbours, own_points, read_photos, read_video, tilt_frame)
from slam3r_3detr import DEPTH_GRID, lattice
from train_3detr import MODES, Triplets, build_model, decode, load_trainable, to_device

MODEL_URL = 'https://github.com/RohanSada/SLAM3R_ObjectDetection/releases/download/v1.0/model.pt'
COLOURS = [tuple(int(c) for c in cv2.applyColorMap(np.uint8([[i * 255 // D.NUM_CLASSES]]), cv2.COLORMAP_HSV)[0, 0][::-1]) for i in range(D.NUM_CLASSES)]
FRAME_SCORE = 0.35                                         # lowest score of a box drawn on a frame
OBJECT_SCORE = 0.2                                         # lowest score of a merged object
ZOOM = 3                                                   # the model sees 224 px; pictures are saved larger


# ---------------------------------------------------------------- model
def get_weights(folder, model=None):
    """Download whatever is missing."""
    from huggingface_hub import snapshot_download
    folder = Path(folder)
    for repo, name in (('siyan824/slam3r_i2p', 'slam3r_i2p'), ('facebook/dinov2-with-registers-base', 'dinov2')):
        if not (folder / name / 'model.safetensors').exists():
            print(f'downloading {repo} to {folder / name}', flush=True)
            snapshot_download(repo, local_dir=folder / name, allow_patterns=['config.json', 'model.safetensors'])
    if model is None:
        model = folder / 'model.pt'
        if not model.exists():
            print(f'downloading the trained model to {model}', flush=True)
            folder.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(MODEL_URL, str(model))
    elif not Path(model).exists():
        raise InputError(f'model not found: {model}')
    return model


def best_device():
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


class RoomDetector:
    """The trained model plus everything around it: `arkit()` for ARKitScenes videos, `ordinary()` for any other frames."""

    def __init__(self, weights, model=None, device=None, batch=0):
        self.dev = device or best_device()
        cuda = self.dev == 'cuda'
        dtype = torch.bfloat16 if cuda and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        self.amp = lambda: torch.autocast(self.dev, dtype=dtype, enabled=cuda)
        self.batch = batch or (16 if cuda else 2)
        ck = torch.load(get_weights(weights, model), map_location='cpu', weights_only=True)
        self.model = build_model(argparse.Namespace(tiny=False, config=ck['config'], weights=weights), 'cpu')
        load_trainable(self.model, ck['model'])
        self.model.to(self.dev).eval()

    def free(self):
        """PyTorch keeps 1-2 GB of unused memory on Apple GPUs, which a computer with 8 GB needs back."""
        if self.dev == 'mps':
            gc.collect()
            torch.mps.synchronize()
            torch.mps.empty_cache()

    def _add(self, res, out, pts, conf, images, R_gc, T_wg, K, names):
        """Store one batch: boxes per frame, and the room's coloured points in the world frame."""
        px = lattice(FINE).numpy()
        for q, p, c, im, s, R, T, k, name in zip(decode(out['main']), pts.cpu().double().numpy(), conf.cpu().numpy(), images,
                                                 out['log_used'].exp().tolist(), R_gc, T_wg, K, names):
            res['frames'].append(dict(name=name, image=im, K=np.asarray(k), labels=q['labels'], scores=q['scores'],
                                      corners=D.gravity_to_cam(q['corners'], R)))
            if T is None:                                  # not connected to the rest of the room
                continue
            keep = c > np.quantile(c, 0.2)                 # the least certain points are mostly edges and windows
            res['points'].append(((fine_grid(p)[keep] * s) @ R.T @ T[:3, :3].T + T[:3, 3]).astype(np.float32))
            res['colours'].append(im[px][:, px][keep])
            res['preds'].append(q)
            res['views'].append(dict(T_wg=T, R_gc=R, K=k))

    def _finish(self, res):
        res['scene'] = fuse_scene(res.pop('preds'), res.pop('views'))
        res['points'], res['colours'] = np.concatenate(res['points']), np.concatenate(res['colours'])
        return res

    @torch.no_grad()
    def arkit(self, video_dir, vid, every=1.0, mode='poses', progress=lambda done, text: None):
        """An unpacked ARKitScenes video, prepared by the dataset builder's own code."""
        res = dict(name=vid, source=f'ARKitScenes ({mode})', warnings=[], preds=[], frames=[], views=[], points=[], colours=[])
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            progress(0, 'Preparing frames')
            entries, _, stats = D.build_video(video_dir, vid, 'val', tmp, need_labels=False, stride=max(1, round(every * 10)))      # 10 frames per second
            if not entries:
                raise InputError(f'no usable frames in video {vid}: {stats["error"] or stats}')
            with open(tmp / 'val.jsonl', 'w') as f:
                f.writelines(json.dumps(e) + '\n' for e in entries)
            with tarfile.open(tmp / 'images_val.tar', 'w') as t:
                for name in ('images', 'depth'):
                    t.add(tmp / name, arcname=name)
            data = Triplets(tmp, 'val', tmp, train=False)
            for i in range(0, len(data), self.batch):
                progress(i / len(data), f'Frame {i + 1} of {len(data)}')
                raw, es = default_collate([data[j] for j in range(i, min(i + self.batch, len(data)))]), entries[i:i + self.batch]
                b = to_device(raw, self.dev)
                with self.amp():
                    f = self.model.features(b)
                    out = self.model.detect(f, b['R_gc'], mode)
                self._add(res, out, f['g']['pts'], f['g']['conf'], raw['images'][:, 1].permute(0, 2, 3, 1).numpy(),
                          [np.array(e['R_gc']) for e in es], [np.array(e['T_wg']) for e in es], [e['K'] for e in es], [e['timestamps'][1] for e in es])
        return self._finish(res)

    @torch.no_grad()
    def ordinary(self, frames, names, cut=False, name='video', progress=lambda done, text: None):
        """What read_video or read_photos returns: frames (N,224,224,3) RGB in the order they were taken, their names, and
        whether some were left out."""
        res = dict(name=name, source='ordinary video or photos (camera estimated)', warnings=[], preds=[], frames=[], views=[], points=[], colours=[])
        if cut:
            res['warnings'].append(f'Only the first {len(frames)} frames were used.')
        n, nb, feats = len(frames), neighbours(len(frames)), []
        x = torch.from_numpy(frames).permute(0, 3, 1, 2)
        for i in range(0, n, self.batch):
            progress(0.75 * i / n, f'Frame {i + 1} of {n}')
            ids = range(i, min(i + self.batch, n))
            b = to_device(dict(images=torch.stack([x[[nb[j][0], j, nb[j][1]]] for j in ids]), K_src=torch.eye(3).repeat(len(ids), 2, 1, 1),
                               T_ref_src=torch.zeros(len(ids), 2, 3, 4), depth=torch.zeros(len(ids), DEPTH_GRID, DEPTH_GRID)), self.dev)
            with self.amp():
                f = self.model.features(b)
            keep = dict(tok=f['tok'], **{k: f['g'][k] for k in ('enc', 'pts', 'centre', 'conf', 'src_pts', 'src_conf')},
                        **({'dino': f['dino']} if f['dino'] is not None else {}))
            feats += [{k: v[j].cpu() for k, v in keep.items()} for j in range(len(ids))]
        del b, f, keep
        self.free()
        progress(0.75, 'Looking for places seen twice')
        grids = [fine_grid(f['pts'].double().numpy()) for f in feats]
        downs, focal, own = [find_down(g) for g in grids], find_focal(grids), [own_points(g) for g in grids]
        links = [(i, j, link(feats[i]['src_pts'][k].numpy(), feats[i]['src_conf'][k].numpy(), own[j], focal))
                 for i in range(n) for k, j in enumerate(nb[i]) if abs(i - j) == 1]
        loops = loop_candidates([f.get('dino', f['enc']).numpy() for f in feats])
        for i in range(0, len(loops), self.batch):
            progress(0.75 + 0.15 * i / len(loops), 'Looking for places seen twice')
            c = loops[i:i + self.batch]
            b = to_device(dict(images=torch.stack([x[[p[0], j, p[1]]] for j, p in c])), self.dev)
            with self.amp():
                g = self.model.backbone.geometry(b['images'])
            for (j, p), pts, src, conf in zip(c, g['pts'].cpu(), g['src_pts'].cpu(), g['src_conf'].cpu()):
                unit = line_up(own[j], own_points(fine_grid(pts.double().numpy())), np.ones(len(own[j])))[0]       # this pass has its own unit
                links += [(j, q, link(src[k].numpy() * unit, conf[k].numpy(), own[q], focal)) for k, q in enumerate(dict.fromkeys(p))]

        def head(R, log_s=None):
            for i in range(0, n, 8):
                c = feats[i:i + 8]
                up = lambda k: torch.stack([f[k] for f in c]).to(self.dev)
                scale = None if log_s is None else (torch.tensor(log_s[i:i + 8], dtype=torch.float32, device=self.dev), torch.ones(len(c), dtype=torch.bool, device=self.dev))
                with self.amp():
                    yield i, c, self.model.head(up('tok'), {k: up(k) for k in ('enc', 'pts', 'centre')},
                                                torch.tensor(np.stack(R[i:i + 8]), dtype=torch.float32, device=self.dev),
                                                up('dino') if 'dino' in c[0] else None, None, scale)

        progress(0.9, 'Finding objects')
        guess = np.concatenate([out['log_s'].cpu().numpy() for _, _, out in head([tilt_frame(d) for d in downs])])
        T_wc, scales, used = camera_path(n, links, guess, downs)
        R_gc, T_wg, log_s = [tilt_frame(d) for d in downs], [None] * n, guess.copy()
        for f, T, s in zip(used, T_wc, scales):
            R_gc[f], T_wg[f], log_s[f] = tilt_frame(T[:3, :3].T @ [0, 0, -1.0]), np.eye(4), s
            T_wg[f][:3, :3], T_wg[f][:3, 3] = T[:3, :3] @ R_gc[f].T, T[:3, 3]
        if len(used) < n:
            res['warnings'].append(f'{n - len(used)} of {n} frames do not overlap enough with the others, so they are left out of the 3D room. '
                                   'Slower movement helps.')
        K = np.array([[focal, 0, (D.IMG_SIZE - 1) / 2], [0, focal, (D.IMG_SIZE - 1) / 2], [0, 0, 1]])
        for i, c, out in head(R_gc, log_s):
            self._add(res, out, torch.stack([f['pts'] for f in c]), torch.stack([f['conf'] for f in c]), frames[i:i + 8], R_gc[i:i + 8], T_wg[i:i + 8],
                      [K] * len(c), names[i:i + 8])
        res['path'] = dict(T_wc=T_wc, used=used, loops=sum(l is not None for a, b, l in links if abs(a - b) > 1))
        return self._finish(res)


# ---------------------------------------------------------------- input
def get_arkit_video(video, downloads, tmp):
    """ARKitScenes video id, zip or folder -> (folder with <id>_frames, video id)."""
    path = Path(video)
    if not path.exists():
        path = Path(downloads) / f'{video}.zip'
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f'downloading video {video} from Apple', flush=True)
            part, errors = path.with_suffix('.part'), []
            for fold in ('Validation', 'Training'):
                rc, err = D.curl(f'{D.ARKIT_URL}/threedod/{fold}/{video}.zip', part)
                if rc == 0 and zipfile.is_zipfile(part):
                    os.replace(part, path)
                    break
                part.unlink(missing_ok=True)
                errors.append(f'{fold}: {err or "incomplete file"}')
            else:
                raise InputError(f'could not download video {video} from the ARKitScenes 3D detection set\n  ' + '\n  '.join(errors))
    if path.is_file():
        with zipfile.ZipFile(path) as z:
            z.extractall(Path(tmp) / 'raw', [n for n in z.namelist() if any(p in n for p in D.KEEP_PARTS) or n.endswith('lowres_wide.traj')])
        path = Path(tmp) / 'raw'
    frames = find_frames_folder(path)
    if frames is None:
        raise InputError(f'no <video id>_frames folder in {video}')
    return frames.parent, frames.name[:-len('_frames')]


def find_frames_folder(path):
    return next((p for p in [path, *sorted(path.rglob('*_frames'))] if p.name.endswith('_frames')), None)


def detect(det, video, out, every=1.0, mode='poses', progress=lambda done, text: None):
    """Choose the right way to process `video` (see the top of this file)."""
    path = Path(video)
    if path.is_file() and path.suffix.lower() in VIDEO_TYPES:
        loaded = read_video(path, every)
    elif path.is_dir() and find_frames_folder(path) is None:
        loaded = read_photos(sorted(p for p in path.iterdir() if p.suffix.lower() in PHOTO_TYPES))
    elif path.is_dir() or zipfile.is_zipfile(path) or (not path.exists() and str(video).isdigit()):
        with tempfile.TemporaryDirectory() as tmp:
            return det.arkit(*get_arkit_video(video, Path(out) / 'downloads', tmp), every, mode, progress)
    else:
        raise InputError(f'not a video, photo folder or ARKitScenes video id: {video}')
    return det.ordinary(*loaded, path.stem, progress)


# ---------------------------------------------------------------- output
def draw(frame, min_score=FRAME_SCORE):
    """The frame (RGB) with its boxes."""
    im = cv2.resize(frame['image'], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
    K = np.array(frame['K'], np.float64)
    K[:2] *= ZOOM
    K[:2, 2] += (ZOOM - 1) / 2
    for c, l, s in zip(frame['corners'], frame['labels'], frame['scores']):
        if s < min_score:
            continue
        im = D.draw_boxes(im, [c], K, color=COLOURS[l], thickness=2)
        uv = D.project(c[c[:, 2] > 0.05], K)
        if len(uv):
            text = f'{D.ARKIT_CLASSES[l]} {s:.2f}'
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            x, y = (int(v) for v in np.clip(uv.min(0), [0, h + 8], [im.shape[1] - w - 8, im.shape[0]]))
            cv2.rectangle(im, (x, y - h - 8), (x + w + 8, y), (40, 40, 40), -1)
            cv2.putText(im, text, (x + 4, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def room_objects(res, min_score=OBJECT_SCORE):
    """The merged objects, best first."""
    s, r = res['scene'], lambda x: np.round(np.asarray(x, np.float64), 3).tolist()
    return [{'class': D.ARKIT_CLASSES[s['labels'][i]], 'score': r(s['scores'][i]), 'center': r(s['world7'][i][:3]), 'size': r(s['world7'][i][3:6]),
             'yaw': r(s['world7'][i][6]), 'corners': r(s['corners'][i])} for i in np.argsort(-s['scores']) if s['scores'][i] >= min_score]


def save_json(res, path, frame_score=FRAME_SCORE, object_score=OBJECT_SCORE):
    r = lambda x: np.round(np.asarray(x, np.float64), 3).tolist()
    frames = [dict(name=f['name'], detections=[{'class': D.ARKIT_CLASSES[l], 'score': r(s), 'center': r(c.mean(0)), 'corners': r(c)}
                                               for l, s, c in zip(f['labels'], f['scores'], f['corners']) if s >= frame_score]) for f in res['frames']]
    with open(path, 'w') as f:
        json.dump(dict(name=res['name'], source=res['source'], units='metres; size = length, width, height; yaw in radians about the vertical axis',
                       objects=room_objects(res, object_score), frames=frames), f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video', required=True, help='video file, photo folder, or ARKitScenes video id / zip / folder')
    p.add_argument('--out', type=Path, default=REPO / 'outputs')
    p.add_argument('--weights', type=Path, default=Path.home() / 'arkit_weights', help='folder for the downloaded weights')
    p.add_argument('--model', type=Path, help='trained model.pt (default: the published one)')
    p.add_argument('--mode', choices=MODES, default='poses', help='ARKitScenes videos only. poses = RGB + ARKit camera poses; '
                   'images = RGB + camera tilt; lidar = poses + metric scale from LiDAR')
    p.add_argument('--every', type=float, default=1.0, help='seconds between processed frames')
    p.add_argument('--score', type=float, default=FRAME_SCORE, help='lowest score of a detection in one frame')
    p.add_argument('--object-score', type=float, default=OBJECT_SCORE, help='lowest score of a merged object')
    p.add_argument('--device', help='cuda, mps (Apple GPU) or cpu; default: the best one available')
    p.add_argument('--batch', type=int, default=0, help='default: 16 on an NVIDIA GPU, 2 otherwise')
    a = p.parse_args()
    if not Path(a.video).exists() and not a.video.isdigit():
        sys.exit(f'not found: {a.video}')
    try:
        det = RoomDetector(a.weights, a.model, a.device, a.batch)
        print(f'running on {det.dev}', flush=True)
        res = detect(det, a.video, a.out, a.every, a.mode)
    except InputError as e:
        sys.exit(str(e))
    out = a.out / res['name']
    (out / 'frames').mkdir(parents=True, exist_ok=True)
    for old in (out / 'frames').glob('*.jpg'):             # pictures of an earlier run of this video
        old.unlink()
    save_json(res, out / 'boxes.json', a.score, a.object_score)
    for f in res['frames']:
        cv2.imwrite(str(out / 'frames' / f"{f['name']}.jpg"), draw(f, a.score)[:, :, ::-1])
    objects = room_objects(res, a.object_score)
    print(f"\n{len(objects)} objects in the room ({res['source']}, {len(res['frames'])} frames):")
    for o in objects:
        print(f"  {o['class']:<13} score {o['score']:.2f}   size {o['size'][0]:.2f} x {o['size'][1]:.2f} x {o['size'][2]:.2f} m")
    for w in res['warnings']:
        print(f'note: {w}')
    print(f"\nsaved {out / 'boxes.json'} and {len(res['frames'])} pictures in {out / 'frames'}")


if __name__ == '__main__':
    main()
