#!/usr/bin/env python3
"""Find 3D boxes in an ARKitScenes video with the trained model.

  python inference/infer.py --video 42446137            a video id: downloaded from Apple (about 40-350 MB)
  python inference/infer.py --video some/42446137.zip   a downloaded zip, or the unpacked video folder

Writes to <out>/<video id>/:
  boxes.json    "objects": one box per object, merged over the whole video, in the video's world frame (metres, z up)
                "frames": the detections of every processed frame, in that frame's camera (x right, y down, z forward)
  frames/       every processed frame with its boxes drawn on it

Frames are prepared exactly as for the published scores (same code), using the video's ARKit camera poses. The first run
downloads the weights: SLAM3R (2.1 GB), DINOv2 (0.35 GB) and the trained model (0.39 GB).
"""
import argparse, json, os, sys, tarfile, tempfile, zipfile
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')     # Apple GPUs lack one operation; it runs on the CPU instead
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'dataset_prep'), str(REPO / 'training')]
import arkit_dataset as D
from arkit_eval import fuse_scene
from train_3detr import MODES, Triplets, build_model, load_trainable, predict

MODEL_URL = 'https://github.com/RohanSada/SLAM3R_ObjectDetection/releases/download/v1.0/model.pt'
COLOURS = [tuple(int(c) for c in cv2.applyColorMap(np.uint8([[i * 255 // D.NUM_CLASSES]]), cv2.COLORMAP_HSV)[0, 0]) for i in range(D.NUM_CLASSES)]
ZOOM = 3                                                   # the model sees 224 px; pictures are saved larger


def get_weights(folder, model):
    """Download whatever is missing."""
    from huggingface_hub import snapshot_download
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
    elif not model.exists():
        sys.exit(f'model not found: {model}')
    return model


def get_video(video, downloads, tmp):
    """Video id, zip or folder -> (folder with <id>_frames, video id)."""
    path = Path(video)
    if not path.exists():
        if not video.isdigit():
            sys.exit(f'not a file, folder or ARKitScenes video id: {video}')
        path = downloads / f'{video}.zip'
        if not path.exists():
            downloads.mkdir(parents=True, exist_ok=True)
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
                sys.exit(f'could not download video {video} from the ARKitScenes 3D detection set\n  ' + '\n  '.join(errors))
    if path.is_file():
        with zipfile.ZipFile(path) as z:
            z.extractall(tmp / 'raw', [n for n in z.namelist() if any(p in n for p in D.KEEP_PARTS) or n.endswith('lowres_wide.traj')])
        path = tmp / 'raw'
    frames = next((p for p in [path, *sorted(path.rglob('*_frames'))] if p.name.endswith('_frames')), None)
    if frames is None:
        sys.exit(f'no <video id>_frames folder in {video}')
    return frames.parent, frames.name[:-len('_frames')]


def prepare(video_dir, vid, stride, tmp):
    """The dataset builder's own preprocessing, without labels."""
    entries, _, stats = D.build_video(video_dir, vid, 'val', tmp, need_labels=False, stride=stride)
    if not entries:
        sys.exit(f'no usable frames in video {vid}: {stats["error"] or stats}')
    with open(tmp / 'val.jsonl', 'w') as f:
        f.writelines(json.dumps(e) + '\n' for e in entries)
    with tarfile.open(tmp / 'images_val.tar', 'w') as t:
        for name in ('images', 'depth'):
            t.add(tmp / name, arcname=name)
    return Triplets(tmp, 'val', tmp, train=False)


def draw(image, corners_cam, K, labels, scores):
    im = cv2.resize(image, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
    K = np.array(K, np.float64)
    K[:2] *= ZOOM
    K[:2, 2] += (ZOOM - 1) / 2
    for c, l, s in zip(corners_cam, labels, scores):
        im = D.draw_boxes(im, [c], K, color=COLOURS[l], thickness=2)
        uv = D.project(c[c[:, 2] > 0.05], K)
        if len(uv):
            text = f'{D.ARKIT_CLASSES[l]} {s:.2f}'
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            x, y = (int(v) for v in np.clip(uv.min(0), [0, h + 8], [im.shape[1] - w - 8, im.shape[0]]))
            cv2.rectangle(im, (x, y - h - 8), (x + w + 8, y), (40, 40, 40), -1)
            cv2.putText(im, text, (x + 4, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video', required=True, help='ARKitScenes video id, zip file or folder')
    p.add_argument('--out', type=Path, default=REPO / 'outputs')
    p.add_argument('--weights', type=Path, default=Path.home() / 'arkit_weights', help='folder for the SLAM3R and DINOv2 weights')
    p.add_argument('--model', type=Path, help='trained model.pt (default: the published one)')
    p.add_argument('--mode', choices=MODES, default='poses', help='poses = RGB + ARKit camera poses; images = RGB + camera tilt; '
                   'lidar = poses + metric scale from LiDAR')
    p.add_argument('--every', type=float, default=1.0, help='seconds between processed frames')
    p.add_argument('--score', type=float, default=0.35, help='lowest score of a detection in one frame')
    p.add_argument('--object-score', type=float, default=0.2, help='lowest score of a merged object')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', help='cuda, cpu or mps (Apple GPU)')
    p.add_argument('--batch', type=int, default=0, help='default: 16 on a GPU, 2 otherwise')
    a = p.parse_args()
    cuda = a.device == 'cuda'
    dtype = torch.bfloat16 if cuda and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    a.model = get_weights(a.weights, a.model)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data = prepare(*(video := get_video(a.video, a.out / 'downloads', tmp)), max(1, round(a.every * 10)), tmp)     # 10 frames per second
        vid, entries = video[1], data.entries
        print(f'video {vid}: {len(entries)} frames, running on {a.device}', flush=True)
        ck = torch.load(a.model, map_location='cpu', weights_only=True)
        args = argparse.Namespace(tiny=False, config=ck['config'], weights=a.weights, workers=0, eval_batch=a.batch or (16 if cuda else 2))
        model = build_model(args, 'cpu')
        load_trainable(model, ck['model'])
        preds = predict(model.to(a.device), data, range(len(data)), args, a.device,
                        lambda: torch.autocast(a.device, dtype=dtype, enabled=cuda), [a.mode])[a.mode]

        out = a.out / vid
        (out / 'frames').mkdir(parents=True, exist_ok=True)
        for old in (out / 'frames').glob('*.jpg'):         # pictures of an earlier run of this video
            old.unlink()
        r = lambda x: np.round(np.asarray(x, np.float64), 3).tolist()
        frames = []
        for e, q in zip(entries, preds):
            keep = q['scores'] >= a.score
            corners = D.gravity_to_cam(q['corners'][keep], e['R_gc'])
            labels, scores = q['labels'][keep], q['scores'][keep]
            frames.append(dict(timestamp=e['timestamps'][1], detections=[
                {'class': D.ARKIT_CLASSES[l], 'score': r(s), 'center': r(c.mean(0)), 'corners': r(c)} for l, s, c in zip(labels, scores, corners)]))
            image = cv2.imread(str(tmp / e['images'][1]), cv2.IMREAD_COLOR)
            cv2.imwrite(str(out / 'frames' / f"{e['timestamps'][1]}.jpg"), draw(image, corners, e['K'], labels, scores))

    scene = fuse_scene(preds, entries)
    order = [i for i in np.argsort(-scene['scores']) if scene['scores'][i] >= a.object_score]
    objects = [{'class': D.ARKIT_CLASSES[scene['labels'][i]], 'score': r(scene['scores'][i]), 'center': r(scene['world7'][i][:3]),
                'size': r(scene['world7'][i][3:6]), 'yaw': r(scene['world7'][i][6]), 'corners': r(scene['corners'][i])} for i in order]
    with open(out / 'boxes.json', 'w') as f:
        json.dump(dict(video_id=vid, mode=a.mode, units='metres; size = length, width, height; yaw in radians about the vertical axis',
                       objects=objects, frames=frames), f, indent=1)
    print(f'\n{len(objects)} objects in the room:')
    for o in objects:
        print(f"  {o['class']:<13} score {o['score']:.2f}   size {o['size'][0]:.2f} x {o['size'][1]:.2f} x {o['size'][2]:.2f} m")
    print(f"\nsaved {out / 'boxes.json'} and {len(frames)} pictures in {out / 'frames'}")


if __name__ == '__main__':
    main()
