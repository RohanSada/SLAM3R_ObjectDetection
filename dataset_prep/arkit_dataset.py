#!/usr/bin/env python3
"""ARKitScenes -> SLAM3R camera-frame 3D detection dataset, for a Slurm cluster (Rutgers Amarel).

Stages (normally run through arkit.sh):
  plan      choose the videos, write manifest.csv
  download  fetch one zip per video (resumable; run on a login node)
  build     one array task: label its share of the videos (restartable; one .tar + one .json per video)
  merge     check that every video is there, write the final dataset, run the QA checks
  status    show progress

Layout under $ARKIT_ROOT (default /scratch/$USER/arkit):
  raw_zips/<fold>/<video>.zip      Apple's originals (re-downloadable)
  shards/<split>/<video>.tar|json  per-video results
  dataset/                         final: train.jsonl, val.jsonl, images_train.tar, images_val.tar,
                                   scene_gt.json, dataset_info.json, qa_*.png
Zips are never unpacked onto /scratch: a video is ~1,800 small files, i.e. ~9 million for the full dataset.
"""
import argparse, csv, fcntl, io, json, math, os, random, shutil, signal, subprocess, sys, tarfile, tempfile, time, zipfile, zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)                # one process per core; no nested threading

ROOT = Path(os.environ.get('ARKIT_ROOT') or f"/scratch/{os.environ.get('USER', 'me')}/arkit")
ARKIT_URL = os.environ.get('ARKIT_URL', 'https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1')

# ---------------------------------------------------------------- dataset settings (stored in dataset_info.json)
SEED = 42
TRAIN_TRIPLETS_PER_VIDEO = 30   # evenly spread over each video: consecutive triplets are near-duplicates

# Triplet sampling (ARKitScenes lowres frames are 10 fps)
REF_STRIDE_TRAIN = 5        # one reference frame every 0.5 s
REF_STRIDE_VAL   = 10       # one reference frame every 1.0 s
NEIGHBOR_MIN_OFFSET = 2     # frames
NEIGHBOR_MAX_OFFSET = 20    # frames (2 s)
NEIGHBOR_MIN_TRANS  = 0.10  # metres of camera motion that counts as "enough parallax"
NEIGHBOR_MIN_ROT    = 8.0   # degrees
KEEP_EMPTY_TRAIN    = 0.10  # fraction of triplets with no visible object kept for training
KEEP_EMPTY_VAL      = 1.00  # keep all in val (false positives on empty frames must count)
MAX_ABS_PITCH_COS   = 0.35  # skip reference frames looking almost straight up/down

# Visibility filter for a box in a reference frame
MIN_PTS_IN_CROP = 30        # LiDAR points (stride 2) inside the box AND inside the 224 crop
MIN_CROP_FRAC   = 0.5       # share of the box's observed points that fall inside the crop
DEPTH_STRIDE    = 2

IMG_SIZE = 224

# LiDAR depth of the reference frame, sampled on a DEPTH_GRID x DEPTH_GRID grid of the crop (16-bit PNG, millimetres).
# SLAM3R's 3D points have no metric scale; training uses this depth to supervise the scale. Not a model input.
DEPTH_GRID = 28

CONFIG = {k: v for k, v in list(globals().items()) if k.isupper() and isinstance(v, (int, float))}

MISSING_3DOD = {'47334522', '47334523', '42897421', '45261582', '47333152', '47333155',
                '48458535', '48018733', '47429677', '48458541', '42897848', '47895482',
                '47333960', '47430089', '42899148', '42897612', '42899153', '42446164',
                '48018149', '47332198', '47334515', '45663223', '45663226', '45663227'}
KEEP_PARTS = ('/lowres_wide/', '/lowres_depth/', '/lowres_wide_intrinsics/')

# ---------------------------------------------------------------- geometry + labelling
ARKIT_CLASSES = ['cabinet', 'refrigerator', 'shelf', 'stove', 'bed', 'sink', 'washer', 'toilet',
                 'bathtub', 'oven', 'dishwasher', 'fireplace', 'stool', 'chair', 'table',
                 'tv_monitor', 'sofa']
CLS2IDX = {c: i for i, c in enumerate(ARKIT_CLASSES)}
NUM_CLASSES = len(ARKIT_CLASSES)

# corner i has signs (x,y,z) = (bit2, bit1, bit0) -> '-' when the bit is set
CORNER_SIGNS = np.array([[1 - 2 * ((i >> 2) & 1), 1 - 2 * ((i >> 1) & 1), 1 - 2 * (i & 1)]
                         for i in range(8)], dtype=np.float64) * 0.5
BOX_EDGES = [(i, i ^ b) for i in range(8) for b in (1, 2, 4) if i < (i ^ b)]

R_ROT90 = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.float64)  # new cam <- old cam for np.rot90(img, 1)


def norm_label(label):
    for d in (' ', '-', '/'):
        label = label.replace(d, '_')
    return label


def load_poses(traj_path):
    """lowres_wide.traj -> {timestamp(3 decimals): T_wc (camera->world 4x4)}.
    Each line: ts, axis-angle (world->camera rotation), translation (world->camera)."""
    poses = {}
    with open(traj_path) as f:
        for line in f:
            tok = line.split()
            if len(tok) != 7:
                continue
            R, _ = cv2.Rodrigues(np.array(tok[1:4], dtype=np.float64))
            E = np.eye(4)
            E[:3, :3], E[:3, 3] = R, np.array(tok[4:7], dtype=np.float64)
            poses[f'{round(float(tok[0]), 3):.3f}'] = np.linalg.inv(E)
    return poses


def lookup_ts(d, ts):
    for cand in (ts, f'{float(ts) - 0.001:.3f}', f'{float(ts) + 0.001:.3f}'):
        if cand in d:
            return d[cand]
    return None


def find_ts_file(folder, video_id, ts, ext):
    for cand in (ts, f'{float(ts) - 0.001:.3f}', f'{float(ts) + 0.001:.3f}'):
        p = Path(folder) / f'{video_id}_{cand}{ext}'
        if p.exists():
            return p
    return None


def read_pincam(path):
    w, h, fx, fy, cx, cy = np.loadtxt(path)
    return int(w), int(h), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def load_world_boxes(ann_path):
    ann = json.load(open(ann_path))
    if ann.get('skipped'):
        return []
    boxes = []
    for o in ann.get('data', []):
        label = norm_label(o.get('label', ''))
        if label not in CLS2IDX:
            continue
        seg = o['segments']['obbAligned']
        boxes.append(dict(label=label, uid=o.get('uid', ''),
                          center=np.array(seg['centroid'], np.float64).reshape(3),
                          size=np.array(seg['axesLengths'], np.float64).reshape(3),
                          axes=np.array(seg['normalizedAxes'], np.float64).reshape(3, 3)))  # rows = box axes
    return boxes


def obb_corners(center, size, axes):
    """Exact oriented box -> (8,3) corners. axes rows are the box axes (ARKitScenes convention)."""
    return center + (CORNER_SIGNS * size) @ axes


def box7_corners(b):
    """[cx,cy,cz,sx,sy,sz,yaw] (yaw about +y) -> (...,8,3). Works on numpy arrays."""
    b = np.asarray(b, dtype=np.float64)
    local = CORNER_SIGNS * b[..., None, 3:6]
    c, s = np.cos(b[..., 6])[..., None], np.sin(b[..., 6])[..., None]
    x = c * local[..., 0] + s * local[..., 2]
    z = -s * local[..., 0] + c * local[..., 2]
    return np.stack([x, local[..., 1], z], -1) + b[..., None, :3]


def choose_rot_k(T_wc_list):
    """Number of 90° CCW image rotations that makes 'world up' point to the top of the image."""
    scores = np.zeros(4)
    for T in T_wc_list:
        v = T[:3, :3].T @ np.array([0, 0, 1.0])   # world up in camera coords
        for k in range(4):
            scores[k] += -v[1]
            v = R_ROT90 @ v
    return int(np.argmax(scores))


def rotate_frame(img, K, W, H, k):
    """Rotate an image (or depth map) k×90° CCW and update the intrinsics accordingly."""
    for _ in range(k):
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        K = np.array([[fy, 0, cy], [0, fx, W - 1 - cx], [0, 0, 1.0]])
        W, H = H, W
    if img is not None and k:
        img = np.ascontiguousarray(np.rot90(img, k))
    return img, K, W, H


def slam3r_crop_geometry(W, H, size=IMG_SIZE):
    """Exactly what slam3r load_images(size=224) does: resize long edge, center-crop a square."""
    S = max(W, H)
    long_edge = round(size * max(W / H, H / W))
    newW, newH = int(round(W * long_edge / S)), int(round(H * long_edge / S))
    cx, cy = newW // 2, newH // 2
    half = min(cx, cy)
    return newW, newH, (cx - half, cy - half, cx + half, cy + half), long_edge


def crop_image(img_rgb, size=IMG_SIZE):
    H, W = img_rgb.shape[:2]
    newW, newH, box, long_edge = slam3r_crop_geometry(W, H, size)
    interp = Image.LANCZOS if max(W, H) > long_edge else Image.BICUBIC
    return np.asarray(Image.fromarray(img_rgb).resize((newW, newH), interp).crop(box))


def crop_intrinsics(K, W, H, size=IMG_SIZE):
    newW, newH, (x0, y0, _, _), _ = slam3r_crop_geometry(W, H, size)
    sx, sy = newW / W, newH / H
    K2 = K.copy()
    K2[0, 0] *= sx
    K2[1, 1] *= sy
    K2[0, 2] = (K[0, 2] + 0.5) * sx - 0.5 - x0
    K2[1, 2] = (K[1, 2] + 0.5) * sy - 0.5 - y0
    return K2


def crop_depth(depth_m, size=IMG_SIZE, grid=DEPTH_GRID):
    """LiDAR depth (metres, already rotated upright) -> the model's crop, sampled at the centres of a grid x grid
    lattice. uint16 millimetres, 0 = no measurement."""
    H, W = depth_m.shape
    newW, newH, (x0, y0, x1, y1), _ = slam3r_crop_geometry(W, H, size)
    d = cv2.resize(depth_m, (newW, newH), interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1]
    c = ((np.arange(grid) + 0.5) * size / grid).astype(int)
    return np.clip(np.round(d[np.ix_(c, c)] * 1000), 0, 65535).astype(np.uint16)


def gravity_frame(R_cw):
    """Rotation camera -> gravity-aligned camera frame G (y down, z = heading). Returns (R_gc, cos_pitch)."""
    up = R_cw @ np.array([0, 0, 1.0])          # world up expressed in camera coords
    y = -up / np.linalg.norm(up)
    f = np.array([0, 0, 1.0]) - y * y[2]       # optical axis projected on the horizontal plane
    cos_pitch = float(np.linalg.norm(f))
    z = f / max(cos_pitch, 1e-9)
    x = np.cross(y, z)
    return np.stack([x, y, z]), cos_pitch


def box_to_gravity7(center_w, size, axes_w, R_gw, t_gw):
    """World OBB -> [cx,cy,cz,sx,sy,sz,yaw] in G. Canonical form: sx >= sz, yaw in [-pi/2, pi/2)."""
    c = R_gw @ center_w + t_gw
    A = axes_w @ R_gw.T                        # box axes expressed in G (rows)
    iv = int(np.argmax(np.abs(A[:, 1])))       # the most vertical axis is the height
    i1, i2 = [i for i in range(3) if i != iv]
    sx, sy, sz = size[i1], size[iv], size[i2]
    d = A[i1]
    yaw = math.atan2(-d[2], d[0])
    if sz > sx:
        sx, sz, yaw = sz, sx, yaw + math.pi / 2
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    return np.array([c[0], c[1], c[2], sx, sy, sz, yaw])


def backproject(depth_m, K, stride=DEPTH_STRIDE):
    H, W = depth_m.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    d = depth_m[v, u]
    m = d > 0
    u, v, d = u[m], v[m], d[m]
    return np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], 1)


def project(P, K):
    z = np.clip(P[..., 2], 1e-6, None)
    return np.stack([K[0, 0] * P[..., 0] / z + K[0, 2], K[1, 1] * P[..., 1] / z + K[1, 2]], -1)


def rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(np.clip(c, -1, 1)))


def pick_neighbor(T_wc, r, direction):
    best = None
    for off in range(NEIGHBOR_MIN_OFFSET, NEIGHBOR_MAX_OFFSET + 1):
        j = r + direction * off
        if j < 0 or j >= len(T_wc):
            break
        best = j
        dt = np.linalg.norm(T_wc[r][:3, 3] - T_wc[j][:3, 3])
        if dt >= NEIGHBOR_MIN_TRANS or rot_angle_deg(T_wc[r][:3, :3], T_wc[j][:3, :3]) >= NEIGHBOR_MIN_ROT:
            return j
    return best


def build_video(video_dir, video_id, split, out_root, visit_id='NA', need_labels=True, stride=None):
    """Turn one ARKitScenes video into triplet entries. Images go to out_root/images/<video_id>/<ts>.jpg and are
    referenced by that relative path. Returns (entries, scene_gt, stats).
    inference/infer.py uses need_labels=False (a video without annotations is fine) and sets its own stride."""
    video_dir, out_root = Path(video_dir), Path(out_root)
    stats = dict(video_id=video_id, refs=0, kept=0, boxes=0, skip_pitch=0, skip_neighbors=0,
                 skip_files=0, rot_k=0, error='')
    frames_dir = next(video_dir.glob('*_frames'), None)
    ann_path = next(video_dir.glob('*_3dod_annotation.json'), None)
    if frames_dir is None or (need_labels and ann_path is None):
        stats['error'] = 'missing frames/annotation'
        return [], [], stats
    world_boxes = load_world_boxes(ann_path) if ann_path else []
    if need_labels and not world_boxes:
        stats['error'] = 'no usable boxes'
        return [], [], stats
    poses = load_poses(frames_dir / 'lowres_wide.traj')
    rgb_files = sorted((frames_dir / 'lowres_wide').glob('*.png'))
    ts_all = [p.stem[len(video_id) + 1:] for p in rgb_files]
    frames = sorted([(float(ts), ts, lookup_ts(poses, ts)) for ts in ts_all if lookup_ts(poses, ts) is not None])
    if len(frames) < 2 * NEIGHBOR_MIN_OFFSET + 1:
        stats['error'] = 'too few posed frames'
        return [], [], stats
    ts_list = [f[1] for f in frames]
    T_wc = [f[2] for f in frames]
    k = choose_rot_k(T_wc[::5])
    stats['rot_k'] = k
    Rk = np.eye(4)
    Rk[:3, :3] = np.linalg.matrix_power(R_ROT90, k)

    stride = stride or (REF_STRIDE_TRAIN if split == 'train' else REF_STRIDE_VAL)
    keep_empty = KEEP_EMPTY_TRAIN if split == 'train' else KEEP_EMPTY_VAL
    rng = random.Random(int(video_id) if video_id.isdigit() else hash(video_id))
    img_dir = out_root / 'images' / video_id
    img_dir.mkdir(parents=True, exist_ok=True)
    saved, entries = set(), []
    (out_root / 'depth' / video_id).mkdir(parents=True, exist_ok=True)

    def intrinsics(i):
        """Intrinsics of frame i for the rotated 224x224 crop, or None."""
        p = find_ts_file(frames_dir / 'lowres_wide_intrinsics', video_id, ts_list[i], '.pincam')
        if p is None:
            return None
        W0, H0, K0 = read_pincam(p)
        _, K, W, H = rotate_frame(None, K0, W0, H0, k)
        return crop_intrinsics(K, W, H)

    def save_frame(i):
        ts = ts_list[i]
        dst = img_dir / f'{ts}.jpg'
        if ts not in saved and not dst.exists():
            bgr = cv2.imread(str(frames_dir / 'lowres_wide' / f'{video_id}_{ts}.png'), cv2.IMREAD_COLOR)
            rgb, _, _, _ = rotate_frame(bgr[:, :, ::-1], np.eye(3), bgr.shape[1], bgr.shape[0], k)
            Image.fromarray(crop_image(rgb)).save(dst, quality=95)
        saved.add(ts)
        return f'images/{video_id}/{ts}.jpg'

    # whole-scene ground truth (world frame), used by the scene-level evaluation
    scene_gt = [dict(class_name=b['label'], uid=b['uid'],
                     corners=obb_corners(b['center'], b['size'], b['axes']).round(4).tolist()) for b in world_boxes]
    cands = []
    for r in range(NEIGHBOR_MAX_OFFSET // 2, len(frames), stride):
        stats['refs'] += 1
        prev_i, next_i = pick_neighbor(T_wc, r, -1), pick_neighbor(T_wc, r, +1)
        if prev_i is None or next_i is None:
            stats['skip_neighbors'] += 1
            continue
        ts = ts_list[r]
        depth_path = find_ts_file(frames_dir / 'lowres_depth', video_id, ts, '.png')
        pincam = find_ts_file(frames_dir / 'lowres_wide_intrinsics', video_id, ts, '.pincam')
        if depth_path is None or pincam is None:
            stats['skip_files'] += 1
            continue
        W0, H0, K0 = read_pincam(pincam)
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        if depth.shape != (H0, W0):
            depth = cv2.resize(depth, (W0, H0), interpolation=cv2.INTER_NEAREST)
        depth, K, W, H = rotate_frame(depth, K0, W0, H0, k)
        K_crop = crop_intrinsics(K, W, H)

        T_cw = Rk @ np.linalg.inv(T_wc[r])                     # world -> (rotated) camera
        R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]
        R_gc, cos_pitch = gravity_frame(R_cw)
        if cos_pitch < MAX_ABS_PITCH_COS:
            stats['skip_pitch'] += 1
            continue
        R_gw, t_gw = R_gc @ R_cw, R_gc @ t_cw

        pts = backproject(depth, K)
        uv = project(pts, K_crop)
        in_crop = (uv[:, 0] >= -0.5) & (uv[:, 0] < IMG_SIZE - 0.5) & (uv[:, 1] >= -0.5) & (uv[:, 1] < IMG_SIZE - 0.5)

        anns = []
        for b in world_boxes:
            c_cam = R_cw @ b['center'] + t_cw
            if c_cam[2] <= 0.1:
                continue
            axes_cam = b['axes'] @ R_cw.T
            local = (pts - c_cam) @ axes_cam.T
            inside = np.all(np.abs(local) <= b['size'] / 2, axis=1)
            n_full, n_crop = int(inside.sum()), int((inside & in_crop).sum())
            if n_crop < MIN_PTS_IN_CROP or n_crop < MIN_CROP_FRAC * n_full:
                continue
            corners_cam = obb_corners(c_cam, b['size'], axes_cam)
            lo, hi = corners_cam.min(0), corners_cam.max(0)
            anns.append(dict(
                class_name=b['label'], uid=b['uid'],
                center=((lo + hi) / 2).round(4).tolist(),         # camera-frame AABB (baseline format)
                extent=(hi - lo).round(4).tolist(),
                box7=box_to_gravity7(b['center'], b['size'], b['axes'], R_gw, t_gw).round(5).tolist(),
                corners_cam=corners_cam.round(4).tolist(),
                num_pts=n_crop, crop_frac=round(n_crop / max(n_full, 1), 3)))

        if not anns and rng.random() > keep_empty:
            continue
        K_src = [intrinsics(i) for i in (prev_i, next_i)]
        if any(x is None for x in K_src):
            stats['skip_files'] += 1
            continue
        # neighbour camera -> reference camera, metric (from the ARKit poses)
        T_rel = [T_cw @ np.linalg.inv(Rk @ np.linalg.inv(T_wc[i])) for i in (prev_i, next_i)]
        T_gw = np.eye(4)
        T_gw[:3, :3], T_gw[:3, 3] = R_gw, t_gw
        cands.append(((prev_i, r, next_i), crop_depth(depth), dict(
            video_id=video_id, visit_id=visit_id, split=split,
            timestamps=[ts_list[i] for i in (prev_i, r, next_i)], ref_id=1,
            K=K_crop.round(4).tolist(), R_gc=R_gc.round(6).tolist(), rot_k=k,
            T_wg=np.linalg.inv(T_gw).round(6).tolist(),          # gravity frame G -> world (scene-level fusion)
            K_src=[x.round(4).tolist() for x in K_src], T_ref_src=[T[:3].round(6).tolist() for T in T_rel],
            cos_pitch=round(cos_pitch, 4), **{'3d_annotations': anns})))
    stats['candidates'] = len(cands)
    if split == 'train' and len(cands) > TRAIN_TRIPLETS_PER_VIDEO:   # evenly spread: neighbours are near-duplicates
        keep = np.unique(np.linspace(0, len(cands) - 1, TRAIN_TRIPLETS_PER_VIDEO).round().astype(int))
        cands = [cands[i] for i in keep]
    for fr, dep, e in cands:
        dpath = f'depth/{video_id}/{ts_list[fr[1]]}.png'
        Image.fromarray(dep).save(out_root / dpath)
        entries.append(dict(images=[save_frame(i) for i in fr], depth=dpath, **e))
        stats['kept'] += 1
        stats['boxes'] += len(e['3d_annotations'])
    return entries, scene_gt, stats


# ---------------------------------------------------------------- QA
def draw_boxes(img, corners_cam_list, K, color=(0, 255, 0), labels=None, thickness=1, near=0.05):
    """Draw 3D boxes (camera-frame corners) on an image; edges crossing the camera plane are clipped."""
    img = np.ascontiguousarray(img.copy())
    for j, corners in enumerate(corners_cam_list):
        corners = np.asarray(corners, dtype=np.float64)
        drawn = []
        for a, b in BOX_EDGES:
            A, B = corners[a].copy(), corners[b].copy()
            if A[2] < near and B[2] < near:
                continue
            if A[2] < near:
                A = A + (near - A[2]) / (B[2] - A[2]) * (B - A)
            if B[2] < near:
                B = B + (near - B[2]) / (A[2] - B[2]) * (A - B)
            pa, pb = project(np.stack([A, B]), K)
            if not (np.isfinite(pa).all() and np.isfinite(pb).all()) or np.abs(np.r_[pa, pb]).max() > 1e4:
                continue
            cv2.line(img, tuple(int(x) for x in pa.round()), tuple(int(x) for x in pb.round()),
                     color, thickness, cv2.LINE_AA)
            drawn += [pa, pb]
        if labels is not None and drawn:
            p = np.clip(np.min(drawn, 0), 0, img.shape[1] - 30)
            cv2.putText(img, labels[j], (int(p[0]), max(int(p[1]) - 2, 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, color, 1, cv2.LINE_AA)
    return img

def gravity_to_cam(corners_g, R_gc):
    return np.asarray(corners_g) @ np.asarray(R_gc)        # p_c = R_gc^T p_g  (row-vector form)


def dataset_stats(entries, name):
    cls = Counter(a['class_name'] for e in entries for a in e['3d_annotations'])
    nb = [len(e['3d_annotations']) for e in entries]
    depth = [a['box7'][2] for e in entries for a in e['3d_annotations']]
    print(f"{name}: {len(entries)} triplets from {len({e['video_id'] for e in entries})} videos | "
          f"boxes/triplet mean {np.mean(nb):.2f} max {max(nb)} | empty {sum(n == 0 for n in nb)} | "
          f"depth median {np.median(depth):.2f} m (p95 {np.percentile(depth, 95):.2f})")
    return cls


def check_geometry(entries, n=200):
    """Round trip: 7-DoF box in G, mapped back to the camera, must overlap the exact camera-frame box."""
    errs = []
    for e in random.Random(1).sample(entries, min(n, len(entries))):
        R_gc = np.array(e['R_gc'])
        for a in e['3d_annotations']:
            c7 = gravity_to_cam(box7_corners(a['box7']), R_gc)
            cc = np.array(a['corners_cam'])
            # corner order differs; compare as point sets
            d = np.linalg.norm(c7[:, None] - cc[None], axis=-1).min(1).max()
            errs.append(d)
    errs = np.array(errs)
    print(f'7-DoF vs exact box corner mismatch: median {np.median(errs)*100:.2f} cm, '
          f'p99 {np.percentile(errs, 99)*100:.2f} cm  (non-zero only for the few tilted boxes)')
    assert np.median(errs) < 0.01, 'gravity-frame conversion is broken'


def check_world_transform(entries, scene_gt, n=200):
    """Scene-level fusion maps per-frame boxes to the world with T_wg. Check it: each labelled box, taken from
    its gravity frame back to the world, must land on the scene ground truth box with the same uid."""
    errs, gt_cache = [], {}
    for e in random.Random(2).sample(entries, min(n, len(entries))):
        if e['video_id'] not in gt_cache:
            gt_cache[e['video_id']] = {g['uid']: np.array(g['corners']) for g in scene_gt[e['video_id']]}
        T, R = np.array(e['T_wg']), np.array(e['R_gc'])
        for a in e['3d_annotations']:
            if a['uid'] in gt_cache[e['video_id']]:
                cw = (np.array(a['corners_cam']) @ R.T) @ T[:3, :3].T + T[:3, 3]
                gw = gt_cache[e['video_id']][a['uid']]
                errs.append(np.linalg.norm(cw[:, None] - gw[None], axis=-1).min(1).max())
    if errs:
        print(f'frame -> world transform: median corner error {np.median(errs)*100:.2f} cm over {len(errs)} boxes')
        assert np.median(errs) < 0.01, 'T_wg is wrong: scene-level fusion would be meaningless'


# ---------------------------------------------------------------- stage 1: plan
def curl(url, dst, resume=False):
    cmd = ['curl', '-sSfL', '--retry', '5', '--retry-delay', '5', '--connect-timeout', '30',
           '--speed-limit', '1000', '--speed-time', '60', '-o', str(dst)] + (['-C', '-'] if resume else []) + [url]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stderr.strip()[-200:]


def read_manifest():
    path = ROOT / 'manifest.csv'
    if not path.exists():
        sys.exit(f'{path} not found: run the download step first')
    with open(path) as f:
        return list(csv.DictReader(f))


def cmd_plan(a):
    ROOT.mkdir(parents=True, exist_ok=True)
    meta_path = ROOT / 'metadata.csv'
    if not meta_path.exists():
        rc, err = curl(f'{ARKIT_URL}/threedod/metadata.csv', ROOT / 'metadata.csv.part')
        if rc:
            sys.exit(f'could not download metadata.csv: {err}')
        os.replace(ROOT / 'metadata.csv.part', meta_path)
    with open(meta_path) as f:
        meta = [r for r in csv.DictReader(f) if r['video_id'] not in MISSING_3DOD]
    fold = {k: [r for r in meta if r['fold'] == k] for k in ('Training', 'Validation')}
    # The official folds share one venue (visit 381879). Keep it in validation only, so no room is in both splits.
    val_visits = {r['visit_id'] for r in fold['Validation']} - {'NA'}
    leaked = [r['video_id'] for r in fold['Training'] if r['visit_id'] in val_visits]
    fold['Training'] = [r for r in fold['Training'] if r['visit_id'] not in val_visits]
    rows = []
    for name, split, n in (('Training', 'train', a.n_train), ('Validation', 'val', a.n_val)):
        order = sorted(fold[name], key=lambda r: r['video_id'])
        random.Random(SEED).shuffle(order)                     # a smaller n is always a subset of a larger n
        rows += [dict(video_id=r['video_id'], visit_id=r['visit_id'], fold=name, split=split)
                 for r in (order[:n] if n else order)]
    tmp = ROOT / 'manifest.csv.part'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, ['video_id', 'visit_id', 'fold', 'split'])
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, ROOT / 'manifest.csv')
    n = Counter(r['split'] for r in rows)
    print(f"plan: {n['train']} training + {n['val']} validation videos -> {ROOT / 'manifest.csv'}")
    print(f'dropped from training because their venue is in validation: {leaked}')
    print(f"download size: ~{(0.0875 * n['train'] + 0.1128 * n['val']):.0f} GB")


# ---------------------------------------------------------------- stage 2: download
def zip_path(row):
    return ROOT / 'raw_zips' / row['fold'] / f"{row['video_id']}.zip"


def zip_ok(path):
    """The zip's index is readable (so the file is complete) and lists the parts we need."""
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
        return (any(n.endswith('_3dod_annotation.json') for n in names)
                and all(any(p in n for n in names) for p in KEEP_PARTS))
    except (zipfile.BadZipFile, OSError):
        return False


def fetch(row):
    dst = zip_path(row)
    if dst.exists():
        return row, 'have', 0
    part = dst.with_suffix('.zip.part')
    url = f"{ARKIT_URL}/threedod/{row['fold']}/{row['video_id']}.zip"
    rc, err = curl(url, part, resume=part.exists())
    if part.exists() and zip_ok(part):
        os.replace(part, dst)
        return row, 'ok', dst.stat().st_size
    if rc == 23:
        return row, f'cannot write to disk (is your /scratch quota full?): {err}', 0
    if rc in (0, 22, 33, 36):                                  # complete but bad, or not resumable: start over
        part.unlink(missing_ok=True)
    return row, f'curl exit {rc}: {err or "incomplete zip"}', 0


def cmd_download(a):
    rows = read_manifest()
    for f in ('Training', 'Validation'):
        (ROOT / 'raw_zips' / f).mkdir(parents=True, exist_ok=True)
    lock = open(ROOT / '.download.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit('another download is already running for this folder')
    todo = [r for r in rows if not zip_path(r).exists()]
    print(f'{len(rows) - len(todo)} of {len(rows)} videos already downloaded, {len(todo)} to go', flush=True)
    failed = {}
    for attempt in (1, 2):
        if not todo:
            break
        t0, got, failed = time.time(), 0, {}
        with ThreadPoolExecutor(a.streams) as ex:
            futs = [ex.submit(fetch, r) for r in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                row, status, size = fut.result()
                got += size
                if status not in ('ok', 'have'):
                    failed[row['video_id']] = status
                if i % 25 == 0 or i == len(todo):
                    el = time.time() - t0
                    print(f'{i}/{len(todo)} videos | {got / 1e9:.1f} GB | {got / 1e6 / el:.0f} MB/s | '
                          f'{el / 60:.0f} min elapsed, ~{el / i * (len(todo) - i) / 60:.0f} min left | failed {len(failed)}',
                          flush=True)
        todo = [r for r in todo if r['video_id'] in failed]
    if failed:
        print(f'{len(failed)} videos failed; run the same command again to retry them:')
        for v, s in list(failed.items())[:10]:
            print(f'  {v}: {s}')
        sys.exit(1)
    print('all videos downloaded')


# ---------------------------------------------------------------- stage 3: build (one Slurm array task)
def shard_paths(row):
    d = ROOT / 'shards' / row['split']
    return d / f"{row['video_id']}.json", d / f"{row['video_id']}.tar"


def load_shard(row):
    """This video's finished result, or None if it is missing or was built with different settings."""
    js, tar = shard_paths(row)
    try:
        with open(js) as f:
            res = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return res if res['config'] == CONFIG and tar.exists() else None


def build_one(job):
    row, tmp_root = job
    vid = row['video_id']
    if load_shard(row) is not None:
        return vid, 'done before', None
    src = zip_path(row)
    if not src.exists():
        return vid, 'FAILED: zip not downloaded', None
    js, tar = shard_paths(row)
    try:
        with tempfile.TemporaryDirectory(prefix=f'{vid}_', dir=tmp_root) as td:
            td = Path(td)
            with zipfile.ZipFile(src) as z:
                z.extractall(td / 'raw', [m for m in z.namelist() if any(p in m for p in KEEP_PARTS)
                                          or m.endswith(('lowres_wide.traj', '_3dod_annotation.json'))])
            ann = next((td / 'raw').rglob(f'{vid}_3dod_annotation.json'))
            entries, scene_gt, stats = build_video(ann.parent, vid, row['split'], td / 'out', row['visit_id'])
            (td / 'out').mkdir(exist_ok=True)
            with tarfile.open(td / 'images.tar', 'w') as t:
                for p in sorted(p for p in (td / 'out').rglob('*') if p.suffix in ('.jpg', '.png')):
                    t.add(p, arcname=str(p.relative_to(td / 'out')))
            # copy, then rename: a killed job never leaves a half-written result under the final name
            shutil.copyfile(td / 'images.tar', f'{tar}.part')
            os.replace(f'{tar}.part', tar)
            with open(f'{js}.part', 'w') as f:
                json.dump(dict(config=CONFIG, entries=entries, scene_gt=scene_gt, stats=stats), f)
            os.replace(f'{js}.part', js)
        return vid, 'ok', stats
    except (zipfile.BadZipFile, zlib.error, EOFError) as e:
        src.unlink(missing_ok=True)
        return vid, f'FAILED: damaged zip removed ({e}); run download again, then build', None
    except Exception as e:
        return vid, f'FAILED: {type(e).__name__}: {e}', None


def _worker_init():
    signal.signal(signal.SIGTERM, signal.SIG_DFL)              # workers just stop when the pool is terminated


def cmd_build(a):
    # a preempted job gets SIGTERM: leave through the Pool's exit so no worker keeps writing after the clean-up
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    rows = read_manifest()[a.task::a.num_tasks]
    for s in ('train', 'val'):
        (ROOT / 'shards' / s).mkdir(parents=True, exist_ok=True)
    t0, count, failed = time.time(), Counter(), []
    print(f'task {a.task}/{a.num_tasks}: {len(rows)} videos, {a.workers} workers, temporary files in {a.tmp}', flush=True)
    with Pool(a.workers, initializer=_worker_init) as pool:
        for i, (vid, status, st) in enumerate(pool.imap_unordered(build_one, [(r, a.tmp) for r in rows]), 1):
            count[status.split(':')[0]] += 1
            if status.startswith('FAILED'):
                failed.append(vid)
                print(f'  {vid}: {status}', flush=True)
            if i % 20 == 0 or i == len(rows):
                print(f'  {i}/{len(rows)} videos, {time.time() - t0:.0f}s, {dict(count)}', flush=True)
    sys.exit(1 if failed else 0)


# ---------------------------------------------------------------- stage 4: merge + QA
def show_triplets(entries, tar_path, out_png, n=4, seed=0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pool = [e for e in entries if e['3d_annotations']]
    sel = random.Random(seed).sample(pool, min(n, len(pool)))
    fig, axes = plt.subplots(len(sel), 3, figsize=(10, 3.4 * len(sel)), squeeze=False)
    with tarfile.open(tar_path) as t:
        for row, e in zip(axes, sel):
            K, R_gc = np.array(e['K']), np.array(e['R_gc'])
            for v, ax in enumerate(row):
                img = np.asarray(Image.open(io.BytesIO(t.extractfile(e['images'][v]).read())))
                if v == 1:           # reference view: the 7-DoF gravity boxes, projected back into the camera
                    corners = [gravity_to_cam(box7_corners(x['box7']), R_gc) for x in e['3d_annotations']]
                    img = draw_boxes(img, corners, K, labels=[x['class_name'] for x in e['3d_annotations']])
                ax.imshow(img)
                ax.axis('off')
                ax.set_title(('REF ' if v == 1 else '') + f"{e['video_id']} t={e['timestamps'][v]}", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    plt.close(fig)


def cmd_merge(a):
    rows = read_manifest()
    out = ROOT / 'dataset'
    out.mkdir(exist_ok=True)
    (out / 'dataset_info.json').unlink(missing_ok=True)        # written last: its presence means "complete"
    entries, stats, scene_gt, missing = {'train': [], 'val': []}, {'train': [], 'val': []}, {}, []
    for r in rows:
        res = load_shard(r)
        if res is None:
            missing.append(r['video_id'])
            continue
        entries[r['split']] += res['entries']
        stats[r['split']].append(res['stats'])
        if r['split'] == 'val':
            scene_gt[r['video_id']] = res['scene_gt']
    if missing:
        print(f'{len(missing)} of {len(rows)} videos have no result yet: {missing[:10]}')
        if not a.allow_missing:
            sys.exit('not merging an incomplete dataset. Run download and build again (finished videos are skipped).')
    info = dict(created=time.strftime('%Y-%m-%d %H:%M'), config=CONFIG, classes=ARKIT_CLASSES, missing_videos=missing, splits={})
    for s in ('train', 'val'):
        ents = entries[s]
        ents.sort(key=lambda e: (e['video_id'], float(e['timestamps'][1])))
        packed, tar_path = set(), out / f'images_{s}.tar'
        with tarfile.open(f'{tar_path}.part', 'w') as dst:
            for r in (r for r in rows if r['split'] == s and r['video_id'] not in set(missing)):
                with tarfile.open(shard_paths(r)[1]) as t:
                    for m in t:
                        dst.addfile(m, t.extractfile(m))
                        packed.add(m.name)
        os.replace(f'{tar_path}.part', tar_path)
        lost = {p for e in ents for p in e['images'] + [e['depth']]} - packed
        assert not lost, f'{len(lost)} files referenced by {s}.jsonl are not in the tar, e.g. {sorted(lost)[:3]}'
        with open(out / f'{s}.jsonl', 'w') as f:
            for e in ents:
                f.write(json.dumps(e) + '\n')
        errs = Counter(x['error'] for x in stats[s] if x.get('error'))
        tot = lambda k: sum(x.get(k, 0) for x in stats[s])
        print(f"\n{s}: {tot('kept')} triplets (of {tot('candidates')} candidates), {tot('boxes')} boxes, {len(packed)} image + depth files, "
              f'{tar_path.stat().st_size / 1e9:.2f} GB | skipped frames: pitch {tot("skip_pitch")}, neighbours {tot("skip_neighbors")}, '
              f'files {tot("skip_files")} | videos without usable data: {dict(errs)}')
        assert ents, f'{s} split is empty'
        cls = dataset_stats(ents, s)
        info['splits'][s] = dict(videos=len({e['video_id'] for e in ents}), triplets=len(ents), boxes=tot('boxes'),
                                 files=len(packed), boxes_per_class={c: cls[c] for c in ARKIT_CLASSES})
        show_triplets(ents, tar_path, out / f'qa_{s}.png')
    with open(out / 'scene_gt.json', 'w') as f:
        json.dump(scene_gt, f)
    print()
    check_geometry(entries['train'])
    check_world_transform(entries['val'], scene_gt)
    venues = {s: {e['visit_id'] for e in entries[s]} - {'NA'} for s in entries}
    assert not venues['train'] & venues['val'], 'a venue is in both splits'
    print(f"venues: {len(venues['train'])} train, {len(venues['val'])} val, none shared")
    with open(out / 'dataset_info.json', 'w') as f:
        json.dump(info, f, indent=1)
    print(f'\nDATASET READY: {out}')


# ---------------------------------------------------------------- status
def cmd_status(a):
    rows = read_manifest()
    n = len(rows)
    print(f'folder:     {ROOT}')
    print(f'downloaded: {sum(zip_path(r).exists() for r in rows)}/{n} videos')
    print(f'built:      {sum(shard_paths(r)[0].exists() for r in rows)}/{n} videos')
    print(f"dataset:    {'READY' if (ROOT / 'dataset' / 'dataset_info.json').exists() else 'not merged yet'}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('plan')
    p.add_argument('--n-train', type=int, default=0, help='0 = all')
    p.add_argument('--n-val', type=int, default=0, help='0 = all')
    p = sp.add_parser('download')
    p.add_argument('--streams', type=int, default=6)
    p = sp.add_parser('build')
    p.add_argument('--task', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    p.add_argument('--num-tasks', type=int, default=1)
    p.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 2)))
    p.add_argument('--tmp', default=os.environ.get('ARKIT_TMP') or tempfile.gettempdir())
    p = sp.add_parser('merge')
    p.add_argument('--allow-missing', action='store_true')
    sp.add_parser('status')
    args = ap.parse_args()
    globals()[f'cmd_{args.cmd}'](args)
