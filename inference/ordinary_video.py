"""Ordinary videos and photos have no ARKit data. This file works out what the detector needs from SLAM3R's own 3D points:

  tilt    which way is down: most surfaces in a room are level or upright, so the direction that fits that best wins
  lens    the focal length that maps each 3D point back to its pixel
  path    how the camera moved: SLAM3R places the 3D points of a frame's neighbours in that frame's own view, which gives
          the motion between them. Chaining the motions drifts, so frames that show the same place again later are matched
          too, and all motions are then fitted together
  scale   the detector's metres-per-unit guess of every frame, made consistent between frames that share points
"""
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from arkit_dataset import IMG_SIZE, crop_image
from slam3r_3detr import DEPTH_GRID, GRID, SUB, lattice

VIDEO_TYPES = ('.mp4', '.mov', '.m4v', '.avi', '.mkv', '.webm')
PHOTO_TYPES = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
FINE = GRID * SUB


class InputError(ValueError):
    """Something is wrong with the user's file; the message is shown to them."""


# ---------------------------------------------------------------- reading
def read_video(path, every=1.0, max_frames=120):
    """One frame every `every` seconds, cropped for SLAM3R -> (frames (N,224,224,3) RGB, names, was the video cut short)."""
    cap = cv2.VideoCapture(str(path))                      # applies the phone's rotation flag
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 1000 else 30.0
    frames, names, i, cut = [], [], 0, False
    while cap.grab():
        if i / fps >= len(frames) * every - 1e-6:
            if len(frames) == max_frames:
                cut = True
                break
            ok, bgr = cap.retrieve()
            if ok:
                frames.append(crop_image(np.ascontiguousarray(bgr[:, :, ::-1])))
                names.append(f'{i / fps:06.1f}s')
        i += 1
    cap.release()
    if not frames:
        raise InputError(f'could not read the video {Path(path).name}')
    if len(frames) < 3:
        raise InputError(f'the video gives only {len(frames)} frame(s): use a longer video or fewer seconds between frames')
    return np.stack(frames), names, cut


def read_photos(paths, max_frames=120):
    paths = [Path(p) for p in paths]
    if len(paths) < 3:
        raise InputError('at least 3 photos are needed, taken from slightly different spots in the same room')
    frames = []
    for p in paths[:max_frames]:
        try:
            with Image.open(p) as im:
                frames.append(crop_image(np.array(ImageOps.exif_transpose(im).convert('RGB'))))
        except OSError:
            raise InputError(f'could not read {p.name}: use JPG or PNG photos') from None
    return np.stack(frames), [p.stem for p in paths[:max_frames]], len(paths) > max_frames


def neighbours(n):
    """Every frame is processed together with the one before and the one after it (the two nearest, at the ends)."""
    return [(1, 2) if i == 0 else (n - 3, n - 2) if i == n - 1 else (i - 1, i + 1) for i in range(n)]


# ---------------------------------------------------------------- tilt and lens
def fine_grid(pts):
    """(576,16,3) points in token order -> (96,96,3) image order."""
    return pts.reshape(GRID, GRID, SUB, SUB, 3).transpose(0, 2, 1, 3, 4).reshape(FINE, FINE, 3)


def tilt_frame(down):
    """Down direction in the camera -> rotation camera -> gravity frame (as arkit_dataset.gravity_frame)."""
    y = down / np.linalg.norm(down)
    f = np.array([0, 0, 1.0]) - y * y[2]
    z = f / max(np.linalg.norm(f), 1e-9)
    return np.stack([np.cross(y, z), y, z])


_pitch, _roll = (a.ravel() for a in np.meshgrid(np.radians(np.arange(-75, 76, 2.5)), np.radians(np.arange(-20, 21, 2.5)), indexing='ij'))
_DOWN = np.stack([np.sin(_roll) * np.cos(_pitch), np.cos(_roll) * np.cos(_pitch), np.sin(_pitch)], 1)


def find_down(grid, s=3):
    """Down direction in the camera of one (96,96,3) point grid."""
    n = np.cross(grid[:-s:2, s::2] - grid[:-s:2, :-s:2], grid[s::2, :-s:2] - grid[:-s:2, :-s:2]).reshape(-1, 3)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    c = np.clip(np.abs(_DOWN @ n.T), 0, 1)
    fit = lambda angle: np.exp(-(angle / np.radians(6)) ** 2 / 2)
    return _DOWN[int(np.argmax((fit(np.arccos(c)) + fit(np.arcsin(c))).sum(1) - 20 * np.abs(_roll)))]      # cameras are rarely rolled


def find_focal(grids):
    v, u = np.meshgrid(*[lattice(FINE).numpy() - (IMG_SIZE - 1) / 2] * 2, indexing='ij')
    est = []
    for g in grids:
        z = np.maximum(g[..., 2], 1e-6)
        x, y = g[..., 0] / z, g[..., 1] / z
        est.append(np.median((u * x + v * y) / np.maximum(x * x + y * y, 1e-9)))
    return float(np.median(est))


# ---------------------------------------------------------------- camera path
def closest_rotation(M):
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def line_up(A, B, w):
    """Scale c, rotation R and shift t with A = c R B + t, ignoring the worst 30% of the points. Returns c and how badly the
    rest fits, relative to the size of the scene."""
    keep = np.ones(len(A), bool)
    for _ in range(6):
        k = w * keep
        k = k / k.sum()
        ma, mb = k @ A, k @ B
        M = ((A - ma) * k[:, None]).T @ (B - mb)
        R = closest_rotation(M)
        c = max(np.trace(R.T @ M) / (k @ ((B - mb) ** 2).sum(1)), 1e-6)
        r = np.linalg.norm(A - (c * (B - mb) @ R.T + ma), axis=1)
        keep = r <= np.quantile(r, 0.7)
    return c, float(np.median(r) / np.median(np.linalg.norm(A, axis=1)))


_g = lattice(DEPTH_GRID).double()
_uv = torch.stack(torch.meshgrid(_g, _g, indexing='ij')[::-1], -1)                       # pixels of the 28 x 28 points
_px = _uv.reshape(-1, 2).numpy()


def own_points(grid):
    """A frame's own points (96,96,3) at the 28 x 28 pixels where its neighbours store theirs."""
    at = (_uv[None] + 0.5) / (IMG_SIZE / 2) - 1
    return F.grid_sample(torch.from_numpy(grid).double().permute(2, 0, 1)[None], at, align_corners=False)[0].permute(1, 2, 0).reshape(-1, 3).numpy()


def link(points, conf, own, focal):
    """Frame b as frame a sees it (points in a's units) -> dict(R, t: camera b in camera a; c: a's units per b's unit;
    good: share of the points that agree; misfit), or None when the two views don't match."""
    X, w = points.reshape(-1, 3).astype(np.float64), np.log(np.maximum(conf.ravel().astype(np.float64), 1.001))
    m = w >= np.quantile(w, 0.2)
    K = np.array([[focal, 0, (IMG_SIZE - 1) / 2], [0, focal, (IMG_SIZE - 1) / 2], [0, 0, 1]])
    try:
        ok, r, t, inl = cv2.solvePnPRansac(X[m], _px[m], K, None, iterationsCount=200, reprojectionError=3, flags=cv2.SOLVEPNP_SQPNP)
        if not ok or inl is None or len(inl) < 30:
            return None
        r, t = cv2.solvePnPRefineLM(X[m][inl[:, 0]], _px[m][inl[:, 0]], K, None, r, t)
    except cv2.error:
        return None
    R = cv2.Rodrigues(r)[0]
    c, misfit = line_up(X, own, w)
    return dict(R=R.T, t=(-R.T @ t)[:, 0], c=c, good=len(inl) / m.sum(), misfit=misfit)


def loop_candidates(tokens, gap=6, per_frame=2):
    """Frames far apart in time that look alike, best pairs first: [(i, (a, b))], i to be processed together with a and b."""
    d = np.stack([t.mean(0) for t in tokens]).astype(np.float64)
    d -= d.mean(0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    S, n = d @ d.T, len(d)
    S[np.abs(np.subtract.outer(np.arange(n), np.arange(n))) < gap] = -1
    out = []
    for i in np.argsort(-S.max(1)):
        a = int(np.argmax(S[i]))
        s = S[i].copy()
        s[max(0, a - 1):a + 2] = -1                        # the second one from another moment
        b = int(np.argmax(s))
        if S[i, a] < 0.3:
            break
        out.append((int(i), (a, b if s[b] > 0.3 else a)))
    return out[:max(4, n // 3)]


def camera_path(n, links, log_scale, downs):
    """links: [(a, b, link(...))]; log_scale: the detector's log metres-per-unit guesses; downs: down direction of each frame.
    Returns camera -> world matrices (metres, z up), consistent log scales, and the frames that are connected."""
    links = [(a, b, l) for a, b, l in links if l is not None and (l['good'] >= 0.3 if abs(a - b) == 1 else l['good'] >= 0.6 and l['misfit'] < 0.05)]
    # the longest run of frames that hang together
    group = list(range(n))
    find = lambda i: i if group[i] == i else find(group[i])
    for a, b, l in links:
        group[find(a)] = find(b)
    roots = [find(i) for i in range(n)]
    main = max(set(roots), key=roots.count)
    used = [i for i in range(n) if roots[i] == main]
    links, at = [(a, b, l) for a, b, l in links if roots[a] == main], {f: k for k, f in enumerate(used)}
    N = len(used)
    # scales: stay close to the guesses, but frames must agree on the size of the points they share
    rows, rhs = [np.eye(N)], [np.asarray(log_scale, np.float64)[used]]
    for a, b, l in links:
        r = np.zeros((1, N))
        r[0, at[a]], r[0, at[b]] = -3 * l['good'], 3 * l['good']
        rows.append(r)
        rhs.append([3 * l['good'] * np.log(l['c'])])
    log_s = np.linalg.lstsq(np.concatenate(rows), np.concatenate(rhs), rcond=None)[0]
    # first guess: walk through the frames along the most reliable links
    T, todo = {0: np.eye(4)}, sorted(links, key=lambda x: (abs(x[0] - x[1]) > 1, -x[2]['good']))
    rel = [(at[a], at[b], l['R'], l['t'] * np.exp(log_s[at[a]]), l['good']) for a, b, l in todo]
    while len(T) < N:
        for a, b, R, t, _ in rel:
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = R, t
            if a in T and b not in T:
                T[b] = T[a] @ M
                break
            if b in T and a not in T:
                T[a] = T[b] @ np.linalg.inv(M)
                break
    T = refine([T[i] for i in range(N)], rel)
    # one "down" for the whole path: a robust average over the frames
    d = np.array([M[:3, :3] @ downs[f] for M, f in zip(T, used)])
    mean = d.mean(0)
    for _ in range(10):
        mean = (1 / np.maximum(np.linalg.norm(d - mean / np.linalg.norm(mean), axis=1), 0.05)) @ d
    up = -mean / np.linalg.norm(mean)
    x = np.cross(up, [1, 0, 0.3])
    x /= np.linalg.norm(x)
    W = np.eye(4)
    W[:3, :3] = np.stack([x, np.cross(up, x), up])
    return [W @ M for M in T], log_s, used


def refine(T, rel, rounds=30):
    """Adjust all camera poses together so that every link fits as well as possible (Gauss-Newton with robust weights).
    0.7 degrees of rotation count as much as 4 cm, the typical errors of one link."""
    a, b = np.array([r[0] for r in rel]), np.array([r[1] for r in rel])
    Rl, tl, good = np.stack([r[2] for r in rel]), np.stack([r[3] for r in rel]), np.array([r[4] for r in rel])
    R, p, n, m = np.stack([M[:3, :3] for M in T]), np.stack([M[:3, 3] for M in T]), len(T), len(rel)
    sr, st = np.radians(0.7), 0.04
    skew = lambda v: np.stack([np.stack([0 * v[:, 0], -v[:, 2], v[:, 1]], -1), np.stack([v[:, 2], 0 * v[:, 0], -v[:, 0]], -1),
                               np.stack([-v[:, 1], v[:, 0], 0 * v[:, 0]], -1)], 1)
    vec = lambda M: np.stack([cv2.Rodrigues(x)[0][:, 0] for x in M])
    row = np.arange(m)
    for _ in range(rounds):
        # errors in the world frame; small world rotations w and shifts q of every camera are the unknowns
        er = vec(R[b] @ Rl.transpose(0, 2, 1) @ R[a].transpose(0, 2, 1)) / sr
        arm = np.einsum('mij,mj->mi', R[a], tl)
        et = (p[b] - p[a] - arm) / st
        w = np.sqrt(good / (1 + ((er ** 2).sum(1) + (et ** 2).sum(1)) / 9))[:, None]
        J = np.zeros((m, 6, n, 6))
        I = np.eye(3)
        J[row, :3, b, :3], J[row, :3, a, :3] = I / sr, -I / sr
        J[row, 3:, b, 3:], J[row, 3:, a, 3:] = I / st, -I / st
        J[row, 3:, a, :3] += skew(arm) / st
        A = (J * w[:, None, None]).reshape(6 * m, 6 * n)
        e = (np.concatenate([er, et], 1) * w).reshape(-1)
        H = A.T @ A
        H[:6, :6] += 1e6 * np.eye(6)                       # the first camera stays where it is
        step = np.linalg.solve(H + 1e-6 * np.eye(6 * n), -A.T @ e).reshape(n, 6)
        R = np.stack([cv2.Rodrigues(s[:3])[0] @ r for s, r in zip(step, R)])
        p = p + step[:, 3:]
        if np.abs(step).max() < 1e-5:
            break
    out = np.tile(np.eye(4), (n, 1, 1))
    out[:, :3, :3], out[:, :3, 3] = R, p
    return list(out)
