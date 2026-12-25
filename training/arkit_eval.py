"""Evaluation: exact oriented 3D IoU, VOC AP per frame, and per scene after fusing a video's detections with the camera
poses (the way published ARKitScenes numbers are reported)."""
import json
import math
import os
from multiprocessing import get_context

import numpy as np

from arkit_dataset import ARKIT_CLASSES, BOX_EDGES, CLS2IDX, CORNER_SIGNS, IMG_SIZE, NUM_CLASSES

from scipy.spatial import ConvexHull
try:
    from scipy.spatial import QhullError
except ImportError:  # older scipy
    from scipy.spatial.qhull import QhullError

_E0 = np.array([a for a, b in BOX_EDGES])
_E1 = np.array([b for a, b in BOX_EDGES])


def _box_frame(corners):
    c = corners.mean(0)
    e = np.stack([corners[0] - corners[4], corners[0] - corners[2], corners[0] - corners[1]])
    L = np.linalg.norm(e, axis=1)
    return c, e / np.maximum(L[:, None], 1e-12), L


def _inside(P, c, n, L, eps):
    return np.all(np.abs((P - c) @ n.T) <= L / 2 + eps, axis=1)


def _edge_plane_points(corners, c, n, L):
    P0, D = corners[_E0], corners[_E1] - corners[_E0]                 # 12 edges
    n6 = np.concatenate([n, -n])                                       # 6 face planes: n.p <= d
    d6 = n6 @ c + np.concatenate([L, L]) / 2
    denom = D @ n6.T
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (d6[None] - P0 @ n6.T) / denom
    ok = (np.abs(denom) > 1e-12) & (t >= 0) & (t <= 1)
    e_idx, _ = np.nonzero(ok)
    return P0[e_idx] + t[ok][:, None] * D[e_idx]


def iou3d(ca, cb):
    """Exact IoU of two boxes given as (8,3) corners (CORNER_SIGNS order), any orientation."""
    ca, cb = np.asarray(ca, np.float64), np.asarray(cb, np.float64)
    cA, nA, LA = _box_frame(ca)
    cB, nB, LB = _box_frame(cb)
    if np.linalg.norm(cA - cB) > (np.linalg.norm(LA) + np.linalg.norm(LB)) / 2:
        return 0.0
    eps = 1e-3   # 1 mm: stored corners are rounded to 0.1 mm, so exact-zero tolerances would drop vertices
    P = np.concatenate([ca, cb, _edge_plane_points(ca, cB, nB, LB), _edge_plane_points(cb, cA, nA, LA)])
    P = P[_inside(P, cA, nA, LA, eps) & _inside(P, cB, nB, LB, eps)]
    if len(P) < 4:
        return 0.0
    try:
        inter = ConvexHull(P).volume
    except QhullError:
        return 0.0
    return float(min(1.0, inter / (LA.prod() + LB.prod() - inter)))


def iou_matrix(A, B):
    return np.array([[iou3d(a, b) for b in B] for a in A]).reshape(len(A), len(B))


def _image_ious(pg):
    p, g = pg
    out = {}
    for c in np.intersect1d(p['labels'], g['labels']):
        pm, gm = np.where(p['labels'] == c)[0], np.where(g['labels'] == c)[0]
        out[int(c)] = (gm, iou_matrix(p['corners'][pm], g['corners'][gm]))
    return out


def all_ious(preds, gts):
    """Per image: {class: (gt indices, IoU matrix)}."""
    slim = [({k: p[k] for k in ('labels', 'corners')}, {k: g[k] for k in ('labels', 'corners')}) for p, g in zip(preds, gts)]
    n = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
    if n < 2 or len(slim) < 500:
        return [_image_ious(x) for x in slim]
    with get_context('spawn').Pool(n) as pool:
        return pool.map(_image_ious, slim, chunksize=64)


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detections(preds, gts, iou_thrs=(0.25, 0.5), num_classes=NUM_CLASSES, class_names=ARKIT_CLASSES, ious_all=None):
    """preds: per image dict(labels (n,), scores (n,), corners (n,8,3), [box7 (n,7)]).
       gts:   per image dict(labels (m,), corners (m,8,3), box7 (m,7)). All in the gravity frame G.
       VOC protocol (as in ARKitScenes/VoteNet eval): a detection is TP if its best-IoU GT of the
       same class reaches the threshold and that GT is not already taken."""
    if ious_all is None:
        ious_all = all_ious(preds, gts)
    ap = {thr: {} for thr in iou_thrs}
    matches = []                                    # (img, pred_idx, gt_idx) at the lowest threshold
    for c in range(num_classes):
        n_gt = sum(int((g['labels'] == c).sum()) for g in gts)
        if n_gt == 0:
            continue
        dets, ious = [], {}
        for i, (p, g) in enumerate(zip(preds, gts)):
            pm = np.where(p['labels'] == c)[0]
            if c in ious_all[i]:
                ious[i] = ious_all[i][c]
            dets += [(float(p['scores'][j]), i, k, j) for k, j in enumerate(pm)]
        dets.sort(key=lambda x: -x[0])
        for thr in iou_thrs:
            used = {i: np.zeros(len(v[0]), bool) for i, v in ious.items()}
            tp = np.zeros(len(dets))
            for r, (_, i, k, j) in enumerate(dets):
                if i not in ious:
                    continue
                row = ious[i][1][k]
                g = int(np.argmax(row))
                if row[g] >= thr and not used[i][g]:
                    tp[r], used[i][g] = 1, True
                    if thr == iou_thrs[0]:
                        matches.append((i, j, int(ious[i][0][g])))
            tpc, fpc = np.cumsum(tp), np.cumsum(1 - tp)
            ap[thr][c] = voc_ap(tpc / n_gt, tpc / np.maximum(tpc + fpc, 1e-9)) if len(dets) else 0.0
    out = {f'mAP@{thr}': float(np.mean(list(ap[thr].values()))) if ap[thr] else 0.0 for thr in iou_thrs}
    out['per_class'] = {class_names[c]: {f'AP@{thr}': ap[thr][c] for thr in iou_thrs} for c in ap[iou_thrs[0]]}
    # localisation errors of true positives (IoU >= lowest threshold)
    if matches:
        ce, de, rde, se, ye = [], [], [], [], []
        for i, j, g in matches:
            pc, gc = preds[i]['corners'][j].mean(0), gts[i]['corners'][g].mean(0)
            ce.append(np.linalg.norm(pc - gc))
            de.append(abs(np.linalg.norm(pc) - np.linalg.norm(gc)))
            rde.append(de[-1] / max(np.linalg.norm(gc), 1e-6))
            if 'box7' in preds[i]:
                pb, gb = preds[i]['box7'][j], gts[i]['box7'][g]
                dy = abs(pb[6] - gb[6]) % math.pi
                dy, sz = min(dy, math.pi - dy), pb[3:6]
                if dy > math.pi / 4:         # same box with its other side listed first: sizes swapped, yaw off by 90 degrees
                    dy, sz = math.pi / 2 - dy, pb[[5, 4, 3]]
                se.append(np.mean(np.abs(sz - gb[3:6]) / gb[3:6]))
                ye.append(math.degrees(dy))
        out.update({'TP@0.25': len(matches), 'center_err_cm': 100 * float(np.median(ce)),
                    'depth_err_cm': 100 * float(np.median(de)), 'depth_rel_err': float(np.median(rde))})
        if se:
            out.update({'size_rel_err': float(np.median(se)), 'yaw_err_deg': float(np.median(ye))})
    return out


# ---------------------------------------------------------------- scene level
def g7_to_world7(box7, T_wg):
    """(n,7) gravity-frame boxes [c, sx, sy (height), sz, yaw about G's y axis] -> world boxes
    [c_w, length (sx), width (sz), height (sy), yaw about world z]."""
    R, t = T_wg[:3, :3], T_wg[:3, 3]
    c = box7[:, :3] @ R.T + t
    th = box7[:, 6]
    ax = np.stack([np.cos(th), np.zeros_like(th), -np.sin(th)], 1) @ R.T          # the box's x axis in the world
    return np.concatenate([c, box7[:, [3]], box7[:, [5]], box7[:, [4]], np.arctan2(ax[:, 1], ax[:, 0])[:, None]], 1)


def world7_corners(b):
    b = np.asarray(b, np.float64)
    local = CORNER_SIGNS * b[..., None, 3:6]
    c, s = np.cos(b[..., 6])[..., None], np.sin(b[..., 6])[..., None]
    return np.stack([c * local[..., 0] - s * local[..., 1], s * local[..., 0] + c * local[..., 1],
                     local[..., 2]], -1) + b[..., None, :3]


def fuse_boxes(boxes, w):
    """Score-weighted average of world boxes. Yaws are aligned to the best box first (a box is the same after a
    180° turn, and a ~90° difference swaps length and width)."""
    ref = boxes[int(np.argmax(w))]
    out = boxes.copy()
    d = (out[:, 6] - ref[6] + np.pi / 2) % np.pi - np.pi / 2
    swap = np.abs(d) > np.pi / 4
    out[swap, 3], out[swap, 4] = boxes[swap, 4], boxes[swap, 3]
    d[swap] -= np.sign(d[swap]) * np.pi / 2
    out[:, 6] = ref[6] + d
    return (out * w[:, None]).sum(0) / w.sum()


def n_frames_seeing(X, cams):
    """Number of the scene's validation frames whose (cropped) view contains world point X (no occlusion test)."""
    T_gw, R_gc, K = cams
    p = np.einsum('fij,j->fi', T_gw[:, :3, :3], X) + T_gw[:, :3, 3]               # world -> G
    p = np.einsum('fji,fj->fi', R_gc, p)                                           # G -> camera (R_gc^T p)
    z = np.maximum(p[:, 2], 1e-6)
    u, v = K[:, 0, 0] * p[:, 0] / z + K[:, 0, 2], K[:, 1, 1] * p[:, 1] / z + K[:, 1, 2]
    return int(((p[:, 2] > 0.1) & (u >= -0.5) & (u < IMG_SIZE - 0.5) & (v >= -0.5) & (v < IMG_SIZE - 0.5)).sum())


def fuse_scene(preds, ents, score_thr=0.05, dist_frac=0.5, min_dist=0.3):
    """Per-frame detections of one video (gravity frames) -> merged scene detections (world frame)."""
    cams = (np.linalg.inv(np.array([e['T_wg'] for e in ents])), np.array([e['R_gc'] for e in ents]),
            np.array([e['K'] for e in ents]))
    dets = []
    for f, (p, e) in enumerate(zip(preds, ents)):
        keep = p['scores'] >= score_thr
        if keep.any():
            w7 = g7_to_world7(p['box7'][keep], np.array(e['T_wg']))
            dets += [(int(l), float(s), f, b) for l, s, b in zip(p['labels'][keep], p['scores'][keep], w7)]
    labels, scores, boxes = [], [], []
    for c in sorted({d[0] for d in dets}):
        centres, diags, members = np.zeros((0, 3)), np.zeros(0), []          # members[k] = {frame: (score, box)}
        for _, s, f, b in sorted((d for d in dets if d[0] == c), key=lambda d: -d[1]):
            diag = np.linalg.norm(b[3:6])
            k = -1
            if len(centres):
                dist = np.linalg.norm(centres - b[:3], axis=1)
                ok = dist < np.maximum(min_dist, dist_frac * np.minimum(diags, diag))
                if ok.any():
                    k = int(np.argmin(np.where(ok, dist, np.inf)))
            if k < 0:
                centres, diags = np.vstack([centres, b[:3]]), np.append(diags, diag)
                members.append({f: (s, b)})
            elif f not in members[k]:                                     # one detection per frame per object
                members[k][f] = (s, b)
                w = np.array([m[0] for m in members[k].values()])
                centres[k] = (np.array([m[1][:3] for m in members[k].values()]) * w[:, None]).sum(0) / w.sum()
        for mem in members:
            w = np.array([m[0] for m in mem.values()])
            fused = fuse_boxes(np.array([m[1] for m in mem.values()]), w)
            labels.append(c)
            scores.append(min(1.0, w.sum() / max(n_frames_seeing(fused[:3], cams), len(w))))
            boxes.append(fused)
    boxes = np.array(boxes).reshape(-1, 7)
    return dict(labels=np.array(labels, np.int64), scores=np.array(scores), corners=world7_corners(boxes), world7=boxes)


def evaluate_scenes(preds, entries, scene_gt):
    """Fuse each video's per-frame detections and score them against ALL annotated boxes of the scene."""
    by_vid = {}
    for i, e in enumerate(entries):
        by_vid.setdefault(e['video_id'], []).append(i)
    sp, sg, seen_n, all_n = [], [], 0, 0
    for vid, idx in by_vid.items():
        ents = [entries[i] for i in idx]
        gt = [g for g in scene_gt[vid] if g['class_name'] in CLS2IDX]
        seen = {a['uid'] for e in ents for a in e['3d_annotations']}
        sp.append(fuse_scene([preds[i] for i in idx], ents))
        sg.append(dict(labels=np.array([CLS2IDX[g['class_name']] for g in gt], np.int64),
                       corners=np.array([g['corners'] for g in gt], np.float64).reshape(-1, 8, 3)))
        seen_n, all_n = seen_n + sum(g['uid'] in seen for g in gt), all_n + len(gt)
    r = evaluate_detections(sp, sg)
    r.update(scenes=len(sp), share_of_boxes_ever_visible=seen_n / max(all_n, 1), boxes_per_scene=float(np.mean([len(p['labels']) for p in sp])))
    return r
