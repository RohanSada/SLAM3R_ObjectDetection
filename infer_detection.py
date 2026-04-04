#!/usr/bin/env python3
"""
Inference script for SLAM3R + 3D Detection Head.

Loads a trained checkpoint, runs inference on a directory of images,
and visualizes the reconstructed 3D point cloud with predicted bounding boxes.

Usage:
    PYTHONPATH=/path/to/SLAM3R/SLAM3R python infer_detection.py \
        --images /path/to/image_dir/ \
        --checkpoint /path/to/checkpoint-best.pth \
        --pretrained siyan824/slam3r_i2p \
        --conf_threshold 0.3 \
        --output_dir ./inference_output/
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

# ── SLAM3R imports ───────────────────────────────────────────────────────────
from slam3r.models import Image2PointsModel
from slam3r.utils.image import load_images
from slam3r.datasets.detection_dataset import CLASS_NAMES, NUM_CLASSES

# ── Class colors (one distinct RGB per class) ────────────────────────────────
CLASS_COLORS = [
    (0.0, 0.0, 1.0),   # 0  chair        – red
    (0.0, 0.8, 0.0),   # 1  bottle       – green
    (0.0, 0.0, 1.0),   # 2  dining table – blue
    (1.0, 0.8, 0.0),   # 3  tv           – yellow
    (0.5, 0.0, 1.0),   # 4  potted plant – purple
    (0.0, 1.0, 1.0),   # 5  microwave    – cyan
    (1.0, 0.5, 0.0),   # 6  couch        – orange
    (0.8, 0.0, 0.4),   # 7  oven         – magenta
    (0.0, 0.5, 0.0),   # 8  laptop       – dark green
    (0.6, 0.3, 0.0),   # 9  suitcase     – brown
]


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_model(pretrained_path, checkpoint_path, device):
    """Load the I2P model with detection head from a training checkpoint."""
    print(f"Loading base model from {pretrained_path} ...")

    # Stage 1: Try from_pretrained (may fail due to missing _detr_head keys)
    try:
        model = Image2PointsModel.from_pretrained(pretrained_path)
        print("  Base model loaded via from_pretrained.")
    except Exception as e:
        print(f"  from_pretrained failed ({e}), trying manual loading ...")
        from huggingface_hub import hf_hub_download

        config_path = hf_hub_download(pretrained_path, filename="config.json")
        with open(config_path) as f:
            config = json.load(f)

        model = Image2PointsModel(**config)

        try:
            weights_path = hf_hub_download(pretrained_path, filename="model.safetensors")
            from safetensors.torch import load_file
            state_dict = load_file(weights_path)
        except Exception:
            weights_path = hf_hub_download(pretrained_path, filename="pytorch_model.bin")
            state_dict = torch.load(weights_path, map_location="cpu")

        model.load_state_dict(state_dict, strict=False)
        print("  Base model loaded manually (strict=False).")

    # Stage 2: Load detection head weights from checkpoint
    print(f"Loading detection head from {checkpoint_path} ...")
    ckpt = torch.load(checkpoint_path, map_location="cpu")

    if "model" in ckpt:
        # Full checkpoint from train_detection.py
        ckpt_state = ckpt["model"]
        epoch = ckpt.get("epoch", "?")
        print(f"  Full checkpoint (epoch {epoch}).")
    else:
        # Head-only checkpoint (detr_head_latest.pth)
        ckpt_state = ckpt
        print("  Head-only checkpoint.")

    # Load with strict=False – backbone keys already loaded above
    missing, unexpected = model.load_state_dict(ckpt_state, strict=False)
    detr_loaded = sum(1 for k in ckpt_state if "_detr_head" in k)
    print(f"  Loaded {detr_loaded} detection head parameter tensors.")

    model = model.to(device).eval()
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# DETECTION DECODING
# ═══════════════════════════════════════════════════════════════════════════════

def compute_3d_iou_matrix(boxes):
    """
    Compute pairwise 3D IoU for axis-aligned bounding boxes.

    Args:
        boxes: (N, 6+) array where first 6 cols are [cx, cy, cz, l, w, h]

    Returns:
        (N, N) IoU matrix
    """
    centers = boxes[:, :3]
    extents = boxes[:, 3:6]

    mins = centers - extents / 2  # (N, 3)
    maxs = centers + extents / 2  # (N, 3)

    N = len(boxes)
    iou = np.zeros((N, N), dtype=np.float32)

    for i in range(N):
        # Intersection
        inter_min = np.maximum(mins[i], mins)  # (N, 3)
        inter_max = np.minimum(maxs[i], maxs)  # (N, 3)
        inter_dims = np.maximum(inter_max - inter_min, 0)
        inter_vol = inter_dims[:, 0] * inter_dims[:, 1] * inter_dims[:, 2]

        # Volumes
        vol_i = extents[i, 0] * extents[i, 1] * extents[i, 2]
        vol_all = extents[:, 0] * extents[:, 1] * extents[:, 2]
        union_vol = vol_i + vol_all - inter_vol

        iou[i] = inter_vol / np.maximum(union_vol, 1e-8)

    return iou


def nms_3d(boxes, scores, class_ids, iou_threshold=0.25):
    """
    Per-class 3D Non-Maximum Suppression.

    Args:
        boxes:    (N, 6+) array [cx, cy, cz, l, w, h, ...]
        scores:   (N,) confidence scores
        class_ids: (N,) integer class labels
        iou_threshold: suppress boxes with IoU above this

    Returns:
        keep: array of indices to keep
    """
    if len(boxes) == 0:
        return np.array([], dtype=int)

    order = scores.argsort()[::-1]
    iou_matrix = compute_3d_iou_matrix(boxes)

    keep = []
    suppressed = set()

    for idx in order:
        if idx in suppressed:
            continue
        keep.append(idx)

        for jdx in order:
            if jdx in suppressed or jdx == idx:
                continue
            # Only suppress same-class duplicates
            if class_ids[idx] == class_ids[jdx] and iou_matrix[idx, jdx] >= iou_threshold:
                suppressed.add(jdx)

    return np.array(keep, dtype=int)


def decode_detections(pred_logits, pred_boxes, conf_threshold=0.3,
                      nms_iou_threshold=0.25):
    """
    Decode raw model outputs into a list of detections (axis-aligned boxes).

    Args:
        pred_logits: (B, Q, C+1) raw class logits
        pred_boxes:  (B, Q, 6)   predicted boxes [cx, cy, cz, l, w, h]
        conf_threshold: minimum class probability to keep
        nms_iou_threshold: 3D IoU threshold for NMS (0 = disable NMS)

    Returns:
        List[dict] of length B, each with keys:
            class_ids   (N,)  int
            class_names list[str]
            confidences (N,)  float
            boxes       (N,6) float  [cx, cy, cz, l, w, h]
    """
    B = pred_logits.shape[0]
    probs = torch.softmax(pred_logits, dim=-1)                  # (B, Q, C+1)
    max_probs, class_ids = probs[..., :NUM_CLASSES].max(dim=-1) # ignore bg column

    all_dets = []
    for b in range(B):
        mask = max_probs[b] >= conf_threshold
        ids = class_ids[b][mask].cpu().numpy()
        confs = max_probs[b][mask].cpu().numpy()
        boxes = pred_boxes[b][mask].cpu().numpy()  # (N, 6)

        # Apply 3D NMS to remove duplicate boxes
        if nms_iou_threshold > 0 and len(boxes) > 0:
            keep = nms_3d(boxes, confs, ids, iou_threshold=nms_iou_threshold)
            ids = ids[keep]
            confs = confs[keep]
            boxes = boxes[keep]

        all_dets.append({
            "class_ids": ids,
            "class_names": [CLASS_NAMES[i] for i in ids],
            "confidences": confs,
            "boxes": boxes,
        })
    return all_dets


# ═══════════════════════════════════════════════════════════════════════════════
# OPEN3D VISUALIZATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def make_aabb(center, extent, color):
    """Create an Open3D AxisAlignedBoundingBox."""
    import open3d as o3d

    half = np.array(extent) / 2
    min_bound = np.array(center) - half
    max_bound = np.array(center) + half
    aabb = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
    aabb.color = color
    return aabb


def build_point_cloud(pts3d, rgb_img, conf, point_conf_threshold):
    """
    Build an Open3D point cloud from the model's pts3d output.

    Args:
        pts3d: (H, W, 3) numpy array of 3D points
        rgb_img: (1, 3, H, W) normalized tensor ([-1, 1])
        conf:  (H, W) numpy confidence map
        point_conf_threshold: keep points with conf >= this value

    Returns:
        o3d.geometry.PointCloud
    """
    import open3d as o3d

    H, W = pts3d.shape[:2]

    # Denormalize image: [-1, 1] → [0, 1]
    img_np = rgb_img[0].permute(1, 2, 0).cpu().numpy()  # (H, W, 3)
    img_np = (img_np * 0.5) + 0.5                        # to [0, 1]
    img_np = np.clip(img_np, 0, 1)

    # Flatten
    points = pts3d.reshape(-1, 3)
    colors = img_np.reshape(-1, 3)
    confs  = conf.reshape(-1)

    # Filter by confidence
    if point_conf_threshold > 0:
        mask = confs >= point_conf_threshold
        points = points[mask]
        colors = colors[mask]

    # Remove NaN / Inf
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    colors = colors[valid]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd

'''
def build_aabb_line_set(center, extent, color):
    """
    Build a colored line-set for an axis-aligned 3D bounding box.
    """
    import open3d as o3d

    l, w, h = extent
    dx, dy, dz = l / 2, w / 2, h / 2
    corners = np.array([
        [-dx, -dy, -dz],
        [ dx, -dy, -dz],
        [ dx,  dy, -dz],
        [-dx,  dy, -dz],
        [-dx, -dy,  dz],
        [ dx, -dy,  dz],
        [ dx,  dy,  dz],
        [-dx,  dy,  dz],
    ]) + np.array(center)

    lines = [
        [0,1],[1,2],[2,3],[3,0],  # bottom
        [4,5],[5,6],[6,7],[7,4],  # top
        [0,4],[1,5],[2,6],[3,7],  # verticals
    ]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(corners)
    ls.lines  = o3d.utility.Vector2iVector(lines)
    ls.colors = o3d.utility.Vector3dVector([color] * len(lines))
    return ls
'''
def build_aabb_line_set(center, extent, color):
    """
    Build a colored line-set for a 3D bounding box, rotated by 45 degrees.
    """
    import open3d as o3d
    import math  # <-- Don't forget to import math

    l, w, h = extent
    dx, dy, dz = l / 2, w / 2, h / 2
    corners = np.array([
        [-dx, -dy, -dz],
        [ dx, -dy, -dz],
        [ dx,  dy, -dz],
        [-dx,  dy, -dz],
        [-dx, -dy,  dz],
        [ dx, -dy,  dz],
        [ dx,  dy,  dz],
        [-dx,  dy,  dz],
    ]) + np.array(center)

    lines = [
        [0,1],[1,2],[2,3],[3,0],  # bottom
        [4,5],[5,6],[6,7],[7,4],  # top
        [0,4],[1,5],[2,6],[3,7],  # verticals
    ]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(corners)
    ls.lines  = o3d.utility.Vector2iVector(lines)
    ls.colors = o3d.utility.Vector3dVector([color] * len(lines))

    # ── NEW ROTATION CODE ──────────────────────────────────────────
    # Convert 45 degrees to radians
    angle_rad = math.radians(45) 
    
    # Create a rotation matrix. 
    # (0, 0, angle_rad) rotates around the Z-axis.
    # Note: If your coordinate system uses Y as the "up" axis, 
    # change this to (0, angle_rad, 0).
    R = ls.get_rotation_matrix_from_xyz((0, angle_rad, 0))
    
    # Apply the rotation, pivoting exactly around the box's center
    ls.rotate(R, center=center)
    # ───────────────────────────────────────────────────────────────

    return ls


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def get_args():
    p = argparse.ArgumentParser("SLAM3R 3D Detection Inference")
    p.add_argument("--images",      type=str, required=True,
                   help="Directory of input images (sorted, grouped into triplets)")
    p.add_argument("--checkpoint",  type=str, required=True,
                   help="Path to trained .pth checkpoint")
    p.add_argument("--pretrained",  type=str, default="siyan824/slam3r_i2p",
                   help="HuggingFace model ID for base I2P model")
    p.add_argument("--conf_threshold", type=float, default=0.3,
                   help="Detection confidence threshold")
    p.add_argument("--nms_iou_threshold", type=float, default=0.25,
                   help="3D IoU threshold for NMS (0 = disable NMS)")
    p.add_argument("--point_conf_threshold", type=float, default=1.5,
                   help="Point cloud confidence threshold (0=keep all)")
    p.add_argument("--output_dir",  type=str, default="./inference_output/",
                   help="Output directory for PLY + JSON results")
    p.add_argument("--no_display",  action="store_true",
                   help="Skip interactive Open3D visualization window")
    return p.parse_args()


def main():
    args = get_args()
    # add mps also 
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load model ────────────────────────────────────────────────────────
    model = load_model(args.pretrained, args.checkpoint, device)

    # ── Load images ───────────────────────────────────────────────────────
    imgs = load_images(args.images, size=224, square_ok=True)
    n_imgs = len(imgs)
    print(f"\nLoaded {n_imgs} images from {args.images}")

    if n_imgs < 3:
        print("ERROR: Need at least 3 images to form a triplet. Exiting.")
        return

    # ── Group into triplets & run inference ────────────────────────────────
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_triplets = n_imgs - 2  # sliding window of 3
    print(f"Processing {n_triplets} triplet(s) ...\n")

    all_geometries = []  # for combined Open3D visualization
    all_detections = []  # for JSON output

    for t in range(n_triplets):
        triplet_imgs = imgs[t : t + 3]
        labels = [v["label"] for v in triplet_imgs]
        print(f"Triplet {t}: {labels}")

        # Prepare views for the model
        views = []
        for v in triplet_imgs:
            views.append({
                "img": torch.tensor(v["img"]).to(device),
                "true_shape": torch.tensor(v["true_shape"]).to(device),
            })

        # Forward pass
        ref_id = 1  # middle view
        with torch.no_grad():
            results = model(views, ref_id=ref_id)

        ref_result = results[ref_id]

        # ── Extract point cloud ───────────────────────────────────────────
        pts3d_tensor = ref_result["pts3d"][0]          # (H, W, 3)
        conf_tensor  = ref_result["conf"][0]           # (H, W)
        pts3d_np = pts3d_tensor.cpu().numpy()
        conf_np  = conf_tensor.cpu().numpy()

        pcd = build_point_cloud(
            pts3d_np,
            triplet_imgs[ref_id]["img"],               # (1, 3, H, W) numpy → tensor in build
            conf_np,
            args.point_conf_threshold,
        )
        all_geometries.append(pcd)

        # ── Decode detections ─────────────────────────────────────────────
        dets = decode_detections(
            ref_result["pred_logits"],
            ref_result["pred_boxes"],
            args.conf_threshold,
            nms_iou_threshold=args.nms_iou_threshold,
        )[0]  # batch size = 1

        n_det = len(dets["class_ids"])
        print(f"  Detected {n_det} object(s) (conf >= {args.conf_threshold}):")

        triplet_det_records = []

        for i in range(n_det):
            cid   = int(dets["class_ids"][i])
            cname = dets["class_names"][i]
            conf  = float(dets["confidences"][i])
            box   = dets["boxes"][i]  # [cx, cy, cz, l, w, h]

            center = box[:3]
            extent = box[3:6]

            print(f"    [{i}] {cname:14s}  conf={conf:.3f}  "
                  f"center=({center[0]:+.2f}, {center[1]:+.2f}, {center[2]:+.2f})  "
                  f"size=({extent[0]:.2f}, {extent[1]:.2f}, {extent[2]:.2f})")

            # Build axis-aligned 3D bounding box line set
            color = CLASS_COLORS[cid]
            bbox_ls = build_aabb_line_set(center, extent, color)
            all_geometries.append(bbox_ls)

            triplet_det_records.append({
                "class_id": cid,
                "class_name": cname,
                "confidence": round(conf, 4),
                "center": [round(float(x), 4) for x in center],
                "extent": [round(float(x), 4) for x in extent],
            })

        all_detections.append({
            "triplet_index": t,
            "ref_image": labels[ref_id],
            "images": labels,
            "detections": triplet_det_records,
        })
        print()

    # ── Save outputs ──────────────────────────────────────────────────────
    # Save combined point cloud
    import open3d as o3d

    pcds = [g for g in all_geometries if isinstance(g, o3d.geometry.PointCloud)]
    if pcds:
        combined = pcds[0]
        for p in pcds[1:]:
            combined += p
        ply_path = output_dir / "point_cloud.ply"
        o3d.io.write_point_cloud(str(ply_path), combined)
        print(f"Saved point cloud: {ply_path}")

    # Save detections JSON
    json_path = output_dir / "detections.json"
    with open(json_path, "w") as f:
        json.dump(all_detections, f, indent=2)
    print(f"Saved detections:  {json_path}")

    # ── Interactive visualization ─────────────────────────────────────────
    if not args.no_display:
        print("\nOpening Open3D viewer (close window to exit) ...")
        # Add coordinate frame for orientation reference
        #coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
        #all_geometries.append(coord_frame)
        
        # 1. Initialize the Visualizer
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="SLAM3R 3D Detection", width=1280, height=720)
        
        # 2. Add all geometries to the visualizer
        for geom in all_geometries:
            vis.add_geometry(geom)
            
        # 3. Access render options and increase line width
        opt = vis.get_render_option()
        opt.line_width = 100.0  # <--- INCREASE THIS NUMBER FOR THICKER LINES
        
        # 4. Run and destroy the window
        vis.run()
        vis.destroy_window()
    else:
        print("Skipping display (--no_display).")

    print("\nDone.")


if __name__ == "__main__":
    main()
