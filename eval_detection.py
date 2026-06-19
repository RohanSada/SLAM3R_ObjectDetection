#!/usr/bin/env python3
"""
Evaluate a trained SLAM3R 3D detection model on the validation set.

Computes per-class AP and mAP at multiple 3D IoU thresholds and saves
results to a CSV file for easy inclusion in reports.

Usage:
    PYTHONPATH=/path/to/SLAM3R/SLAM3R python eval_detection.py \
        --annotations /path/to/annotations_3d.json \
        --data_root /path/to/dataset/ \
        --checkpoint /path/to/checkpoint-best.pth \
        --pretrained siyan824/slam3r_i2p \
        --output_dir ./eval_results/
"""

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from slam3r.models import Image2PointsModel
from slam3r.datasets.detection_dataset import (
    Detection3DDataset, detection_collate_fn, CLASS_NAMES, NUM_CLASSES
)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING (same as infer_detection.py)
# ═══════════════════════════════════════════════════════════════════════════════

def load_model(pretrained_path, checkpoint_path, device):
    """Load the I2P model with detection head from a training checkpoint."""
    print(f"Loading base model from {pretrained_path} ...")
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

    print(f"Loading detection head from {checkpoint_path} ...")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if "model" in ckpt:
        ckpt_state = ckpt["model"]
        epoch = ckpt.get("epoch", "?")
        print(f"  Full checkpoint (epoch {epoch}).")
    else:
        ckpt_state = ckpt
        print("  Head-only checkpoint.")

    model.load_state_dict(ckpt_state, strict=False)
    detr_loaded = sum(1 for k in ckpt_state if "_detr_head" in k)
    print(f"  Loaded {detr_loaded} detection head parameter tensors.")

    model = model.to(device).eval()
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# 3D IoU COMPUTATION
# ═══════════════════════════════════════════════════════════════════════════════

def compute_3d_iou(pred_boxes, gt_boxes):
    """
    Compute pairwise 3D IoU between predicted and ground-truth AABB boxes.

    Args:
        pred_boxes: (M, 6) array [cx, cy, cz, l, w, h]
        gt_boxes:   (N, 6) array [cx, cy, cz, l, w, h]

    Returns:
        (M, N) IoU matrix
    """
    pred_min = pred_boxes[:, :3] - pred_boxes[:, 3:6] / 2  # (M, 3)
    pred_max = pred_boxes[:, :3] + pred_boxes[:, 3:6] / 2  # (M, 3)
    gt_min = gt_boxes[:, :3] - gt_boxes[:, 3:6] / 2        # (N, 3)
    gt_max = gt_boxes[:, :3] + gt_boxes[:, 3:6] / 2        # (N, 3)

    pred_vol = pred_boxes[:, 3] * pred_boxes[:, 4] * pred_boxes[:, 5]  # (M,)
    gt_vol = gt_boxes[:, 3] * gt_boxes[:, 4] * gt_boxes[:, 5]          # (N,)

    M, N = len(pred_boxes), len(gt_boxes)
    iou = np.zeros((M, N), dtype=np.float64)

    for i in range(M):
        inter_min = np.maximum(pred_min[i], gt_min)     # (N, 3)
        inter_max = np.minimum(pred_max[i], gt_max)     # (N, 3)
        inter_dims = np.maximum(inter_max - inter_min, 0)
        inter_vol = inter_dims[:, 0] * inter_dims[:, 1] * inter_dims[:, 2]

        union_vol = pred_vol[i] + gt_vol - inter_vol
        iou[i] = inter_vol / np.maximum(union_vol, 1e-10)

    return iou


# ═══════════════════════════════════════════════════════════════════════════════
# AP COMPUTATION (VOC-style with all-point interpolation)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_ap(precision, recall):
    """
    Compute Average Precision using all-point interpolation (COCO-style).

    The precision-recall curve is interpolated: at each recall level,
    precision is the maximum precision at any recall >= that level.
    AP is the area under this interpolated curve.
    """
    # Prepend sentinel values
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    # Make precision monotonically decreasing (right to left)
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    # Find points where recall changes
    change = np.where(mrec[1:] != mrec[:-1])[0]

    # Sum ΔRecall × Precision
    ap = np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1])
    return float(ap)


def evaluate_class(all_preds, all_gts, iou_threshold):
    """
    Evaluate a single class at one IoU threshold.

    Args:
        all_preds: list of (confidence, box_6d, sample_idx)
        all_gts:   dict  sample_idx -> list of box_6d arrays

    Returns:
        ap:        float, Average Precision
        n_gt:      int,   total number of ground-truth instances
    """
    # Total GT count for this class
    n_gt = sum(len(boxes) for boxes in all_gts.values())
    if n_gt == 0:
        return 0.0, 0

    if len(all_preds) == 0:
        return 0.0, n_gt

    # Sort predictions by confidence (descending)
    all_preds.sort(key=lambda x: x[0], reverse=True)

    # Track which GT boxes have been matched (per sample)
    gt_matched = {
        sid: np.zeros(len(boxes), dtype=bool)
        for sid, boxes in all_gts.items()
    }

    tp = np.zeros(len(all_preds))
    fp = np.zeros(len(all_preds))

    for pred_idx, (conf, pred_box, sample_idx) in enumerate(all_preds):
        gt_boxes_list = all_gts.get(sample_idx, [])
        if len(gt_boxes_list) == 0:
            fp[pred_idx] = 1
            continue

        gt_boxes = np.array(gt_boxes_list)          # (K, 6)
        pred_box_arr = np.array(pred_box)[None, :]  # (1, 6)

        ious = compute_3d_iou(pred_box_arr, gt_boxes)[0]  # (K,)
        best_gt = np.argmax(ious)
        best_iou = ious[best_gt]

        if best_iou >= iou_threshold and not gt_matched[sample_idx][best_gt]:
            tp[pred_idx] = 1
            gt_matched[sample_idx][best_gt] = True
        else:
            fp[pred_idx] = 1

    # Cumulative sums
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recall = tp_cum / n_gt
    precision = tp_cum / (tp_cum + fp_cum)

    ap = compute_ap(precision, recall)
    return ap, n_gt


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN EVALUATION LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def get_args():
    p = argparse.ArgumentParser("SLAM3R 3D Detection Evaluation – mAP")

    # Data
    p.add_argument("--annotations", type=str, required=True,
                   help="Path to annotations_3d.json (JSONL)")
    p.add_argument("--data_root", type=str, required=True,
                   help="Local root for dataset images")

    # Model
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Path to trained .pth checkpoint")
    p.add_argument("--pretrained", type=str, default="siyan824/slam3r_i2p",
                   help="HuggingFace model ID for base I2P model")

    # Eval settings
    p.add_argument("--conf_threshold", type=float, default=0.01,
                   help="Min confidence to keep (low for mAP computation)")
    p.add_argument("--iou_thresholds", type=float, nargs="+",
                   default=[0.25, 0.50],
                   help="3D IoU thresholds for AP computation")
    p.add_argument("--split", type=str, default="val", choices=["train", "val"],
                   help="Dataset split to evaluate (use val to match training validation)")
    p.add_argument("--split_ratio", type=float, default=0.8,
                   help="Train/val split ratio (must match training)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)

    # Output
    p.add_argument("--output_dir", type=str, default="./eval_results/",
                   help="Output directory for CSV results")
    return p.parse_args()


def main():
    args = get_args()
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    # ── Load model ────────────────────────────────────────────────────────
    model = load_model(args.pretrained, args.checkpoint, device)

    # ── Load val dataset ──────────────────────────────────────────────────
    val_dataset = Detection3DDataset(
        annotations_path=args.annotations,
        data_root=args.data_root,
        split=args.split,
        split_ratio=args.split_ratio,
        seed=args.seed,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=True,
        drop_last=False,
    )
    print(f"Val set: {len(val_dataset)} samples\n")

    # ── Collect predictions and ground truths ─────────────────────────────
    # Per-class accumulation:
    #   preds[class_id] = list of (confidence, box_6d, sample_idx)
    #   gts[class_id]   = dict  sample_idx -> list of box_6d
    preds = defaultdict(list)
    gts = defaultdict(lambda: defaultdict(list))

    ref_id = 1  # middle view
    sample_idx = 0
    t0 = time.time()

    print("Running inference on val set ...")
    for batch_idx, (views, targets) in enumerate(val_loader):
        # Move to device
        for view in views:
            view["img"] = view["img"].to(device, non_blocking=True)
            view["true_shape"] = view["true_shape"].to(device, non_blocking=True)

        B = views[0]["img"].shape[0]

        with torch.no_grad():
            results = model(views, ref_id=ref_id)

        ref_result = results[ref_id]
        pred_logits = ref_result["pred_logits"]  # (B, Q, C+1)
        pred_boxes = ref_result["pred_boxes"]    # (B, Q, 6)

        probs = torch.softmax(pred_logits, dim=-1)
        max_probs, class_ids = probs[..., :NUM_CLASSES].max(dim=-1)

        for b in range(B):
            sid = sample_idx + b

            # --- Ground truths ---
            gt_labels = targets[b]["labels"].numpy()         # (N,)
            gt_boxes = targets[b]["boxes"].numpy()           # (N, 6)
            for j in range(len(gt_labels)):
                cid = int(gt_labels[j])
                gts[cid][sid].append(gt_boxes[j, :6])

            # --- Predictions ---
            mask = max_probs[b] >= args.conf_threshold
            p_ids = class_ids[b][mask].cpu().numpy()
            p_confs = max_probs[b][mask].cpu().numpy()
            p_boxes = pred_boxes[b][mask].cpu().numpy()

            for k in range(len(p_ids)):
                preds[int(p_ids[k])].append(
                    (float(p_confs[k]), p_boxes[k, :6], sid)
                )

        sample_idx += B

        if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(val_loader):
            print(f"  [{batch_idx+1}/{len(val_loader)}]")

    elapsed = time.time() - t0
    print(f"Inference done in {elapsed:.1f}s  ({sample_idx} samples)\n")

    # ── Compute AP per class per IoU threshold ────────────────────────────
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare CSV
    csv_path = output_dir / "map_results.csv"
    csv_rows = []

    header = ["class"]
    for iou_t in args.iou_thresholds:
        header.append(f"AP@{iou_t:.2f}")
    header.append("num_gt")
    header.append("num_pred")

    print("=" * 72)
    print(f"{'Class':>16s}", end="")
    for iou_t in args.iou_thresholds:
        print(f"  AP@{iou_t:.2f}", end="")
    print(f"  {'#GT':>5s}  {'#Pred':>6s}")
    print("-" * 72)

    sum_ap = {t: 0.0 for t in args.iou_thresholds}
    classes_with_gt = 0

    for cid, cname in enumerate(CLASS_NAMES):
        class_preds = preds[cid]
        class_gts = dict(gts[cid])  # sample_idx -> list of boxes
        n_gt = sum(len(v) for v in class_gts.values())
        n_pred = len(class_preds)

        row = [cname]

        print(f"{cname:>16s}", end="")
        for iou_t in args.iou_thresholds:
            ap, _ = evaluate_class(class_preds, class_gts, iou_t)
            row.append(f"{ap:.4f}")
            print(f"  {ap*100:6.2f}", end="")
            if n_gt > 0:
                sum_ap[iou_t] += ap

        row.append(str(n_gt))
        row.append(str(n_pred))
        print(f"  {n_gt:5d}  {n_pred:6d}")
        csv_rows.append(row)

        if n_gt > 0:
            classes_with_gt += 1

    # mAP row
    print("-" * 72)
    mAP_row = ["mAP"]
    print(f"{'mAP':>16s}", end="")
    for iou_t in args.iou_thresholds:
        mAP = sum_ap[iou_t] / max(classes_with_gt, 1)
        mAP_row.append(f"{mAP:.4f}")
        print(f"  {mAP*100:6.2f}", end="")
    mAP_row.append(str(sum(sum(len(v) for v in gts[c].values()) for c in range(NUM_CLASSES))))
    mAP_row.append(str(sum(len(preds[c]) for c in range(NUM_CLASSES))))
    print(f"  {mAP_row[-2]:>5s}  {mAP_row[-1]:>6s}")
    print("=" * 72)
    csv_rows.append(mAP_row)

    # Write CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(csv_rows)

    print(f"\nResults saved to: {csv_path}")
    print("Done.")


if __name__ == "__main__":
    main()
