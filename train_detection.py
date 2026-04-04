#!/usr/bin/env python3
"""
Fine-tune SLAM3R I2P model with 3DETR detection head.
Freezes the entire backbone (encoder + decoder + pts3d heads), trains only _detr_head.

Usage:
    PYTHONPATH=/path/to/SLAM3R/SLAM3R python train_detection.py \
        --annotations /path/to/dataset/annotations_3d.json \
        --data_root /path/to/dataset/ \
        --pretrained siyan824/slam3r_i2p \
        --epochs 50 --batch_size 2 --lr 1e-4 \
        --output_dir ./output_detection/ --amp
"""

import argparse
import csv
import os
import sys
import time
import math
import json
import datetime
import numpy as np
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

torch.backends.cuda.matmul.allow_tf32 = True

from slam3r.models import Image2PointsModel
from slam3r.detr_loss import DETR3DLoss
from slam3r.datasets.detection_dataset import (
    Detection3DDataset, detection_collate_fn, NUM_CLASSES
)


def get_args_parser():
    parser = argparse.ArgumentParser('SLAM3R 3D Detection Training')

    # Data
    parser.add_argument('--annotations', type=str, required=True,
                        help='Path to annotations_3d.json (JSONL)')
    parser.add_argument('--data_root', type=str, required=True,
                        help='Local root for dataset images (replaces /content/dataset/)')

    # Model
    parser.add_argument('--pretrained', type=str, default='siyan824/slam3r_i2p',
                        help='HuggingFace model ID or local checkpoint path')

    # Training
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--warmup_epochs', type=int, default=10)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--patience', type=int, default=0,
                        help='Early stopping patience (0 = disabled)')

    # Loss
    parser.add_argument('--empty_weight', type=float, default=0.5,
                        help='Weight for background class in CE loss')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal loss gamma (0.0 = standard CE)')
    parser.add_argument('--bbox_weight', type=float, default=10.0,
                        help='Weight for L1 bbox loss in total loss')
    parser.add_argument('--giou_weight', type=float, default=2.0,
                        help='Weight for 3D GIoU loss in total loss')
    parser.add_argument('--aux_weight', type=float, default=1.0,
                        help='Multiplier for auxiliary decoder-layer losses')

    # Data split
    parser.add_argument('--split_ratio', type=float, default=0.8)
    parser.add_argument('--seed', type=int, default=42)

    # Misc
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--output_dir', type=str, default='./output_detection/')
    parser.add_argument('--save_freq', type=int, default=5)
    parser.add_argument('--print_freq', type=int, default=10)
    parser.add_argument('--amp', action='store_true', help='Use automatic mixed precision')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    return parser


def load_pretrained_model(pretrained_path: str, device: torch.device):
    """Load pretrained I2P model, handling missing DETR head weights."""
    print(f'Loading pretrained model from {pretrained_path}...')

    try:
        model = Image2PointsModel.from_pretrained(pretrained_path)
        print('Loaded via from_pretrained (all keys matched)')
    except Exception as e:
        print(f'from_pretrained failed ({e}), trying manual loading...')
        from huggingface_hub import hf_hub_download

        # Download config
        config_path = hf_hub_download(pretrained_path, filename='config.json')
        with open(config_path) as f:
            config = json.load(f)

        # Instantiate model (this creates _detr_head with random weights)
        model = Image2PointsModel(**config)

        # Download and load weights
        try:
            weights_path = hf_hub_download(pretrained_path, filename='model.safetensors')
            from safetensors.torch import load_file
            state_dict = load_file(weights_path)
        except Exception:
            weights_path = hf_hub_download(pretrained_path, filename='pytorch_model.bin')
            state_dict = torch.load(weights_path, map_location='cpu')

        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        detr_missing = [k for k in missing if k.startswith('_detr_head')]
        non_detr_missing = [k for k in missing if not k.startswith('_detr_head')]

        if non_detr_missing:
            print(f'WARNING: Non-DETR keys missing from checkpoint: {non_detr_missing}')
        print(f'DETR head initialized randomly ({len(detr_missing)} parameter tensors)')

        if unexpected:
            print(f'WARNING: Unexpected keys in checkpoint: {unexpected[:5]}...')

    return model.to(device)


def adjust_learning_rate(optimizer, epoch, args):
    """Cosine annealing with linear warmup."""
    if epoch < args.warmup_epochs:
        lr = args.lr * epoch / max(args.warmup_epochs, 1)
    else:
        progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


def train_one_epoch(model, criterion, data_loader, optimizer, device, epoch, args, scaler=None):
    model.train()
    ref_id = 1  # middle view is reference

    total_loss = 0.0
    total_ce = 0.0
    total_bbox = 0.0
    total_giou = 0.0
    total_aux = 0.0
    num_batches = 0

    for batch_idx, (views, targets) in enumerate(data_loader):
        # Per-iteration LR
        epoch_f = epoch + batch_idx / len(data_loader)
        adjust_learning_rate(optimizer, epoch_f, args)

        # Move to device
        for view in views:
            view['img'] = view['img'].to(device, non_blocking=True)
            view['true_shape'] = view['true_shape'].to(device, non_blocking=True)
        device_targets = [
            {'labels': t['labels'].to(device), 'boxes': t['boxes'].to(device)}
            for t in targets
        ]

        # Forward
        with torch.cuda.amp.autocast(enabled=args.amp):
            results = model(views, ref_id=ref_id)
            ref_result = results[ref_id]
            det_outputs = {
                'pred_logits': ref_result['pred_logits'],
                'pred_boxes': ref_result['pred_boxes'],
            }
            # Pass through auxiliary outputs if present
            if 'aux_outputs' in ref_result:
                det_outputs['aux_outputs'] = ref_result['aux_outputs']

            loss_dict = criterion(det_outputs, device_targets)
            loss = loss_dict['loss_total']

        if not math.isfinite(loss.item()):
            print(f'Loss is {loss.item()}, skipping batch {batch_idx}')
            optimizer.zero_grad()
            continue

        # Backward
        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.grad_clip
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.grad_clip
                )
            optimizer.step()

        # Accumulate
        total_loss += loss.item()
        total_ce += loss_dict['loss_ce'].item()
        total_bbox += loss_dict['loss_bbox'].item()
        total_giou += loss_dict['loss_giou'].item()
        total_aux += loss_dict['loss_aux'].item()
        num_batches += 1

        if (batch_idx + 1) % args.print_freq == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f'  [{batch_idx+1}/{len(data_loader)}] '
                  f'loss={total_loss/num_batches:.4f} '
                  f'ce={total_ce/num_batches:.4f} '
                  f'bbox={total_bbox/num_batches:.4f} '
                  f'giou={total_giou/num_batches:.4f} '
                  f'aux={total_aux/num_batches:.4f} '
                  f'lr={lr:.2e}')

    n = max(num_batches, 1)
    return {
        'loss': total_loss / n,
        'loss_ce': total_ce / n,
        'loss_bbox': total_bbox / n,
        'loss_giou': total_giou / n,
        'loss_aux': total_aux / n,
        'lr': optimizer.param_groups[0]['lr'],
    }


@torch.no_grad()
def evaluate(model, criterion, data_loader, device):
    model.eval()
    ref_id = 1

    total_loss = 0.0
    total_ce = 0.0
    total_bbox = 0.0
    total_giou = 0.0
    total_aux = 0.0
    num_batches = 0

    for views, targets in data_loader:
        for view in views:
            view['img'] = view['img'].to(device, non_blocking=True)
            view['true_shape'] = view['true_shape'].to(device, non_blocking=True)
        device_targets = [
            {'labels': t['labels'].to(device), 'boxes': t['boxes'].to(device)}
            for t in targets
        ]

        results = model(views, ref_id=ref_id)
        ref_result = results[ref_id]
        det_outputs = {
            'pred_logits': ref_result['pred_logits'],
            'pred_boxes': ref_result['pred_boxes'],
        }
        if 'aux_outputs' in ref_result:
            det_outputs['aux_outputs'] = ref_result['aux_outputs']

        loss_dict = criterion(det_outputs, device_targets)

        total_loss += loss_dict['loss_total'].item()
        total_ce += loss_dict['loss_ce'].item()
        total_bbox += loss_dict['loss_bbox'].item()
        total_giou += loss_dict['loss_giou'].item()
        total_aux += loss_dict['loss_aux'].item()
        num_batches += 1

    n = max(num_batches, 1)
    return {
        'loss': total_loss / n,
        'loss_ce': total_ce / n,
        'loss_bbox': total_bbox / n,
        'loss_giou': total_giou / n,
        'loss_aux': total_aux / n,
    }


def save_checkpoint(model, optimizer, scaler, epoch, args, stats, is_best=False):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'args': vars(args),
        'stats': stats,
    }
    if scaler is not None:
        checkpoint['scaler'] = scaler.state_dict()

    # Save periodic
    if (epoch + 1) % args.save_freq == 0:
        torch.save(checkpoint, output_dir / f'checkpoint-{epoch}.pth')

    # Always save last
    torch.save(checkpoint, output_dir / 'checkpoint-last.pth')

    if is_best:
        torch.save(checkpoint, output_dir / 'checkpoint-best.pth')
        print(f'  New best model saved (val_loss={stats.get("val_loss", "N/A")})')

    # Save DETR head only (lightweight)
    detr_state = {k: v for k, v in model.state_dict().items() if '_detr_head' in k}
    torch.save(detr_state, output_dir / 'detr_head_latest.pth')


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == 'cuda':
        cudnn.benchmark = True

    # Output dir
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(args.output_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Datasets
    print('Building datasets...')
    train_dataset = Detection3DDataset(
        annotations_path=args.annotations,
        data_root=args.data_root,
        split='train',
        split_ratio=args.split_ratio,
        seed=args.seed,
    )
    val_dataset = Detection3DDataset(
        annotations_path=args.annotations,
        data_root=args.data_root,
        split='val',
        split_ratio=args.split_ratio,
        seed=args.seed,
    )
    print(f'Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples')

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=True,
        drop_last=True,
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

    # Model
    model = load_pretrained_model(args.pretrained, device)
    model.set_freeze('detr_head_only')

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f'Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)')

    # Loss
    criterion = DETR3DLoss(
        num_classes=NUM_CLASSES,
        empty_weight=args.empty_weight,
        focal_gamma=args.focal_gamma,
        bbox_weight=args.bbox_weight,
        giou_weight=args.giou_weight,
        aux_weight=args.aux_weight,
    ).to(device)

    # Optimizer (only DETR head params)
    detr_params = [p for p in model._detr_head.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        detr_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )

    # AMP
    scaler = torch.cuda.amp.GradScaler() if args.amp and device.type == 'cuda' else None

    # TensorBoard
    log_writer = SummaryWriter(log_dir=args.output_dir)

    # Resume
    start_epoch = 0
    best_val_loss = float('inf')
    resume_path = args.resume or (Path(args.output_dir) / 'checkpoint-last.pth')
    if isinstance(resume_path, str):
        resume_path = Path(resume_path)
    if resume_path.exists() and args.resume is not None:
        print(f'Resuming from {resume_path}')
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt['model'], strict=False)
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        if scaler and 'scaler' in ckpt:
            scaler.load_state_dict(ckpt['scaler'])
        best_val_loss = ckpt.get('stats', {}).get('best_val_loss', float('inf'))
        print(f'Resumed from epoch {start_epoch}')

    # CSV logging
    csv_path = Path(args.output_dir) / 'training_log.csv'
    csv_columns = [
        'epoch', 'lr',
        'train_loss', 'train_ce', 'train_bbox', 'train_giou', 'train_aux',
        'val_loss', 'val_ce', 'val_bbox', 'val_giou', 'val_aux',
    ]
    # Write header only if starting fresh (not resuming)
    if start_epoch == 0 or not csv_path.exists():
        with open(csv_path, 'w', newline='') as f:
            csv.writer(f).writerow(csv_columns)
        print(f'CSV log created: {csv_path}')
    else:
        print(f'CSV log (append mode): {csv_path}')

    # Training
    print(f'\nStarting training for {args.epochs} epochs...\n')
    start_time = time.time()
    epochs_without_improvement = 0

    for epoch in range(start_epoch, args.epochs):
        print(f'--- Epoch {epoch}/{args.epochs-1} ---')

        train_stats = train_one_epoch(
            model, criterion, train_loader, optimizer, device, epoch, args, scaler
        )
        print(f'  Train: loss={train_stats["loss"]:.4f} '
              f'ce={train_stats["loss_ce"]:.4f} bbox={train_stats["loss_bbox"]:.4f} '
              f'giou={train_stats["loss_giou"]:.4f} aux={train_stats["loss_aux"]:.4f}')

        # Validation
        val_stats = evaluate(model, criterion, val_loader, device)
        print(f'  Val:   loss={val_stats["loss"]:.4f} '
              f'ce={val_stats["loss_ce"]:.4f} bbox={val_stats["loss_bbox"]:.4f} '
              f'giou={val_stats["loss_giou"]:.4f} aux={val_stats["loss_aux"]:.4f}')

        # Log to TensorBoard
        for k, v in train_stats.items():
            log_writer.add_scalar(f'train/{k}', v, epoch)
        for k, v in val_stats.items():
            log_writer.add_scalar(f'val/{k}', v, epoch)

        # Log to CSV
        with open(csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                epoch,
                f'{train_stats["lr"]:.6e}',
                f'{train_stats["loss"]:.6f}',
                f'{train_stats["loss_ce"]:.6f}',
                f'{train_stats["loss_bbox"]:.6f}',
                f'{train_stats["loss_giou"]:.6f}',
                f'{train_stats["loss_aux"]:.6f}',
                f'{val_stats["loss"]:.6f}',
                f'{val_stats["loss_ce"]:.6f}',
                f'{val_stats["loss_bbox"]:.6f}',
                f'{val_stats["loss_giou"]:.6f}',
                f'{val_stats["loss_aux"]:.6f}',
            ])

        # Checkpoint
        is_best = val_stats['loss'] < best_val_loss
        if is_best:
            best_val_loss = val_stats['loss']
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        save_stats = {**train_stats, 'val_loss': val_stats['loss'], 'best_val_loss': best_val_loss}
        save_checkpoint(model, optimizer, scaler, epoch, args, save_stats, is_best)

        # Early stopping
        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f'\nEarly stopping: val loss has not improved for {args.patience} epochs.')
            print(f'Best val loss: {best_val_loss:.4f}')
            break

    elapsed = time.time() - start_time
    print(f'\nTraining completed in {datetime.timedelta(seconds=int(elapsed))}')
    print(f'Best val loss: {best_val_loss:.4f}')
    log_writer.close()


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    main(args)