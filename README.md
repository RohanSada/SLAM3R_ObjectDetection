<p align="center">
  <h1 align="center">SLAM3R + 3D Object Detection</h1>
  <h3 align="center">3D Axis-Aligned Object Detection from Multi-View Reconstruction Features</h3>
  <p align="center">
    <a href="https://github.com/RohanSada">Rohan Sada</a>
    ·
    Rutgers University–New Brunswick
  </p>
  <h3 align="center">
    <a href="docs/Rohan_Technical_Paper.pdf">Technical Report</a> |
    <a href="https://arxiv.org/abs/2412.09401">SLAM3R Paper</a> |
    <a href="https://github.com/PKU-VCL-3DV/SLAM3R">Original SLAM3R Repo</a>
  </h3>
</p>

**SLAM3R_ObjectDetection** extends [SLAM3R](https://github.com/PKU-VCL-3DV/SLAM3R) — a real-time dense monocular RGB reconstruction system — with a **DETR-style 3D detection head** on the frozen Image-to-Points (I2P) backbone. A single forward pass produces both a dense 3D point cloud and axis-aligned 3D bounding boxes (AABBs) in the reference camera frame.

This repository builds on the full SLAM3R codebase and adds training, inference, and evaluation scripts for 3D object detection. The detection head is **not pretrained** — you must fine-tune it on your own annotated multi-view data (format documented below).

---

## Table of Contents

- [What's New](#whats-new)
- [Method Overview](#method-overview)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Model Weights](#model-weights)
- [Dataset Format](#dataset-format)
- [Training](#training)
- [Inference](#inference)
- [Evaluation](#evaluation)
- [Experimental Pipelines](#experimental-pipelines)
- [Original SLAM3R Reconstruction](#original-slam3r-reconstruction)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [License and Acknowledgments](#license-and-acknowledgments)

---

> **New:** [SLAM3R + 3DETR on ARKitScenes](arkitscenes_3detr/README.md): dataset prep, training and results.

## What's New

This fork extends the original SLAM3R project with 3D object detection capabilities:

| Original SLAM3R | This Fork |
|-----------------|-----------|
| Dense point cloud reconstruction (I2P + L2W) | Same, plus **3D object detection** on I2P |
| No object-level outputs | Predicts **10-class axis-aligned 3D boxes** |
| — | [`train_detection.py`](train_detection.py) — fine-tune detection head |
| — | [`infer_detection.py`](infer_detection.py) — inference + Open3D visualization |
| — | [`eval_detection.py`](eval_detection.py) — mAP@0.25 / mAP@0.50 evaluation |
| — | [`i2p_only.py`](i2p_only.py), [`i2p_objectron.py`](i2p_objectron.py) — experimental YOLO pipelines |

### Architecture

```mermaid
flowchart LR
    subgraph views [3ViewTriplet]
        V0[View0]
        V1[View1_Ref]
        V2[View2]
    end
    subgraph backbone [Frozen_I2P_Backbone]
        ENC[ViT_Encoder]
        DEC[Multiview_Decoder]
        PTS[PointMap_Heads]
    end
    subgraph head [Trainable_DETR_Head]
        Q[10_Object_Queries]
        TD[6Layer_Transformer_Decoder]
        OUT["pred_logits + pred_boxes"]
    end
    V0 --> ENC
    V1 --> ENC
    V2 --> ENC
    ENC --> DEC
    DEC --> PTS
    DEC --> TD
    Q --> TD
    TD --> OUT
```

---

## Method Overview

### Backbone (frozen)

The I2P model ([`Image2PointsModel`](slam3r/models.py)) is initialized from the pretrained SLAM3R checkpoint [`siyan824/slam3r_i2p`](https://huggingface.co/siyan824/slam3r_i2p). During detection training, **all backbone parameters are frozen** via `set_freeze('detr_head_only')`. Only the detection head (~49M parameters, ~8.4% of the full model) is updated.

### Detection Head

[`ThreeDETRHead`](slam3r/heads/detr_head.py) attaches to the reference-view decoder tokens:

- **10 learnable object queries**
- **6 transformer decoder layers** (8 attention heads, FFN dim 2048)
- Predicts **6D axis-aligned boxes**: `[cx, cy, cz, l, w, h]` with positive extents via `exp()`
- **11-way classification** (10 foreground classes + background)

### Loss Function

[`DETR3DLoss`](slam3r/detr_loss.py) uses:

- **Hungarian matching** between predictions and ground truth
- **Focal cross-entropy** (γ = 2.0) with background down-weighting (0.5)
- **L1 bounding-box regression** (weight λ_bbox = 10.0)
- **3D GIoU loss** for axis-aligned boxes (weight λ_giou = 2.0)
- **Auxiliary losses** from intermediate decoder layers

### Object Classes

| ID | Class | ID | Class |
|----|-------|----|-------|
| 0 | chair | 5 | microwave |
| 1 | bottle | 6 | couch |
| 2 | dining table | 7 | oven |
| 3 | tv | 8 | laptop |
| 4 | potted plant | 9 | suitcase |

Defined in [`slam3r/datasets/detection_dataset.py`](slam3r/datasets/detection_dataset.py).

### Training Hyperparameters

| Hyperparameter | Script Default | Paper / Recommended |
|----------------|----------------|---------------------|
| Optimizer | AdamW | AdamW |
| Learning rate | 5e-5 | 5e-5 |
| Min learning rate | 1e-6 | 1e-6 |
| Weight decay | 1e-4 | 1e-4 |
| LR schedule | Cosine + warmup | Cosine + warmup |
| Warmup epochs | 10 | 10 |
| Total epochs | 50 | **100** |
| Batch size | 2 | **8** |
| Gradient clip | 1.0 | 1.0 |
| Object queries | 10 | 10 |
| Decoder layers | 6 | 6 |

For best results, use the paper-recommended values for `--epochs` and `--batch_size` when GPU memory allows.

See the full technical write-up in [`docs/Rohan_Technical_Paper.pdf`](docs/Rohan_Technical_Paper.pdf).

---

## Repository Structure

```
SLAM3R_ObjectDetection/
├── train_detection.py          # Fine-tune DETR head (primary entry point)
├── infer_detection.py          # Inference + Open3D visualization
├── eval_detection.py           # mAP evaluation
├── i2p_only.py                 # Experimental: I2P + YOLO seg + 3D OBB
├── i2p_objectron.py            # Experimental: Objectron GT comparison
├── full_pipeline.py            # Full I2P+L2W reconstruction (no detection)
├── recon.py / app.py           # Original SLAM3R reconstruction demos
├── docs/
│   └── Rohan_Technical_Paper.pdf
├── slam3r/
│   ├── models.py               # Image2PointsModel with _detr_head
│   ├── heads/detr_head.py      # ThreeDETRHead
│   ├── detr_loss.py            # DETR3DLoss
│   └── datasets/detection_dataset.py
├── scripts/                    # Original SLAM3R demo scripts
├── requirements.txt
└── LICENSE
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/RohanSada/SLAM3R_ObjectDetection.git
cd SLAM3R_ObjectDetection
```

### 2. Create a conda environment

```bash
conda create -n slam3r_det python=3.11 cmake=3.14.0
conda activate slam3r_det
```

### 3. Install PyTorch

Install PyTorch according to your CUDA version. Example for CUDA 11.8:

```bash
pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 \
  --index-url https://download.pytorch.org/whl/cu118
```

For Apple Silicon (MPS), install the appropriate PyTorch build from [pytorch.org](https://pytorch.org).

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

This installs SLAM3R core dependencies plus detection-specific packages (`safetensors`, `open3d`, `ultralytics`).

**Optional** — ScanNet++ depth rendering (only needed for data preprocessing):

```bash
pip install pyrender
```

### 5. Set PYTHONPATH

All scripts expect the repository root on `PYTHONPATH`:

```bash
export PYTHONPATH=$(pwd):$PYTHONPATH
```

Add this to your shell profile for convenience.

### 6. Optional: accelerate with XFormers and RoPE CUDA kernels

```bash
pip install xformers==0.0.28.post2
cd slam3r/pos_embed/curope/
python setup.py build_ext --inplace
cd ../../../
```

### Platform notes

- **CUDA** is recommended for training.
- **Inference** supports CUDA, Apple Silicon (MPS), and CPU.
- Experimental scripts (`full_pipeline.py`, `i2p_only.py`) default to `device='mps'` — change as needed.

---

## Model Weights

| Model | Source | Notes |
|-------|--------|-------|
| I2P backbone | [`siyan824/slam3r_i2p`](https://huggingface.co/siyan824/slam3r_i2p) | Auto-downloaded from HuggingFace on first run |
| L2W model | [`siyan824/slam3r_l2w`](https://huggingface.co/siyan824/slam3r_l2w) | For full reconstruction only (`recon.py`, `full_pipeline.py`) |
| **Detection head** | **User-trained** | Train with `train_detection.py` — no pretrained weights are provided |

The I2P checkpoint does not contain `_detr_head` weights. Training and inference scripts handle this automatically by loading the backbone with `strict=False` and initializing the detection head randomly before fine-tuning.

---

## Dataset Format

The detection training pipeline expects a **JSONL annotation file** where each line describes one multi-view scene triplet. The dataset used in the technical report is private; you must prepare your own data in this format.

### Directory layout example

```
my_dataset/
├── scene_001/
│   ├── view_0.jpg
│   ├── view_1.jpg    # reference view (middle image)
│   └── view_2.jpg
├── scene_002/
│   ├── view_0.jpg
│   ├── view_1.jpg
│   └── view_2.jpg
└── annotations_3d.json
```

### JSONL schema

One JSON object per line in `annotations_3d.json`:

```json
{
  "images": [
    "/content/dataset/scene_001/view_0.jpg",
    "/content/dataset/scene_001/view_1.jpg",
    "/content/dataset/scene_001/view_2.jpg"
  ],
  "3d_annotations": [
    {
      "class_name": "chair",
      "center": [0.12, -0.05, 1.80],
      "extent": [0.45, 0.50, 0.90]
    }
  ]
}
```

### Field definitions

| Field | Description |
|-------|-------------|
| `images` | List of exactly **3 RGB image paths** forming a multi-view triplet |
| `3d_annotations` | List of 3D object instances in the scene |
| `class_name` | One of the 10 supported class names (see table above) |
| `center` | `[cx, cy, cz]` — 3D center in the **reference camera frame**, meters |
| `extent` | `[l, w, h]` — axis-aligned box dimensions in meters |

### Preprocessing rules

The dataset loader ([`Detection3DDataset`](slam3r/datasets/detection_dataset.py)) applies:

1. **Path remapping**: `/content/dataset/` prefix in JSON paths is replaced by your `--data_root`
2. **Class filtering**: Only the 10 supported classes are kept; scenes with no valid annotations are dropped
3. **Image preprocessing** (same as SLAM3R): EXIF orientation correction → resize short side to 224 → center crop to 224×224 → normalize to [-1, 1]
4. **Reference view**: The middle image (index 1) is the reference view (`ref_id=1`)
5. **Train/val split**: Deterministic 80/20 split with `seed=42`

### Reference dataset statistics (from technical report)

| Statistic | Value |
|-----------|-------|
| Total scene triplets | 13,087 |
| Average objects per scene | ~4 |
| Training scenes (80%) | 10,470 |
| Validation scenes (20%) | 2,617 |
| Image resolution | 224 × 224 |
| Views per sample | 3 |

---

## Training

Fine-tune the detection head on your annotated dataset:

```bash
export PYTHONPATH=$(pwd):$PYTHONPATH

python train_detection.py \
  --annotations /path/to/annotations_3d.json \
  --data_root /path/to/my_dataset/ \
  --pretrained siyan824/slam3r_i2p \
  --epochs 100 \
  --batch_size 8 \
  --lr 5e-5 \
  --output_dir ./output_detection/ \
  --amp
```

### Key arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--annotations` | required | Path to JSONL annotation file |
| `--data_root` | required | Local root directory for images |
| `--pretrained` | `siyan824/slam3r_i2p` | HuggingFace ID or local checkpoint |
| `--epochs` | 50 | Number of training epochs |
| `--batch_size` | 2 | Batch size |
| `--lr` | 5e-5 | Peak learning rate |
| `--split_ratio` | 0.8 | Train/val split ratio |
| `--bbox_weight` | 10.0 | L1 bbox loss weight |
| `--giou_weight` | 2.0 | 3D GIoU loss weight |
| `--amp` | off | Enable automatic mixed precision |
| `--resume` | None | Resume from a checkpoint |
| `--output_dir` | `./output_detection/` | Output directory |

### Outputs

Training writes the following to `--output_dir`:

| File | Description |
|------|-------------|
| `checkpoint-best.pth` | Best validation-loss checkpoint |
| `checkpoint-last.pth` | Most recent checkpoint |
| `checkpoint-{epoch}.pth` | Periodic snapshots (every `--save_freq` epochs) |
| `detr_head_latest.pth` | Detection head weights only (smaller file) |
| `training_log.csv` | Per-epoch loss metrics |
| `args.json` | Saved training configuration |
| TensorBoard logs | Scalar plots for all loss components |

### Monitor training

```bash
tensorboard --logdir output_detection/
```

### Resume training

```bash
python train_detection.py \
  --annotations /path/to/annotations_3d.json \
  --data_root /path/to/my_dataset/ \
  --resume ./output_detection/checkpoint-last.pth \
  --output_dir ./output_detection/
```

### Reference training results (from technical report)

Best validation losses achieved during fine-tuning:

| Loss Component | Train | Validation |
|----------------|-------|------------|
| Total loss | 4.35 | 4.77 |
| Classification | 0.067 | 0.120 |
| L1 bbox | 0.054 | 0.068 |
| 3D GIoU | 0.683 | 0.706 |

---

## Inference

Run detection on a folder of images and visualize results in Open3D:

```bash
export PYTHONPATH=$(pwd):$PYTHONPATH

python infer_detection.py \
  --images /path/to/image_folder/ \
  --checkpoint ./output_detection/checkpoint-best.pth \
  --pretrained siyan824/slam3r_i2p \
  --conf_threshold 0.3 \
  --nms_iou_threshold 0.25 \
  --output_dir ./inference_output/
```

### Behavior

- Images are loaded in sorted filename order and processed as **sliding triplets** (3 images per forward pass; if more than 3 images are present, windows slide across the sequence)
- Produces a reconstructed point cloud with predicted 3D bounding boxes overlaid
- Opens an interactive **Open3D** viewer unless `--no_display` is set

### Key arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--images` | required | Directory containing input images |
| `--checkpoint` | required | Trained detection checkpoint (`.pth`) |
| `--conf_threshold` | 0.3 | Minimum class confidence to keep a detection |
| `--nms_iou_threshold` | 0.25 | Per-class 3D NMS IoU threshold (0 = disable) |
| `--point_conf_threshold` | 1.5 | Confidence threshold for point cloud filtering |
| `--no_display` | off | Skip interactive visualization |

### Output files

**`point_cloud.ply`** — Combined 3D point cloud from all triplets.

**`detections.json`** — Structured detection results:

```json
[
  {
    "triplet_index": 0,
    "ref_image": "view_1.jpg",
    "images": ["view_0.jpg", "view_1.jpg", "view_2.jpg"],
    "detections": [
      {
        "class_id": 0,
        "class_name": "chair",
        "confidence": 0.8521,
        "center": [0.12, -0.05, 1.80],
        "extent": [0.45, 0.50, 0.90]
      }
    ]
  }
]
```

---

## Evaluation

Compute per-class Average Precision and mAP on your validation split:

```bash
export PYTHONPATH=$(pwd):$PYTHONPATH

python eval_detection.py \
  --annotations /path/to/annotations_3d.json \
  --data_root /path/to/my_dataset/ \
  --checkpoint ./output_detection/checkpoint-best.pth \
  --pretrained siyan824/slam3r_i2p \
  --split val \
  --split_ratio 0.8 \
  --output_dir ./eval_results/
```

> **Important:** Use `--split val --split_ratio 0.8` to evaluate on the same validation set used during training. These must match the values passed to `train_detection.py`.

### Key arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--split` | `val` | Dataset split (`train` or `val`) |
| `--split_ratio` | 0.8 | Must match training split ratio |
| `--conf_threshold` | 0.01 | Low threshold for mAP computation |
| `--iou_thresholds` | 0.25 0.50 | 3D IoU thresholds for AP |

### Output

Results are saved to `eval_results/map_results.csv` with per-class AP and overall mAP at each IoU threshold.

---

## Experimental Pipelines

These scripts explore alternative detection approaches and are **not** part of the main DETR training workflow. They require `ultralytics` (YOLO).

### `i2p_only.py` — I2P + YOLO segmentation + 3D OBB

Combines SLAM3R I2P point clouds with YOLOv8x instance segmentation, then applies statistical outlier removal and DBSCAN clustering to extract oriented bounding boxes.

Edit `INPUT_IMAGE_DIR` at the bottom of the script, then run:

```bash
python i2p_only.py
```

### `i2p_objectron.py` — Objectron benchmark comparison

Same pipeline as `i2p_only.py`, with Google Objectron `.npz` ground-truth boxes for scale alignment and 6-DOF bounding box extraction.

Edit paths in the `__main__` block:

```bash
python i2p_objectron.py
```

### `full_pipeline.py` — Full SLAM3R reconstruction

End-to-end I2P + L2W dense scene reconstruction without the detection head. Edit `INPUT_IMAGE_DIR` and run:

```bash
python full_pipeline.py
```

---

## Original SLAM3R Reconstruction

This repository retains the full original SLAM3R reconstruction stack. For dense scene reconstruction without detection:

```bash
# Replica demo (download data first — see original SLAM3R README)
bash scripts/demo_replica.sh

# Wild/outdoor demo
bash scripts/demo_wild.sh

# Gradio web interface
python app.py              # offline mode
python app.py --online     # online streaming mode

# Direct reconstruction
python recon.py --test_name Wild_demo --dataset data/wild/Library
```

For parameter tuning, dataset preprocessing, and evaluation on Replica, refer to the [original SLAM3R README](https://github.com/PKU-VCL-3DV/SLAM3R/blob/main/README.md).

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `from_pretrained` fails due to missing `_detr_head` keys | Scripts automatically fall back to `safetensors` loading with `strict=False` |
| `ModuleNotFoundError: open3d` | `pip install open3d` |
| `ModuleNotFoundError: ultralytics` | `pip install ultralytics` (only needed for experimental YOLO scripts) |
| CUDA out of memory during training | Reduce `--batch_size`, enable `--amp` |
| Image paths not found | Ensure `--data_root` is set correctly; paths in JSON use `/content/dataset/` prefix which is remapped automatically |
| Eval metrics don't match training validation | Use `--split val --split_ratio 0.8` in `eval_detection.py` |
| Loss becomes NaN | Lower learning rate or reduce batch size; training skips non-finite batches automatically |
| Open3D window doesn't appear on headless server | Pass `--no_display` and inspect `point_cloud.ply` / `detections.json` instead |

---

## Citation

If you use this detection extension, please cite both the original SLAM3R paper and this work:

**SLAM3R (backbone):**

```bibtex
@article{slam3r,
  title={SLAM3R: Real-Time Dense Scene Reconstruction from Monocular RGB Videos},
  author={Liu, Yuzheng and Dong, Siyan and Wang, Shuzhe and Yin, Yingda and Yang, Yanchao and Fan, Qingnan and Chen, Baoquan},
  journal={arXiv preprint arXiv:2412.09401},
  year={2024}
}
```

**This work (3D detection extension):**

```bibtex
@misc{sada2025slam3rdet,
  title={3D Axis-Aligned Object Detection from Multi-View Reconstruction Features: A DETR-Style Detection Head for SLAM3R},
  author={Sada, Rohan},
  year={2025},
  institution={Rutgers University--New Brunswick},
  howpublished={Technical Report}
}
```

---

## License and Acknowledgments

This project builds on [SLAM3R](https://github.com/PKU-VCL-3DV/SLAM3R) (CVPR 2025 Highlight) and is released under the same [CC BY-NC-SA 4.0 License](LICENSE).

### Acknowledgments

- **SLAM3R** authors (PKU-VCL-3DV) for the reconstruction backbone and pretrained weights
- **DUSt3R** and **DETR** for architectural inspiration
- **HuggingFace** for hosting `siyan824/slam3r_i2p` and `siyan824/slam3r_l2w`
- Original SLAM3R implementations based on [CroCo](https://github.com/naver/croco), [DUSt3R](https://github.com/naver/dust3r), [NICER-SLAM](https://github.com/cvg/nicer-slam), and [Spann3R](https://github.com/HengyiWang/spann3r)
