# SLAM3R + 3DETR on ARKitScenes

Detects oriented 3D bounding boxes for 17 indoor object classes from three RGB frames.

## Results
Official ARKitScenes validation split: 549 scans, 44,935 frames.

| Input | Frame mAP@0.25 | Frame mAP@0.5 | Scene mAP@0.25 | Scene mAP@0.5 |
|---|---|---|---|---|
| RGB + camera poses | 0.624 | 0.409 | **0.762** | **0.566** |
| RGB only | 0.612 | 0.382 | 0.754 | 0.556 |
| RGB + LiDAR scale | 0.654 | 0.495 | 0.798 | 0.633 |

Scene scores merge the detections from all frames of a video. Per-class scores are in [RESULTS.md](final_results/RESULTS.md).

![Predictions](final_results/predictions.png)

## Model
1. **SLAM3R** (geometry frozen, copy of the last 4 decoder blocks fine-tuned) turns 3 frames into 3D points and features.
2. **DINOv2** (fine-tuned) adds features for recognising objects.
3. **A scale head** converts SLAM3R's unitless points to metres.
4. **3DETR** (3 encoder and 6 decoder layers) predicts class, position, size and rotation.

Trained for 14 epochs (32,753 steps, batch size 64) on 130,816 samples, using one L40S GPU.

## Files
| File | Purpose |
|---|---|
| `arkit.sh`, `run.sbatch` | Dataset commands and Slurm job |
| `arkit_dataset.py` | Download, labelling and dataset checks |
| `train.sh`, `train.sbatch` | Training commands and Slurm job |
| `slam3r_3detr.py` | Model and loss |
| `train_3detr.py` | Training, validation inference and report |
| `arkit_eval.py` | 3D IoU, mAP and scene merging |

## Usage
Needs a Slurm cluster with a `/scratch/$USER` folder. Written for Rutgers Amarel.

### 1. Prepare the dataset
Wait for each build to print `DATASET READY` before training.
```bash
bash arkit.sh setup
bash arkit.sh download smoke
bash arkit.sh build smoke
bash arkit.sh download
bash arkit.sh build
bash arkit.sh status
```

### 2. Train and evaluate
Wait for the smoke test to finish before starting the full run.
```bash
bash train.sh setup
bash train.sh smoke
bash train.sh run
bash train.sh status
bash train.sh results
```

## Trained model
Download `model.pt` from this repo's Releases page. It holds only the trained layers, so the pretrained SLAM3R weights are also needed (`train.sh setup` downloads them).

## Credits
Built on [SLAM3R](https://github.com/PKU-VCL-3DV/SLAM3R), [3DETR](https://github.com/facebookresearch/3detr), [DINOv2](https://github.com/facebookresearch/dinov2) and [ARKitScenes](https://github.com/apple/ARKitScenes). Released under CC BY-NC-SA 4.0, like SLAM3R. The dataset has its own licence from Apple.