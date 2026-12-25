# 3D Object Detection on ARKitScenes with SLAM3R + 3DETR

**[Rohan Sada](https://github.com/RohanSada)** · Rutgers University–New Brunswick

Finds furniture and appliances in indoor videos and places a 3D box around each one: its class, position, size and rotation, in metres. The model works from RGB frames and the camera poses that ARKit records. It doesn't need the LiDAR depth. For ordinary videos and photos, the camera poses are estimated.

This repository has the full pipeline: dataset preparation, training, evaluation, results, inference and a [demo page](#demo-try-it-on-your-own-room) for your own videos.

![Detections in a room the model never saw during training](results/inference_example.jpg)

*Output of `inference/infer.py` on validation video 42446137 (selected frames).*

## Demo: try it on your own room

![The demo page](results/demo.jpg)

```bash
git clone https://github.com/RohanSada/SLAM3R_ObjectDetection.git
cd SLAM3R_ObjectDetection
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r demo/requirements.txt
python demo/app.py
```

Then open http://127.0.0.1:7860. Everything runs on your computer, and your files stay on it. Tested with Python 3.11 on a Mac with 8 GB of memory. The first start downloads the model weights (2.9 GB).

- **Upload** a video, 3 or more overlapping photos, or an ARKitScenes video id.
- **See** the room in 3D with a box around each object, a table of sizes, and the frames with their boxes. The 3D room (`.glb`) and the boxes (`.json`) can be downloaded.
- **For good results,** film one room for 10 to 60 seconds and move slowly. The model only sees the middle square of each frame, so upright videos lose the top and bottom.

Your own videos have no ARKit data, so the camera's tilt, lens and path are worked out from SLAM3R's 3D points ([how](inference/ordinary_video.py)). The boxes are less exact than the scores below. In one validation room with 13 labelled objects:

| Input | Objects found | False boxes | Scene mAP@0.25 |
|---|---|---|---|
| Video with ARKit camera poses | 11 | 0 | 0.86 |
| Same video without any ARKit data | 10 | 1 | 0.74 |

This is a single room, so take it as an example rather than a benchmark. Sizes are estimates.

## Results

Official ARKitScenes 3D detection validation split: 549 videos, 44,935 frames, 17 classes.

| Input | Frame mAP@0.25 | Frame mAP@0.5 | Scene mAP@0.25 | Scene mAP@0.5 |
|---|---|---|---|---|
| **RGB + camera poses** (default) | 0.624 | 0.409 | **0.762** | **0.566** |
| RGB + camera tilt | 0.612 | 0.382 | 0.754 | 0.556 |
| RGB + camera poses + LiDAR scale | 0.654 | 0.495 | 0.798 | 0.633 |

- **Frame** scores each frame on its own. **Scene** merges the detections from a whole video and compares them with every labelled object in the room.
- **mAP@0.25 / 0.5** counts a box as correct when it overlaps the true box by at least 25% / 50% (3D IoU).
- Every row uses the camera tilt (which way is down) from ARKit, and ARKit poses to pick neighbouring frames and merge the scene.
- Best classes: bathtub, toilet, bed, refrigerator and sofa (scene AP@0.25 above 0.9). Weakest: TV/monitor (0.14), because a screen is only a few centimetres thick and a small distance error ruins the overlap.

Scores for every class are in [results/RESULTS.md](results/RESULTS.md), and the training curves are in [results/curves.png](results/curves.png).

![Predictions compared with the true boxes](results/predictions.png)

*Twelve random validation frames. Green: true boxes. Red: predictions.*

## How it works

```
3 video frames ──> SLAM3R ──> 3D points + features ──┐
                                                     ├──> metric scale ──> 3DETR ──> 3D boxes ──> merged over the video
middle frame ────> DINOv2 ──> image features ────────┘
```

1. **SLAM3R** turns three nearby frames into 3D points. Its geometry stays frozen, and a copy of its last 4 decoder blocks is fine-tuned to give features for detection.
2. **DINOv2** (fine-tuned) adds features for recognising what each object is.
3. **A scale head** converts SLAM3R's points, which have no fixed unit, to metres. It learns from LiDAR depth during training. The default mode doesn't use LiDAR afterwards.
4. **3DETR**, a transformer with 3 encoder and 6 decoder layers, predicts the boxes. Each decoder layer refines the box from the layer before.
5. **Merging** combines the detections of all frames into one box per object, using the camera poses.

| Training setting | Value |
|---|---|
| Training samples | 130,816 (3 frames each) |
| Length | 14 epochs, 32,753 steps, batch size 64 |
| Optimiser | AdamW, learning rate 2e-4 (new layers) and 2e-5 (pretrained layers) |
| Final weights | moving average (EMA) of the training weights |
| Hardware | one NVIDIA L40S (48 GB), about 11 hours |

## Repository

```
dataset_prep/   arkit.sh, run.sbatch      dataset commands and Slurm job
                arkit_dataset.py          download, labelling, checks
training/       train.sh, train.sbatch    training commands and Slurm job
                slam3r_3detr.py           model and loss
                train_3detr.py            training, validation and report
                arkit_eval.py             3D IoU, mAP and merging over a video
inference/      infer.py                  run the trained model on a video or photos
                ordinary_video.py         camera tilt, lens and path without ARKit
demo/           app.py, scene3d.py        demo page (Gradio) and the 3D room
results/        scores, training log, curves and example pictures
slam3r/         the parts of SLAM3R that the model uses
```

## Run the model from the command line

Tested with Python 3.11. A GPU is optional: NVIDIA and Apple GPUs are used when available.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python inference/infer.py --video my_room.mp4         # an ordinary video
python inference/infer.py --video folder_of_photos    # 3 or more overlapping photos of one room
python inference/infer.py --video 42446137            # an ARKitScenes video
```

ARKitScenes videos can be given as a video id (downloaded from Apple), a downloaded zip or an unpacked folder. They are prepared exactly as for the published scores. The first run also downloads the weights: SLAM3R, DINOv2 and the [trained model](https://github.com/RohanSada/SLAM3R_ObjectDetection/releases), about 2.9 GB in total.

Results are saved in `outputs/<name>/`:
- `boxes.json`: one box per object in the room, plus the detections in every frame
- `frames/`: every processed frame with its boxes drawn on it

## Prepare the dataset

Written for Rutgers Amarel. It should work on other Slurm clusters that have a `/scratch/$USER` folder. The download is about 450 GB.

```bash
bash dataset_prep/arkit.sh setup            # Python environment, once
bash dataset_prep/arkit.sh download smoke   # 5 videos, to test everything first
bash dataset_prep/arkit.sh build smoke
bash dataset_prep/arkit.sh download         # the full dataset
bash dataset_prep/arkit.sh build
bash dataset_prep/arkit.sh status
```

Wait for `DATASET READY` in the build log before training.

Two official training videos (41159521 and 41159526) are left out because they show a venue that is also in the validation split. Eight training videos have no venue id, so they couldn't be checked for this.

## Train and evaluate

```bash
bash training/train.sh setup      # PyTorch and pretrained weights, once
bash training/train.sh smoke      # short GPU test, prints how long the full run will take
bash training/train.sh run        # full training, then evaluation on all validation videos
bash training/train.sh status
bash training/train.sh results
```

Training saves its progress and continues by itself if the cluster stops the job. `CONFIG=slam3r_only bash training/train.sh run` trains a version without DINOv2.

## Credits and licence

Built on [SLAM3R](https://github.com/PKU-VCL-3DV/SLAM3R), [3DETR](https://github.com/facebookresearch/3detr), [DINOv2](https://github.com/facebookresearch/dinov2) and [ARKitScenes](https://github.com/apple/ARKitScenes). The `slam3r/` folder is a reduced copy of SLAM3R, with the parts this project doesn't use removed.

Released under [CC BY-NC-SA 4.0](LICENSE) (non-commercial), like SLAM3R. The dataset and the pictures from it are covered by Apple's ARKitScenes licence.
