# SLAM3R + 3DETR on ARKitScenes (full)

Validation: 44935 frames from 549 scenes. Trained for 32753 steps on 130816 triplets.

| Model input | per frame mAP@0.25 | mAP@0.5 | per scene mAP@0.25 | mAP@0.5 |
|---|---|---|---|---|
| RGB + ARKit camera poses | 0.624 | 0.409 | 0.762 | 0.566 |
| RGB + camera tilt | 0.612 | 0.382 | 0.754 | 0.556 |
| RGB + ARKit camera poses + LiDAR scale | 0.654 | 0.495 | 0.798 | 0.633 |

Per scene = detections of all frames of a video merged with the camera poses, scored against every annotated box of the scene.
Every row uses the camera tilt (which way is down) from ARKit, and ARKit poses to pick the neighbouring frames and merge the scene.
Correct per-frame detections (RGB + poses): median centre error 14 cm.

| Class | frame AP@0.25 | frame AP@0.5 | scene AP@0.25 | scene AP@0.5 |
|---|---|---|---|---|
| cabinet | 0.596 | 0.276 | 0.801 | 0.439 |
| refrigerator | 0.771 | 0.609 | 0.925 | 0.889 |
| shelf | 0.285 | 0.077 | 0.500 | 0.203 |
| stove | 0.451 | 0.170 | 0.511 | 0.273 |
| bed | 0.809 | 0.605 | 0.943 | 0.816 |
| sink | 0.777 | 0.385 | 0.843 | 0.519 |
| washer | 0.792 | 0.682 | 0.894 | 0.860 |
| toilet | 0.910 | 0.762 | 0.958 | 0.868 |
| bathtub | 0.902 | 0.767 | 0.973 | 0.967 |
| oven | 0.678 | 0.419 | 0.865 | 0.667 |
| dishwasher | 0.533 | 0.473 | 0.747 | 0.737 |
| fireplace | 0.554 | 0.173 | 0.782 | 0.350 |
| stool | 0.389 | 0.179 | 0.610 | 0.319 |
| chair | 0.665 | 0.427 | 0.746 | 0.414 |
| table | 0.643 | 0.356 | 0.806 | 0.546 |
| tv_monitor | 0.073 | 0.012 | 0.136 | 0.017 |
| sofa | 0.775 | 0.572 | 0.908 | 0.737 |
