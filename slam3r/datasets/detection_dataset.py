import os
import json
import math
import numpy as np
import torch
from torch.utils.data import Dataset
import PIL.Image
from PIL.ImageOps import exif_transpose

from slam3r.utils.image import ImgNorm, _resize_pil_image

# Top 10 classes by frequency in the dataset
CLASS_NAMES = [
    'chair', 'bottle', 'dining table', 'tv', 'potted plant',
    'microwave', 'couch', 'oven', 'laptop', 'suitcase'
]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)  # 10


class Detection3DDataset(Dataset):
    """
    Dataset for 3D object detection fine-tuning of SLAM3R I2P model.
    Loads multi-view image triplets and 3D bounding box annotations from a JSONL file.

    Each sample returns:
        views: list of 3 dicts, each with 'img' (1,3,224,224) and 'true_shape' (1,2)
        targets: dict with 'labels' (N,) int64 and 'boxes' (N,7) float32
                 boxes are [cx, cy, cz, length, width, height, yaw]
    """

    def __init__(
        self,
        annotations_path: str,
        data_root: str,
        img_size: int = 224,
        split: str = 'train',
        split_ratio: float = 0.8,
        seed: int = 42,
    ):
        assert img_size == 224, "Only img_size=224 is supported"
        self.data_root = data_root
        self.img_size = img_size

        # Load JSONL
        with open(annotations_path, 'r') as f:
            all_entries = [json.loads(line) for line in f if line.strip()]

        # Filter annotations to top-10 classes and keep entries with at least one
        filtered_entries = []
        for entry in all_entries:
            anns = [a for a in entry['3d_annotations'] if a['class_name'] in CLASS_TO_IDX]
            if len(anns) > 0:
                entry = dict(entry)  # shallow copy
                entry['3d_annotations'] = anns
                filtered_entries.append(entry)

        # Deterministic train/val split
        rng = np.random.default_rng(seed)
        indices = np.arange(len(filtered_entries))
        rng.shuffle(indices)
        split_idx = int(len(filtered_entries) * split_ratio)

        if split == 'train':
            selected = indices[:split_idx]
        else:
            selected = indices[split_idx:]

        self.entries = [filtered_entries[i] for i in selected]

    def _load_image(self, img_path: str) -> dict:
        """Load and preprocess one image, replicating slam3r load_images() for size=224."""
        # Remap path from /content/dataset/ to local data_root
        local_path = img_path.replace('/content/dataset/', self.data_root)
        if not self.data_root.endswith('/'):
            local_path = img_path.replace('/content/dataset/', self.data_root + '/')

        img = exif_transpose(PIL.Image.open(local_path)).convert('RGB')
        W1, H1 = img.size

        # Resize short side to 224 (same logic as image.py load_images for size=224)
        img = _resize_pil_image(img, round(self.img_size * max(W1 / H1, H1 / W1)))

        # Center crop to square
        W, H = img.size
        cx, cy = W // 2, H // 2
        half = min(cx, cy)
        img = img.crop((cx - half, cy - half, cx + half, cy + half))

        return {
            'img': ImgNorm(img)[None],  # (1, 3, 224, 224)
            'true_shape': np.int32([img.size[::-1]]),  # (1, 2) as [H, W]
        }

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]

        # Load views
        views = [self._load_image(p) for p in entry['images']]

        # Build targets
        labels, boxes = [], []
        for ann in entry['3d_annotations']:
            labels.append(CLASS_TO_IDX[ann['class_name']])
            box = ann['center'] + ann['extent']
            boxes.append(box)

        targets = {
            'labels': torch.tensor(labels, dtype=torch.int64),
            'boxes': torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 8), dtype=torch.float32),
        }

        return views, targets


def detection_collate_fn(batch):
    """
    Custom collate that stacks view images across the batch
    but keeps targets as a list of dicts (variable-length annotations).
    """
    views_list, targets_list = zip(*batch)
    num_views = len(views_list[0])

    batched_views = []
    for v_idx in range(num_views):
        batched_views.append({
            'img': torch.cat([vs[v_idx]['img'] for vs in views_list], dim=0),
            'true_shape': torch.tensor(
                np.concatenate([vs[v_idx]['true_shape'] for vs in views_list], axis=0)
            ),
        })

    return batched_views, list(targets_list)