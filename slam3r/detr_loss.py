import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


class HungarianMatcher(nn.Module):
    def __init__(self, cost_class: float = 1.0, cost_bbox: float = 5.0):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox

    @torch.no_grad()
    def forward(self, outputs, targets):
        bs, num_queries = outputs["pred_logits"].shape[:2]

        out_prob = outputs["pred_logits"].flatten(0, 1).softmax(-1)
        out_bbox = outputs["pred_boxes"].flatten(0, 1)

        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_bbox = torch.cat([v["boxes"] for v in targets])

        if len(tgt_ids) == 0:
            return [(torch.tensor([], dtype=torch.int64),
                     torch.tensor([], dtype=torch.int64)) for _ in range(bs)]

        # Classification cost
        cost_class = -out_prob[:, tgt_ids]

        # Bounding box cost (L1)
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)

        # Final cost matrix
        C = self.cost_bbox * cost_bbox + self.cost_class * cost_class
        C = C.view(bs, num_queries, -1).cpu()

        sizes = [len(v["boxes"]) for v in targets]
        indices = [linear_sum_assignment(c[i])
                   for i, c in enumerate(C.split(sizes, -1))]

        return [(torch.as_tensor(i, dtype=torch.int64),
                 torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]


# ═══════════════════════════════════════════════════════════════════════════════
# 3D GIoU for axis-aligned bounding boxes
# ═══════════════════════════════════════════════════════════════════════════════

def box3d_giou(pred_boxes, gt_boxes):
    """
    Compute Generalized 3D IoU between matched AABB pairs.

    Args:
        pred_boxes: (N, 6) [cx, cy, cz, l, w, h]
        gt_boxes:   (N, 6) [cx, cy, cz, l, w, h]

    Returns:
        giou: (N,) values in [-1, 1]  (higher is better)
    """
    # Convert center+extent → min/max
    pred_min = pred_boxes[:, :3] - pred_boxes[:, 3:6] / 2
    pred_max = pred_boxes[:, :3] + pred_boxes[:, 3:6] / 2
    gt_min = gt_boxes[:, :3] - gt_boxes[:, 3:6] / 2
    gt_max = gt_boxes[:, :3] + gt_boxes[:, 3:6] / 2

    # Intersection
    inter_min = torch.max(pred_min, gt_min)
    inter_max = torch.min(pred_max, gt_max)
    inter_dims = (inter_max - inter_min).clamp(min=0)
    inter_vol = inter_dims[:, 0] * inter_dims[:, 1] * inter_dims[:, 2]

    # Individual volumes
    pred_vol = pred_boxes[:, 3] * pred_boxes[:, 4] * pred_boxes[:, 5]
    gt_vol = gt_boxes[:, 3] * gt_boxes[:, 4] * gt_boxes[:, 5]

    # Union
    union_vol = pred_vol + gt_vol - inter_vol
    iou = inter_vol / union_vol.clamp(min=1e-8)

    # Enclosing box
    enclose_min = torch.min(pred_min, gt_min)
    enclose_max = torch.max(pred_max, gt_max)
    enclose_dims = (enclose_max - enclose_min).clamp(min=0)
    enclose_vol = enclose_dims[:, 0] * enclose_dims[:, 1] * enclose_dims[:, 2]

    # GIoU = IoU - (enclose_vol - union_vol) / enclose_vol
    giou = iou - (enclose_vol - union_vol) / enclose_vol.clamp(min=1e-8)
    return giou


# ═══════════════════════════════════════════════════════════════════════════════
# Loss
# ═══════════════════════════════════════════════════════════════════════════════

class DETR3DLoss(nn.Module):
    def __init__(self, num_classes, empty_weight=0.5, focal_gamma=2.0,
                 bbox_weight=10.0, giou_weight=2.0, aux_weight=1.0):
        """
        Args:
            num_classes:   number of foreground classes
            empty_weight:  CE weight for background class
            focal_gamma:   focal loss gamma (0 = standard CE)
            bbox_weight:   weight for L1 bbox loss in the total
            giou_weight:   weight for GIoU loss in the total
            aux_weight:    multiplier for auxiliary decoder-layer losses
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = HungarianMatcher()
        self.focal_gamma = focal_gamma
        self.bbox_weight = bbox_weight
        self.giou_weight = giou_weight
        self.aux_weight = aux_weight

        empty_weight_tensor = torch.ones(self.num_classes + 1)
        empty_weight_tensor[-1] = empty_weight
        self.register_buffer('empty_weight', empty_weight_tensor)

    # ── single-layer loss ─────────────────────────────────────────────────
    def _single_layer_loss(self, outputs, targets):
        """Compute CE + L1 + GIoU loss for one set of predictions."""
        indices = self.matcher(outputs, targets)

        pred_logits = outputs['pred_logits']
        pred_boxes = outputs['pred_boxes']
        idx = self._get_src_permutation_idx(indices)

        # 1. Classification loss (focal CE)
        target_classes_o = torch.cat(
            [t["labels"][J] for t, (_, J) in zip(targets, indices)]
        )
        target_classes = torch.full(
            pred_logits.shape[:2], self.num_classes,
            dtype=torch.int64, device=pred_logits.device
        )
        target_classes[idx] = target_classes_o

        ce = F.cross_entropy(
            pred_logits.transpose(1, 2), target_classes,
            weight=self.empty_weight, reduction='none'
        )
        if self.focal_gamma > 0:
            p_t = torch.exp(-ce)
            ce = ((1 - p_t) ** self.focal_gamma) * ce
        loss_ce = ce.mean()

        # 2. Bounding box L1 loss  (constant gradient — no vanishing near zero)
        loss_bbox = torch.tensor(0.0, device=pred_logits.device)
        loss_giou = torch.tensor(0.0, device=pred_logits.device)

        if len(target_classes_o) > 0:
            target_boxes = torch.cat(
                [t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0
            )
            matched_pred_boxes = pred_boxes[idx]

            loss_bbox = F.l1_loss(matched_pred_boxes, target_boxes, reduction='mean')

            # 3. GIoU loss  (directly optimizes volumetric overlap)
            giou = box3d_giou(matched_pred_boxes, target_boxes)
            loss_giou = (1.0 - giou).mean()

        return loss_ce, loss_bbox, loss_giou

    # ── forward ───────────────────────────────────────────────────────────
    def forward(self, outputs, targets):
        # Final-layer loss
        loss_ce, loss_bbox, loss_giou = self._single_layer_loss(outputs, targets)

        loss_total = (loss_ce
                      + self.bbox_weight * loss_bbox
                      + self.giou_weight * loss_giou)

        # Auxiliary losses from intermediate decoder layers
        loss_aux = torch.tensor(0.0, device=loss_ce.device)
        if 'aux_outputs' in outputs:
            for aux_out in outputs['aux_outputs']:
                aux_ce, aux_bbox, aux_giou = self._single_layer_loss(aux_out, targets)
                loss_aux = loss_aux + (aux_ce
                                       + self.bbox_weight * aux_bbox
                                       + self.giou_weight * aux_giou)
            n_aux = len(outputs['aux_outputs'])
            if n_aux > 0:
                loss_aux = loss_aux / n_aux
            loss_total = loss_total + self.aux_weight * loss_aux

        return {
            'loss_ce': loss_ce,
            'loss_bbox': loss_bbox,
            'loss_giou': loss_giou,
            'loss_aux': loss_aux,
            'loss_total': loss_total,
        }

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat(
            [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]
        )
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx
