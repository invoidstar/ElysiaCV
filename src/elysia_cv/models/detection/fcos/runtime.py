"""FCOS (Fully Convolutional One-Stage) detection runtime — build / train / test bridge.

Anchor-free single-stage detector with center-sampling target assignment,
per-FPN-level prediction, and NMS-based post-processing.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from elysia_cv.core.registry import BACKBONES, NECKS, HEADS, LOSSES

# ResNet-50 + FPN standard strides (P3 through P7)
STRIDES: list[int] = [8, 16, 32, 64, 128]


# ═══════════════════════════════════════════════════════════════════
# Model building
# ═══════════════════════════════════════════════════════════════════

def build_model(cfg: dict[str, Any]) -> nn.Module:
    """Build a detection model: Backbone → FPN → DetHead."""
    model_cfg = cfg.get("model", cfg)

    backbone_cfg = dict(model_cfg.get("backbone", {}))
    backbone_type = backbone_cfg.pop("type", "ResNet")
    backbone = BACKBONES.build({"type": backbone_type, **backbone_cfg})

    neck_cfg = dict(model_cfg.get("neck", {}))
    neck_type = neck_cfg.pop("type", "FPN")
    neck = NECKS.build({"type": neck_type, **neck_cfg})

    head_cfg = dict(model_cfg.get("head", {}))
    head_type = head_cfg.pop("type", "DetHead")
    head = HEADS.build({"type": head_type, **head_cfg})

    loss_weights = model_cfg.get("loss_weights", {"cls": 1.0, "reg": 1.0})
    model = DetectionModel(
        backbone=backbone, neck=neck, head=head, loss_weights=loss_weights,
    )

    pretrained = model_cfg.get("pretrained_path")
    if pretrained:
        state = torch.load(pretrained, map_location="cpu")
        model.load_state_dict(state, strict=False)

    return model


class DetectionModel(nn.Module):
    """Backbone → Neck → Head detection model."""

    def __init__(
        self,
        backbone: nn.Module,
        neck: nn.Module,
        head: nn.Module,
        loss_weights: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.head = head
        self.loss_weights = loss_weights or {"cls": 1.0, "reg": 1.0}

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        feats = self.backbone(x)
        if isinstance(feats, torch.Tensor):
            feats = [feats]
        pyramid = self.neck(feats)
        return self.head(pyramid)


# ═══════════════════════════════════════════════════════════════════
# Collate function — handles variable image sizes in a batch
# ═══════════════════════════════════════════════════════════════════

def _collate_detection_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Custom collate for detection: pad images to common max size.

    Images after keep_ratio resize may have different H×W; this pads
    them to the largest dimensions in the batch and stacks.
    """
    if not batch:
        return {}

    max_h = max(s["inputs"].shape[1] for s in batch)
    max_w = max(s["inputs"].shape[2] for s in batch)

    padded: list[torch.Tensor] = []
    for s in batch:
        img = s["inputs"]
        h, w = img.shape[1], img.shape[2]
        if h < max_h or w < max_w:
            img = F.pad(img, (0, max_w - w, 0, max_h - h))
        padded.append(img)

    collated = {
        "inputs": torch.stack(padded),                        # [B, C, max_H, max_W]
        "gt_bboxes": [s["gt_bboxes"] for s in batch],        # list of [N_i, 4]
        "gt_labels": [s["gt_labels"] for s in batch],         # list of [N_i]
        "image_id": [s.get("image_id", s.get("img_id", -1)) for s in batch],
        "img_path": [s.get("img_path", "") for s in batch],
        "pad_shape": (max_h, max_w),
    }
    # Counting datasets carry per-image target counts — propagate for MAE/RMSE.
    if any("count" in s for s in batch):
        collated["count"] = [int(s.get("count", 0)) for s in batch]
    return collated


# ═══════════════════════════════════════════════════════════════════
# Target assignment — FCOS-style center sampling
# ═══════════════════════════════════════════════════════════════════

def _assign_targets(
    cls_scores: list[torch.Tensor],   # [B, C, H_l, W_l] each
    gt_bboxes: list[torch.Tensor],    # [[N_0,4], [N_1,4], ...] per image in batch
    gt_labels: list[torch.Tensor],    # [[N_0], ...]
    num_classes: int,
    strides: list[int],
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Assign classification and regression targets for each FPN level.

    Returns:
        cls_targets: per-level [B, H_l, W_l] — 0 for bg, 1..C for classes
        reg_targets: per-level [B, 4, H_l, W_l] — (l, t, r, b) distances
        pos_masks:   per-level [B, H_l, W_l] — True where a box was matched
    """
    B = cls_scores[0].shape[0]
    device = cls_scores[0].device

    all_cls_targets: list[torch.Tensor] = []
    all_reg_targets: list[torch.Tensor] = []
    all_pos_masks:   list[torch.Tensor] = []

    for lvl, (scores, stride) in enumerate(zip(cls_scores, strides)):
        _, _, H, W = scores.shape
        cls_tar = torch.zeros(B, H, W, dtype=torch.long, device=device)
        reg_tar = torch.zeros(B, 4, H, W, dtype=torch.float32, device=device)
        pos_msk = torch.zeros(B, H, W, dtype=torch.bool, device=device)

        # Position centres are level-dependent only — hoisted out of the batch loop.
        ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * stride  # [H]
        xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) * stride  # [W]
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # [H, W]
        gx_flat = grid_x.reshape(-1)
        gy_flat = grid_y.reshape(-1)
        n_pos_grid = H * W

        for b in range(B):
            bboxes = gt_bboxes[b].to(device=device, dtype=torch.float32)  # [N_b, 4] xyxy
            labels = gt_labels[b].to(device=device)                        # [N_b]

            if bboxes.numel() == 0:
                continue

            x1 = bboxes[:, 0:1]
            y1 = bboxes[:, 1:2]
            x2 = bboxes[:, 2:3]
            y2 = bboxes[:, 3:4]

            # [N, HW] — which position centres fall inside each GT box
            inside = (
                (gx_flat.unsqueeze(0) >= x1)
                & (gx_flat.unsqueeze(0) <= x2)
                & (gy_flat.unsqueeze(0) >= y1)
                & (gy_flat.unsqueeze(0) <= y2)
            )

            # If no centre falls inside (tiny box), fall back to its nearest position
            no_centre = ~inside.any(dim=1)
            if bool(no_centre.any()):
                ci = (((y1 + y2) / 2.0) / stride).long().squeeze(1).clamp(0, H - 1)
                cj = (((x1 + x2) / 2.0) / stride).long().squeeze(1).clamp(0, W - 1)
                rows = torch.arange(bboxes.shape[0], device=device)[no_centre]
                inside[rows, ci[no_centre] * W + cj[no_centre]] = True

            # Conflict resolution: smallest GT area wins (ties → earlier box).
            areas = ((x2 - x1) * (y2 - y1)).squeeze(1)                     # [N]
            key = areas.unsqueeze(1).expand(-1, n_pos_grid).masked_fill(~inside, float("inf"))
            best_area, best_idx = key.min(dim=0)                           # [HW], [HW]
            valid = torch.isfinite(best_area)
            if not bool(valid.any()):
                continue

            owner = best_idx[valid]                                        # [K]
            cls_flat = cls_tar[b].reshape(-1)
            pos_flat = pos_msk[b].reshape(-1)
            cls_flat[valid] = labels[owner] + 1                            # 0=bg, 1..C=fg
            pos_flat[valid] = True

            gx_v = gx_flat[valid]
            gy_v = gy_flat[valid]
            x1v = x1.squeeze(1)[owner]
            y1v = y1.squeeze(1)[owner]
            x2v = x2.squeeze(1)[owner]
            y2v = y2.squeeze(1)[owner]

            reg_tar[b, 0].reshape(-1)[valid] = gx_v - x1v   # l
            reg_tar[b, 1].reshape(-1)[valid] = gy_v - y1v   # t
            reg_tar[b, 2].reshape(-1)[valid] = x2v - gx_v   # r
            reg_tar[b, 3].reshape(-1)[valid] = y2v - gy_v   # b

        all_cls_targets.append(cls_tar)
        all_reg_targets.append(reg_tar)
        all_pos_masks.append(pos_msk)

    return all_cls_targets, all_reg_targets, all_pos_masks


# ═══════════════════════════════════════════════════════════════════
# Loss computation
# ═══════════════════════════════════════════════════════════════════

def _sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Sigmoid focal loss (FCOS / RetinaNet style), element-wise.

    FCOS is a *dense binary* detector: every class is an independent
    sigmoid, background = all zeros.  Softmax cross-entropy does not apply
    here — with a single foreground class the softmax degenerates to a
    constant 1.0, so the loss (and its gradient) are identically zero.
    """
    p = torch.sigmoid(logits)
    ce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none",
    )
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    loss = ce * (1.0 - p_t).pow(gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss
    return loss


def _compute_cls_loss(
    cls_scores: list[torch.Tensor],
    cls_targets: list[torch.Tensor],
    pos_masks: list[torch.Tensor],
    num_classes: int,
    bg_weight: float = 1.0,
) -> torch.Tensor:
    """Classification loss: sigmoid focal loss, normalised by #positives.

    Target encoding (see ``_assign_targets``): 0=bg, 1..C=fg class index+1,
    which maps to a one-hot row over the C sigmoid outputs.
    """
    total: torch.Tensor | None = None
    n_pos_total = 0

    for scores, targets in zip(cls_scores, cls_targets):
        B, C, H, W = scores.shape
        logits = scores.permute(0, 2, 3, 1).reshape(-1, C)   # [B*H*W, C]
        tgt = targets.reshape(-1).long()                     # [B*H*W] 0..C

        onehot = torch.zeros_like(logits)
        fg = tgt > 0
        n_pos = int(fg.sum().item())
        n_pos_total += n_pos
        if n_pos == 0:
            continue
        onehot[fg, tgt[fg] - 1] = 1.0

        loss_sum = _sigmoid_focal_loss(logits, onehot).sum()
        total = loss_sum if total is None else total + loss_sum

    if total is None:
        return torch.tensor(0.0, device=cls_scores[0].device, requires_grad=True)
    return total / max(n_pos_total, 1)


def _compute_reg_loss(
    bbox_preds: list[torch.Tensor],
    reg_targets: list[torch.Tensor],
    pos_masks: list[torch.Tensor],
) -> torch.Tensor:
    """Regression loss: SmoothL1 on positive samples only."""
    reg_loss_fn = LOSSES.build({"type": "SmoothL1Loss", "beta": 1.0 / 9.0})

    total_loss = 0.0
    total_pos = 0

    for preds, targets, pos in zip(bbox_preds, reg_targets, pos_masks):
        B, _, H, W = preds.shape
        preds_flat = preds.permute(0, 2, 3, 1).reshape(-1, 4)    # [B*H*W, 4]
        targets_flat = targets.permute(0, 2, 3, 1).reshape(-1, 4)  # [B*H*W, 4]
        pos_flat = pos.reshape(-1)                                   # [B*H*W]

        if pos_flat.sum().item() == 0:
            continue

        loss = reg_loss_fn(preds_flat[pos_flat], targets_flat[pos_flat])
        total_loss += loss * pos_flat.sum().item()
        total_pos += pos_flat.sum().item()

    if total_pos == 0:
        return torch.tensor(0.0, device=bbox_preds[0].device, requires_grad=True)
    return total_loss / max(total_pos, 1)


# ═══════════════════════════════════════════════════════════════════
# Training / testing interface
# ═══════════════════════════════════════════════════════════════════

def forward_train(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: torch.device | None = None,
    loss_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """One training forward pass with real target assignment.

    Args:
        model: DetectionModel instance.
        batch: Collated batch dict with:
          - ``inputs``: [B, 3, H, W]
          - ``gt_bboxes``: list of [N_i, 4] tensors (xyxy)
          - ``gt_labels``:  list of [N_i] tensors (0-based class)
        loss_weights: Optional dict mapping loss keys to scalars,
            e.g. ``{"cls": 1.0, "reg": 1.0}``.  If None, reads
            ``model.loss_weights`` (set from config).

    Returns:
        dict with ``loss`` and ``losses``.
    """
    if loss_weights is None:
        loss_weights = getattr(model, "loss_weights", {})
    if not loss_weights:
        loss_weights = {}

    images = batch["inputs"]
    gt_bboxes = batch.get("gt_bboxes", [])
    gt_labels = batch.get("gt_labels", [])

    if device is not None:
        images = images.to(device, non_blocking=True)
        gt_bboxes = [b.to(device) if isinstance(b, torch.Tensor) else b
                      for b in gt_bboxes]
        gt_labels = [l.to(device) if isinstance(l, torch.Tensor) else l
                      for l in gt_labels]

    # 1. Forward through backbone + FPN + head
    outputs = model(images)
    cls_scores: list[torch.Tensor] = outputs["cls_score"]  # [B, C, H_l, W_l]
    bbox_preds: list[torch.Tensor] = outputs["bbox_pred"]  # [B, 4, H_l, W_l]

    num_classes = cls_scores[0].shape[1]

    # 2. Build strides list (match number of FPN levels)
    strides = STRIDES[-len(cls_scores):]  # in case num_outs < 5

    # 3. Assign targets per FPN level
    cls_targets, reg_targets, pos_masks = _assign_targets(
        cls_scores, gt_bboxes, gt_labels, num_classes, strides,
    )

    # 4. Compute losses
    cls_loss = _compute_cls_loss(cls_scores, cls_targets, pos_masks, num_classes)
    reg_loss = _compute_reg_loss(bbox_preds, reg_targets, pos_masks)

    w_cls = loss_weights.get("cls", 1.0)
    w_reg = loss_weights.get("reg", 1.0)

    loss = w_cls * cls_loss + w_reg * reg_loss

    return {
        "loss": loss,
        "losses": {
            "cls_loss": cls_loss.detach(),
            "reg_loss": reg_loss.detach(),
        },
        "metrics": {},
    }


def _decode_detections(
    cls_scores: list[torch.Tensor],
    bbox_preds: list[torch.Tensor],
    strides: list[int],
    score_thr: float = 0.05,
    nms_thr: float = 0.5,
    max_per_img: int = 100,
) -> list[dict[str, torch.Tensor]]:
    """Decode FCOS-style outputs into per-image detection results.

    Returns:
        List of dicts (one per image): ``{"bboxes": [K,4], "scores": [K], "labels": [K]}``.
    """
    B = cls_scores[0].shape[0]
    device = cls_scores[0].device
    num_classes = cls_scores[0].shape[1]

    all_bboxes: list[list[torch.Tensor]] = [[] for _ in range(B)]
    all_scores: list[list[torch.Tensor]] = [[] for _ in range(B)]
    all_labels: list[list[torch.Tensor]] = [[] for _ in range(B)]

    for lvl, (scores, preds, stride) in enumerate(zip(cls_scores, bbox_preds, strides)):
        _, _, H, W = scores.shape  # [B, C, H, W]

        # Map positions to image coordinates
        ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * stride
        xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) * stride
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # [H, W]

        # Per-position scores: take max across classes, apply sigmoid
        scores_lvl = scores.sigmoid()  # [B, C, H, W]
        max_scores, max_labels = scores_lvl.max(dim=1)  # [B, H, W]

        # Per-position bbox decode: l,t,r,b → x1,y1,x2,y2
        # bbox_preds: [B, 4, H, W] → (l, t, r, b)
        l = preds[:, 0, :, :]  # [B, H, W]
        t = preds[:, 1, :, :]
        r = preds[:, 2, :, :]
        b = preds[:, 3, :, :]

        # Gather per-image
        for bi in range(B):
            scores_bi = max_scores[bi]     # [H, W]
            labels_bi = max_labels[bi]     # [H, W]

            # Filter by score threshold
            keep = scores_bi > score_thr
            if not keep.any():
                continue

            sc = scores_bi[keep]
            lb = labels_bi[keep]
            cx = grid_x[keep]  # center x in image coords
            cy = grid_y[keep]
            left = l[bi][keep]
            top = t[bi][keep]
            right = r[bi][keep]
            bottom = b[bi][keep]

            boxes = torch.stack([
                cx - left, cy - top,
                cx + right, cy + bottom,
            ], dim=1)  # [K, 4]  xyxy

            all_bboxes[bi].append(boxes)
            all_scores[bi].append(sc)
            all_labels[bi].append(lb)

    # Gather per-image results + NMS
    results: list[dict[str, torch.Tensor]] = []
    for bi in range(B):
        if not all_bboxes[bi]:
            results.append({
                "bboxes": torch.zeros(0, 4, device=device),
                "scores": torch.zeros(0, device=device),
                "labels": torch.zeros(0, dtype=torch.long, device=device),
            })
            continue

        boxes = torch.cat(all_bboxes[bi], dim=0)    # [N, 4]
        scores = torch.cat(all_scores[bi], dim=0)    # [N]
        labels = torch.cat(all_labels[bi], dim=0)    # [N]

        # Keep top-K before NMS
        if len(scores) > 1000:
            topk = scores.topk(1000).indices
            boxes, scores, labels = boxes[topk], scores[topk], labels[topk]

        # Per-class NMS
        keep_mask = torch.zeros(len(scores), dtype=torch.bool, device=device)
        for cls in labels.unique():
            cls_mask = labels == cls
            cls_idx = cls_mask.nonzero(as_tuple=True)[0]
            cls_boxes = boxes[cls_idx]
            cls_scores = scores[cls_idx]

            keep_idx = _nms(cls_boxes, cls_scores, nms_thr, max_per_img)
            keep_mask[cls_idx[keep_idx]] = True

        results.append({
            "bboxes": boxes[keep_mask],
            "scores": scores[keep_mask],
            "labels": labels[keep_mask],
        })

    return results


def _nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thr: float, max_dets: int) -> torch.Tensor:
    """Pure-PyTorch NMS. Returns indices to keep."""
    if boxes.numel() == 0:
        return torch.tensor([], dtype=torch.long, device=boxes.device)

    # Sort by score descending
    order = scores.argsort(descending=True)
    keep: list[int] = []

    while order.numel() > 0 and len(keep) < max_dets:
        idx = order[0].item()
        keep.append(idx)
        if order.numel() == 1:
            break

        # IoU of highest-scoring box vs the rest
        box_a = boxes[idx].unsqueeze(0)  # [1, 4]
        box_b = boxes[order[1:]]          # [N-1, 4]

        # Compute IoU
        inter_x1 = torch.max(box_a[:, 0], box_b[:, 0])
        inter_y1 = torch.max(box_a[:, 1], box_b[:, 1])
        inter_x2 = torch.min(box_a[:, 2], box_b[:, 2])
        inter_y2 = torch.min(box_a[:, 3], box_b[:, 3])

        inter_w = (inter_x2 - inter_x1).clamp(min=0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0)
        inter_area = inter_w * inter_h

        area_a = (box_a[:, 2] - box_a[:, 0]) * (box_a[:, 3] - box_a[:, 1])
        area_b = (box_b[:, 2] - box_b[:, 0]) * (box_b[:, 3] - box_b[:, 1])
        iou = inter_area / (area_a + area_b - inter_area + 1e-6)

        rem = iou <= iou_thr
        order = order[1:][rem]

    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def forward_test(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run one eval forward pass with decoded detections."""
    images = batch["inputs"]
    if device is not None:
        images = images.to(device, non_blocking=True)

    with torch.no_grad():
        outputs = model(images)

    cls_scores = outputs["cls_score"]
    bbox_preds = outputs["bbox_pred"]
    strides = STRIDES[-len(cls_scores):]

    decoded = _decode_detections(cls_scores, bbox_preds, strides)

    return {
        "cls_score": [s.detach() for s in cls_scores],
        "bbox_pred": [b.detach() for b in bbox_preds],
        "pred_instances": decoded,  # list of {bboxes, scores, labels}
    }


def get_default_config() -> dict[str, Any]:
    return {
        "model": {
            "type": "fcos",
            "backbone": {"type": "ResNet", "depth": 50, "out_indices": [1, 2, 3, 4],
                         "pool_last": False},
            "neck": {"type": "FPN", "in_channels": [256, 512, 1024, 2048], "out_channels": 256},
            "head": {"type": "DetHead", "num_classes": 80},
            "loss_weights": {"cls": 1.0, "reg": 1.0},
        }
    }