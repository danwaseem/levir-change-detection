from __future__ import annotations

import torch
import torch.nn.functional as F


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    numerator = 2.0 * (prob * target).sum(dims) + eps
    denominator = prob.sum(dims) + target.sum(dims) + eps
    return 1.0 - (numerator / denominator).mean()


def boundary_weighted_bce(logits: torch.Tensor, target: torch.Tensor, radius: int = 3) -> torch.Tensor:
    """BCE with extra weight on a band around the labeled change boundary."""
    per_pixel = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    changed = (target >= 0.5).float()
    kernel = 2 * radius + 1
    dilated = F.max_pool2d(changed, kernel, stride=1, padding=radius)
    eroded = 1.0 - F.max_pool2d(1.0 - changed, kernel, stride=1, padding=radius)
    boundary = (dilated - eroded) > 0.5
    band = F.max_pool2d(boundary.float(), kernel, stride=1, padding=radius)
    weight = 1.0 + 4.0 * band
    return (per_pixel * weight).sum() / weight.sum().clamp_min(1.0)


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor, kind: str = "bce_dice") -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    if kind == "bce":
        return bce
    if kind == "bce_dice":
        return bce + soft_dice_loss(logits, target)
    if kind == "bce_boundary":
        return boundary_weighted_bce(logits, target)
    raise ValueError(f"Unknown loss kind: {kind}")
