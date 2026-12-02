"""Geometry targets and losses derived from the fractional presence raster.

These operations deliberately supervise the existing presence output rather
than adding checkpoint-incompatible model heads.  A historical checkpoint can
therefore initialize a geometry-focused refinement without discarding any
learnt weights.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _dilate(values: torch.Tensor, radius: int) -> torch.Tensor:
    if radius < 0:
        raise ValueError("radius must be non-negative")
    if radius == 0:
        return values
    kernel = 2 * radius + 1
    return F.max_pool2d(values, kernel, stride=1, padding=radius)


def _erode(values: torch.Tensor, radius: int) -> torch.Tensor:
    return 1 - _dilate(1 - values, radius)


def valid_neighbourhood(supervision: torch.Tensor, radius: int) -> torch.Tensor:
    """Pixels whose complete neighbourhood is supervised."""
    return _erode(supervision.float().clamp(0, 1), radius)


def morphological_boundary(values: torch.Tensor, radius: int = 1) -> torch.Tensor:
    """Differentiable morphological gradient in ``[0, 1]``."""
    values = values.float().clamp(0, 1)
    return (_dilate(values, radius) - _erode(values, radius)).clamp(0, 1)


def binary_boundary(values: torch.Tensor, threshold: float = 0.3,
                    radius: int = 1) -> torch.Tensor:
    mask = (values.float() > threshold).float()
    return morphological_boundary(mask, radius) > 0


def boundary_dice_loss(probability: torch.Tensor, target: torch.Tensor,
                       supervision: torch.Tensor, *, threshold: float = 0.3,
                       radius: int = 1, eps: float = 1.0) -> torch.Tensor:
    """Soft Dice between predicted and reference boundary bands."""
    valid = valid_neighbourhood(supervision, radius)
    predicted = morphological_boundary(probability, radius) * valid
    reference = binary_boundary(target, threshold, radius).float() * valid
    dimensions = (1, 2, 3)
    numerator = 2 * (predicted * reference).sum(dimensions) + eps
    denominator = predicted.sum(dimensions) + reference.sum(dimensions) + eps
    return (1 - numerator / denominator).mean()


def truncated_boundary_distance(target: torch.Tensor, *, threshold: float = 0.3,
                                boundary_radius: int = 1,
                                max_distance: int = 4) -> torch.Tensor:
    """Unsigned pixel distance to the reference boundary, truncated at radius.

    A value of zero is on the boundary and one is at or beyond
    ``max_distance``. The calculation stays in torch and is deterministic on
    CPU or GPU.
    """
    if max_distance < 1:
        raise ValueError("max_distance must be positive")
    boundary = binary_boundary(
        target, threshold=threshold, radius=boundary_radius)
    distance = torch.ones_like(target, dtype=torch.float32)
    reached = boundary
    distance = torch.where(boundary, torch.zeros_like(distance), distance)
    frontier = boundary.float()
    for step in range(1, max_distance + 1):
        frontier = _dilate(frontier, 1)
        frontier_mask = frontier > 0
        newly_reached = frontier_mask & ~reached
        distance = torch.where(
            newly_reached,
            torch.full_like(distance, step / max_distance),
            distance,
        )
        reached |= newly_reached
    return distance


def boundary_distance_loss(probability: torch.Tensor, target: torch.Tensor,
                           supervision: torch.Tensor, *, threshold: float = 0.3,
                           boundary_radius: int = 1,
                           max_distance: int = 4) -> torch.Tensor:
    """Presence error weighted by proximity to a reference boundary.

    This penalizes filled streets, merged buildings and displaced edges while
    leaving the native fractional Open Buildings raster as the regression
    target.
    """
    distance = truncated_boundary_distance(
        target,
        threshold=threshold,
        boundary_radius=boundary_radius,
        max_distance=max_distance,
    )
    valid = valid_neighbourhood(
        supervision, boundary_radius + max_distance)
    weight = (1 - distance) * valid
    error = (probability - target).abs()
    return (error * weight).sum() / weight.sum().clamp(1)


def signed_boundary_distance_target(
        target: torch.Tensor, *, threshold: float = 0.3,
        boundary_radius: int = 1, max_distance: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Signed, truncated distance target and its near-boundary valid band.

    Distances are zero on the morphological boundary, positive inside the
    footprint and negative outside. Only pixels strictly nearer than the
    truncation radius are supervised; this keeps the auxiliary task focused
    on geometry instead of letting the much larger distant background win.
    """
    distance = truncated_boundary_distance(
        target,
        threshold=threshold,
        boundary_radius=boundary_radius,
        max_distance=max_distance,
    )
    inside = target.float() > threshold
    sign = torch.where(inside, torch.ones_like(distance), -torch.ones_like(distance))
    return sign * distance, distance < 1


def auxiliary_boundary_loss(
        logits: torch.Tensor, target: torch.Tensor, supervision: torch.Tensor,
        *, threshold: float = 0.3, radius: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Balanced BCE plus soft Dice for an explicit boundary-logit head."""
    valid = valid_neighbourhood(supervision, radius)
    reference = binary_boundary(target, threshold, radius).float()
    valid_pixels = valid.sum().clamp(1)
    positive = (reference * valid).sum().clamp(1)
    negative = ((1 - reference) * valid).sum().clamp(1)
    pos_weight = (negative / positive).detach().clamp(1, 20)
    bce_map = F.binary_cross_entropy_with_logits(
        logits.float(), reference, pos_weight=pos_weight, reduction="none")
    bce = (bce_map * valid).sum() / valid_pixels
    probability = torch.sigmoid(logits.float())
    dimensions = (1, 2, 3)
    numerator = 2 * (probability * reference * valid).sum(dimensions) + 1.0
    denominator = (
        (probability * valid).sum(dimensions)
        + (reference * valid).sum(dimensions)
        + 1.0
    )
    dice = (1 - numerator / denominator).mean()
    return bce + dice, bce, dice


def auxiliary_distance_loss(
        prediction: torch.Tensor, target: torch.Tensor,
        supervision: torch.Tensor, *, threshold: float = 0.3,
        boundary_radius: int = 1, max_distance: int = 4,
) -> torch.Tensor:
    """Smooth-L1 regression of signed distance in the boundary neighbourhood."""
    reference, band = signed_boundary_distance_target(
        target,
        threshold=threshold,
        boundary_radius=boundary_radius,
        max_distance=max_distance,
    )
    valid = (
        valid_neighbourhood(supervision, boundary_radius + max_distance)
        * band.float()
    )
    error = F.smooth_l1_loss(
        prediction.float(), reference, reduction="none")
    return (error * valid).sum() / valid.sum().clamp(1)


def boundary_confusion(probability: torch.Tensor, target: torch.Tensor,
                       supervision: torch.Tensor, *, threshold: float = 0.3,
                       radius: int = 1, tolerance: int = 2) -> dict[str, float]:
    """Tolerance-aware boundary precision/recall sufficient statistics."""
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    valid = valid_neighbourhood(supervision, radius + tolerance) > 0.5
    predicted = binary_boundary(probability, threshold, radius) & valid
    reference = binary_boundary(target, threshold, radius) & valid
    predicted_match = predicted & (_dilate(reference.float(), tolerance) > 0)
    reference_match = reference & (_dilate(predicted.float(), tolerance) > 0)
    return {
        "predicted": float(predicted.sum().item()),
        "reference": float(reference.sum().item()),
        "predicted_match": float(predicted_match.sum().item()),
        "reference_match": float(reference_match.sum().item()),
    }


def boundary_head_confusion(
        boundary_probability: torch.Tensor, target: torch.Tensor,
        supervision: torch.Tensor, *, prediction_threshold: float = 0.5,
        target_threshold: float = 0.3, radius: int = 1, tolerance: int = 2,
) -> dict[str, float]:
    """Tolerance-aware confusion for an explicit boundary probability head."""
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    valid = valid_neighbourhood(supervision, radius + tolerance) > 0.5
    predicted = (boundary_probability.float() > prediction_threshold) & valid
    reference = binary_boundary(target, target_threshold, radius) & valid
    predicted_match = predicted & (_dilate(reference.float(), tolerance) > 0)
    reference_match = reference & (_dilate(predicted.float(), tolerance) > 0)
    return {
        "predicted": float(predicted.sum().item()),
        "reference": float(reference.sum().item()),
        "predicted_match": float(predicted_match.sum().item()),
        "reference_match": float(reference_match.sum().item()),
    }
