"""Structure-aware losses for the fractional Open Buildings presence raster.

The target is not merely a binary class mask: its fractional values are the
product we want to reproduce.  These losses therefore operate directly on
probabilities and retain BCE as the calibrated pointwise objective.  They
penalize missing spatial derivatives and frequency bands without thresholding
the target or introducing a separate geometry head.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .geometry import valid_neighbourhood


def _depthwise_filter(values: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    channels = values.shape[1]
    weight = kernel.to(device=values.device, dtype=values.dtype).expand(
        channels, 1, *kernel.shape[-2:])
    padded = F.pad(values, (1, 1, 1, 1), mode="replicate")
    return F.conv2d(padded, weight, groups=channels)


def _sobel(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    horizontal = values.new_tensor((
        (-1, 0, 1),
        (-2, 0, 2),
        (-1, 0, 1),
    )).reshape(1, 1, 3, 3) / 8
    vertical = horizontal.transpose(-1, -2)
    return (
        _depthwise_filter(values, horizontal),
        _depthwise_filter(values, vertical),
    )


def _laplacian(values: torch.Tensor) -> torch.Tensor:
    kernel = values.new_tensor((
        (0, -1, 0),
        (-1, 4, -1),
        (0, -1, 0),
    )).reshape(1, 1, 3, 3) / 4
    return _depthwise_filter(values, kernel)


def _charbonnier(error: torch.Tensor, epsilon: float = 1e-3) -> torch.Tensor:
    """Smooth robust L1 with an exact zero at zero residual."""
    return torch.sqrt(error.square() + epsilon**2) - epsilon


def _structure_weight(target: torch.Tensor,
                      supervision: torch.Tensor) -> torch.Tensor:
    """Retain global false-edge pressure while emphasizing building support."""
    valid = valid_neighbourhood(supervision, 1)
    with torch.no_grad():
        support = F.max_pool2d(
            target.float().clamp(0, 1), kernel_size=5, stride=1, padding=2)
        target_dx, target_dy = _sobel(target.float().clamp(0, 1))
        edge = torch.sqrt(target_dx.square() + target_dy.square()).clamp(0, 1)
        # Empty background retains weight 0.25, so isolated false structures
        # remain costly. True building support and transition pixels receive
        # most of the structural gradient.
        weight = 0.25 + support + 2 * edge
    return weight * valid


def presence_gradient_loss(
        probability: torch.Tensor, target: torch.Tensor,
        supervision: torch.Tensor,
) -> torch.Tensor:
    """Robust Sobel-gradient reconstruction loss on fractional probabilities."""
    probability = probability.float()
    target = target.float()
    supervision = supervision.float().clamp(0, 1)
    predicted_dx, predicted_dy = _sobel(probability)
    target_dx, target_dy = _sobel(target)
    error = torch.sqrt(
        (predicted_dx - target_dx).square()
        + (predicted_dy - target_dy).square()
        + 1e-6,
    ) - 1e-3
    weight = _structure_weight(target, supervision)
    return (error * weight).sum() / weight.sum().clamp(1)


def presence_laplacian_pyramid_loss(
        probability: torch.Tensor, target: torch.Tensor,
        supervision: torch.Tensor, levels: int = 3,
) -> torch.Tensor:
    """Robust fine-to-coarse Laplacian reconstruction loss.

    Comparing three pyramid levels penalizes smeared fine edges, merged nearby
    objects, and missing medium-scale street-grid structure. Coarser levels
    receive progressively less weight.
    """
    if levels < 1:
        raise ValueError("levels must be positive")
    probability = probability.float()
    target = target.float()
    supervision = supervision.float().clamp(0, 1)
    total = probability.new_zeros(())
    total_weight = 0.0
    for level in range(levels):
        band_error = _charbonnier(
            _laplacian(probability) - _laplacian(target))
        weight = _structure_weight(target, supervision)
        level_weight = 0.5**level
        total = total + level_weight * (
            (band_error * weight).sum() / weight.sum().clamp(1))
        total_weight += level_weight
        if level + 1 < levels and min(probability.shape[-2:]) >= 2:
            probability = F.avg_pool2d(
                probability, kernel_size=2, stride=2)
            target = F.avg_pool2d(target, kernel_size=2, stride=2)
            # Only retain cells whose four source pixels were supervised.
            supervision = (
                F.avg_pool2d(supervision, kernel_size=2, stride=2) > 0.999
            ).float()
        else:
            break
    return total / total_weight
