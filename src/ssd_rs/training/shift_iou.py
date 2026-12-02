"""Registration-shift diagnostics for building-presence predictions.

All shifts are scored on the same interior pixels, avoiding the misleading
IoU gain that can otherwise come from discarding difficult border pixels.
"""
from __future__ import annotations

from collections import Counter

import numpy as np


def translate_probability(
        probability, dy: float, dx: float, *, mode: str = "bilinear"):
    """Translate a probability raster without moving the output grid.

    Positive ``dy``/``dx`` move predictions down/right.  Floating-point
    translations use PyTorch's bilinear sampler with ``align_corners=False``;
    this matches the interpolation convention used elsewhere in training.
    The returned tensor has the same ``(N, 1, H, W)`` shape as the input.
    """
    import torch
    import torch.nn.functional as F

    probability = torch.as_tensor(probability)
    if probability.ndim == 3:
        probability = probability[:, None]
    if probability.ndim != 4 or probability.shape[1] != 1:
        raise ValueError("probability must have shape (N, H, W) or (N, 1, H, W)")
    if mode not in {"bilinear", "nearest"}:
        raise ValueError("mode must be 'bilinear' or 'nearest'")
    height, width = probability.shape[-2:]
    theta = probability.new_tensor([
        [1.0, 0.0, -2.0 * float(dx) / width],
        [0.0, 1.0, -2.0 * float(dy) / height],
    ]).expand(probability.shape[0], -1, -1)
    grid = F.affine_grid(theta, probability.shape, align_corners=False)
    return F.grid_sample(
        probability, grid, mode=mode, padding_mode="zeros",
        align_corners=False)


def fractional_shift_surface(
        predicted: np.ndarray, target: np.ndarray, *,
        max_shift_pixels: float = 4.0, step_pixels: float = 0.25,
        prediction_threshold: float = 0.3, label_threshold: float = 0.3,
        device: str | None = None) -> dict:
    """Score bilinear prediction translations on a fixed interior support.

    ``predicted`` and ``target`` are fractional rasters shaped ``(N, H, W)``.
    Labels remain fixed; only predictions are sampled.  All candidate shifts
    use the same interior pixels, avoiding artificial gains from changing the
    scored border.  Positive shifts move the prediction down/right.
    """
    import torch

    predicted = np.asarray(predicted, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if predicted.shape != target.shape or predicted.ndim != 3:
        raise ValueError("predicted and target must have the same (N, H, W) shape")
    if max_shift_pixels < 0 or step_pixels <= 0:
        raise ValueError("shift radius must be non-negative and step positive")
    if max_shift_pixels * 2 >= min(predicted.shape[-2:]):
        raise ValueError("shift radius must be smaller than half the image")
    if not 0 < prediction_threshold < 1 or not 0 < label_threshold < 1:
        raise ValueError("thresholds must be strictly between zero and one")
    steps = max_shift_pixels / step_pixels
    if not np.isclose(steps, round(steps), atol=1e-7):
        raise ValueError("max_shift_pixels must be an exact multiple of step_pixels")

    torch_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu"))
    probability = torch.from_numpy(predicted).to(torch_device)[:, None]
    label = torch.from_numpy(target).to(torch_device)[:, None]
    border = int(np.ceil(max_shift_pixels))
    rows = slice(border, predicted.shape[-2] - border or None)
    cols = slice(border, predicted.shape[-1] - border or None)
    fixed_label = label[..., rows, cols]
    fixed_target = fixed_label > label_threshold
    foreground = fixed_label > label_threshold
    background = fixed_label < 0.05
    boundary = ~(foreground | background)
    actual = fixed_target.sum(dtype=torch.float64)
    offsets = np.arange(
        -round(steps), round(steps) + 1, dtype=np.int64) * step_pixels

    records = []
    with torch.no_grad():
        for dy in offsets:
            for dx in offsets:
                shifted = translate_probability(probability, float(dy), float(dx))
                shifted = shifted[..., rows, cols].float().clamp(0, 1)
                difference = shifted - fixed_label
                hard = shifted > prediction_threshold
                intersection = (hard & fixed_target).sum(dtype=torch.float64)
                union = (hard | fixed_target).sum(dtype=torch.float64)
                soft_intersection = torch.minimum(
                    shifted, fixed_label).sum(dtype=torch.float64)
                soft_union = torch.maximum(
                    shifted, fixed_label).sum(dtype=torch.float64)

                def stratum(mask):
                    pixels = mask.sum(dtype=torch.float64).clamp_min(1)
                    selected = difference[mask]
                    return (
                        selected.abs().sum(dtype=torch.float64) / pixels,
                        selected.square().sum(dtype=torch.float64) / pixels,
                    )

                foreground_mae, foreground_brier = stratum(foreground)
                boundary_mae, boundary_brier = stratum(boundary)
                records.append({
                    "dy_pixels": float(dy),
                    "dx_pixels": float(dx),
                    "hard_iou": float((intersection / union.clamp_min(1)).item()),
                    "hard_precision": float(
                        (intersection / hard.sum(dtype=torch.float64).clamp_min(1)).item()),
                    "hard_recall": float(
                        (intersection / actual.clamp_min(1)).item()),
                    "soft_iou": float(
                        (soft_intersection / soft_union.clamp_min(1)).item()),
                    "mae": float(difference.abs().mean(dtype=torch.float64).item()),
                    "brier": float(
                        difference.square().mean(dtype=torch.float64).item()),
                    "foreground_mae": float(foreground_mae.item()),
                    "foreground_brier": float(foreground_brier.item()),
                    "boundary_mae": float(boundary_mae.item()),
                    "boundary_brier": float(boundary_brier.item()),
                })

    zero = min(records, key=lambda item: (
        abs(item["dy_pixels"]) + abs(item["dx_pixels"]),
        abs(item["dy_pixels"]), abs(item["dx_pixels"])))
    objectives = {
        "hard_iou": max,
        "soft_iou": max,
        "mae": min,
        "brier": min,
        "foreground_mae": min,
        "foreground_brier": min,
        "boundary_mae": min,
        "boundary_brier": min,
    }
    best = {
        metric: chooser(records, key=lambda item: item[metric])
        for metric, chooser in objectives.items()
    }
    return {
        "samples": int(predicted.shape[0]),
        "height": int(predicted.shape[1]),
        "width": int(predicted.shape[2]),
        "max_shift_pixels": float(max_shift_pixels),
        "step_pixels": float(step_pixels),
        "prediction_threshold": float(prediction_threshold),
        "label_threshold": float(label_threshold),
        "fixed_border_pixels": border,
        "zero_shift": zero,
        "best": best,
        "surface": records,
    }


def shifted_iou_summary(predicted: np.ndarray, target: np.ndarray, radius: int) -> dict:
    """Compare fixed, best global, and per-sample-oracle translated IoU.

    ``predicted`` and ``target`` are boolean arrays shaped ``(N, H, W)``.
    A reported ``(dy, dx)`` means that the target window starting ``dy`` rows
    and ``dx`` columns away from the prediction was used. The oracle result is
    an upper-bound diagnostic, not a fair production metric.
    """
    predicted = np.asarray(predicted, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if predicted.shape != target.shape or predicted.ndim != 3:
        raise ValueError("predicted and target must have the same (N, H, W) shape")
    if 2 * radius >= min(predicted.shape[-2:]):
        raise ValueError("radius must be smaller than half the image")

    rows = slice(radius, predicted.shape[-2] - radius or None)
    cols = slice(radius, predicted.shape[-1] - radius or None)
    pred = predicted[:, rows, cols]
    # Put the zero/smallest translations first so exact IoU ties do not claim
    # an arbitrary maximum shift (especially for empty/empty samples).
    shifts = sorted(
        ((dy, dx) for dy in range(-radius, radius + 1)
         for dx in range(-radius, radius + 1)),
        key=lambda shift: (abs(shift[0]) + abs(shift[1]),
                           abs(shift[0]), abs(shift[1]), shift),
    )
    intersections, unions = [], []
    for dy, dx in shifts:
        shifted = target[:,
                         radius + dy:target.shape[-2] - radius + dy or None,
                         radius + dx:target.shape[-1] - radius + dx or None]
        intersections.append(np.logical_and(pred, shifted).sum((1, 2)))
        unions.append(np.logical_or(pred, shifted).sum((1, 2)))
    intersections = np.asarray(intersections, dtype=np.float64)
    unions = np.asarray(unions, dtype=np.float64)
    per_sample = np.divide(intersections, unions, out=np.ones_like(intersections),
                           where=unions > 0)
    zero = shifts.index((0, 0))
    global_iou = intersections.sum(1) / np.maximum(unions.sum(1), 1)
    best_global = int(global_iou.argmax())
    best_each = per_sample.argmax(0)
    oracle_intersection = intersections[best_each, np.arange(len(predicted))].sum()
    oracle_union = unions[best_each, np.arange(len(predicted))].sum()
    gains = per_sample[best_each, np.arange(len(predicted))] - per_sample[zero]
    choices = Counter(shifts[index] for index in best_each)
    return {
        "samples": int(len(predicted)),
        "radius_pixels": int(radius),
        "fixed_micro_iou": float(global_iou[zero]),
        "best_global_micro_iou": float(global_iou[best_global]),
        "best_global_shift_dy_dx": list(shifts[best_global]),
        "oracle_micro_iou": float(oracle_intersection / max(oracle_union, 1)),
        "oracle_mean_sample_iou": float(per_sample[best_each, np.arange(len(predicted))].mean()),
        "fixed_mean_sample_iou": float(per_sample[zero].mean()),
        "mean_sample_gain": float(gains.mean()),
        "median_sample_gain": float(np.median(gains)),
        "p90_sample_gain": float(np.quantile(gains, 0.9)),
        "fraction_gain_over_0_02": float((gains > 0.02).mean()),
        "most_common_oracle_shifts": [
            {"dy_dx": list(shift), "samples": int(count)}
            for shift, count in choices.most_common(10)
        ],
    }
