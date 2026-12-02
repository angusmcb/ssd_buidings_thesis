"""Spatial crop selection and stitching helpers used by train and eval.

These functions are deliberately model-independent so their sampling and
coverage guarantees can be unit tested without a GPU.
"""
from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence

import torch
import torch.nn.functional as F


Offset = tuple[int, int]


def sliding_positions(size: int, crop: int, stride: int | None = None) -> list[int]:
    """Start positions that cover ``size`` and always align the final edge."""
    if not 1 <= crop <= size:
        raise ValueError(f"crop must be in [1, {size}], got {crop}")
    stride = crop if stride in (None, 0) else stride
    if not 1 <= stride <= crop:
        raise ValueError("sliding stride must be between 1 and crop width")
    positions = list(range(0, size - crop + 1, stride))
    final = size - crop
    if positions[-1] != final:
        positions.append(final)
    return positions


def sliding_offsets(size: int, crop: int,
                    stride: int | None = None) -> list[Offset]:
    positions = sliding_positions(size, crop, stride)
    return [(row, col) for row in positions for col in positions]


def coverage_grid_offsets(size: int, crop: int, grid_size: int) -> list[Offset]:
    """Evenly spaced, edge-aligned offsets for label-independent coverage."""
    if grid_size < 1:
        raise ValueError("grid_size must be positive")
    if not 1 <= crop <= size:
        raise ValueError(f"crop must be in [1, {size}], got {crop}")
    if grid_size == 1:
        positions = [(size - crop) // 2]
    else:
        extent = size - crop
        positions = [
            round(index * extent / (grid_size - 1))
            for index in range(grid_size)
        ]
    return [(row, col) for row in positions for col in positions]


def deterministic_grid_offset(
    key: str,
    *,
    size: int,
    crop: int,
    grid_size: int,
    seed: int = 0,
) -> Offset:
    """Assign a record stably to one label-independent coverage-grid cell."""
    offsets = coverage_grid_offsets(size, crop, grid_size)
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return offsets[int.from_bytes(digest[:8], "big") % len(offsets)]


def crop_batch(tensor: torch.Tensor, offsets: Sequence[Offset],
               crop: int) -> torch.Tensor:
    """Crop each batch item at its own offset, preserving other dimensions.

    Offsets come from :func:`select_training_offsets` or
    :func:`sliding_offsets`, both of which produce in-bounds values, so this
    runs on the training hot path without re-checking each one.
    """
    if len(offsets) != tensor.shape[0]:
        raise ValueError(f"got {len(offsets)} offsets for batch {tensor.shape[0]}")
    if all(offset == offsets[0] for offset in offsets):
        row, col = offsets[0]
        return tensor[..., row:row + crop, col:col + crop]
    return torch.stack([
        tensor[index, ..., row:row + crop, col:col + crop]
        for index, (row, col) in enumerate(offsets)
    ])


def _uniform_offset(size: int, crop: int, rng: random.Random) -> Offset:
    return rng.randint(0, size - crop), rng.randint(0, size - crop)


def _offset_near(row: int, col: int, size: int, crop: int,
                 rng: random.Random) -> Offset:
    """Put a selected pixel near the crop centre with modest random jitter."""
    jitter = max(crop // 4, 1)
    top = row - crop // 2 + rng.randint(-jitter, jitter)
    left = col - crop // 2 + rng.randint(-jitter, jitter)
    return (min(max(top, 0), size - crop),
            min(max(left, 0), size - crop))


def max_presence_offsets(labels: torch.Tensor, crop: int) -> list[Offset]:
    """Return the deterministic crop containing the most fractional presence.

    This is intentionally label-aware and is only appropriate for explicit
    memorization/capacity diagnostics.  An integral image makes the exhaustive
    stride-one search inexpensive and deterministic. Empty labels use the
    centre crop instead of arbitrarily choosing the top-left corner.
    """
    size = labels.shape[-1]
    if labels.shape[-2] != size:
        raise ValueError("labels must be square")
    if not 1 <= crop <= size:
        raise ValueError(f"crop must be in [1, {size}], got {crop}")
    presence = labels[:, 0].float()
    integral = F.pad(
        presence.cumsum(dim=-2).cumsum(dim=-1), (1, 0, 1, 0))
    window_sum = (
        integral[:, crop:, crop:]
        - integral[:, :-crop, crop:]
        - integral[:, crop:, :-crop]
        + integral[:, :-crop, :-crop]
    )
    width = window_sum.shape[-1]
    flat = window_sum.reshape(window_sum.shape[0], -1)
    indices = flat.argmax(dim=1)
    centre = (size - crop) // 2
    offsets = []
    for batch_index, index in enumerate(indices.tolist()):
        if float(flat[batch_index, index]) <= 0:
            offsets.append((centre, centre))
        else:
            offsets.append((index // width, index % width))
    return offsets


def select_training_offsets(
    labels: torch.Tensor,
    crop: int,
    *,
    policy: str,
    positive_probability: float,
    edge_probability: float,
    presence_threshold: float,
    rng: random.Random | None = None,
) -> list[Offset]:
    """Choose one crop per item, with optional positive/edge oversampling.

    ``positive_probability`` and ``edge_probability`` are unconditional
    portions of the crop mixture. The remainder is uniformly random. Empty
    labels always fall back to uniform sampling, retaining genuine negatives.

    The probabilities and the policy name are validated once per run by
    ``loop.validate_run_settings``; ``labels`` is a square (B, C, H, W) tile
    straight from the DataLoader.
    """
    size = labels.shape[-1]
    if not 1 <= crop <= size:
        raise ValueError(f"crop must be in [1, {size}], got {crop}")
    rng = rng or random
    if policy == "fixed-max-presence":
        return max_presence_offsets(labels, crop)
    if policy == "uniform":
        return [_uniform_offset(size, crop, rng) for _ in range(labels.shape[0])]

    positive = labels[:, 0:1].float() > presence_threshold
    # A narrow morphological boundary works for both isolated centroids and
    # larger building-presence regions. It is computed once for the batch.
    dilated = F.max_pool2d(positive.float(), 3, stride=1, padding=1) > 0
    eroded = -F.max_pool2d(-positive.float(), 3, stride=1, padding=1) > 0
    edges = dilated != eroded
    offsets: list[Offset] = []
    for index in range(labels.shape[0]):
        draw = rng.random()
        candidates = None
        if draw < edge_probability:
            candidates = edges[index, 0].nonzero(as_tuple=False)
        elif draw < edge_probability + positive_probability:
            candidates = positive[index, 0].nonzero(as_tuple=False)
        if candidates is None or len(candidates) == 0:
            offsets.append(_uniform_offset(size, crop, rng))
            continue
        selected = candidates[rng.randrange(len(candidates))]
        offsets.append(_offset_near(int(selected[0]), int(selected[1]),
                                    size, crop, rng))
    return offsets


def select_paired_training_offsets(
    labels: torch.Tensor,
    crop: int,
    *,
    policy: str,
    positive_probability: float,
    edge_probability: float,
    presence_threshold: float,
    rng: random.Random | None = None,
) -> list[Offset]:
    """Select one label-aware offset per adjacent pair and duplicate it.

    The positive/edge candidates come from the union of the early and late
    presence rasters. Input order must be ``early, late, early, late, ...``.
    """
    if labels.shape[0] % 2:
        raise ValueError("paired crop selection requires an even batch")
    pair_labels = labels[0::2].clone()
    pair_labels[:, 0] = torch.maximum(labels[0::2, 0], labels[1::2, 0])
    selected = select_training_offsets(
        pair_labels,
        crop,
        policy=policy,
        positive_probability=positive_probability,
        edge_probability=edge_probability,
        presence_threshold=presence_threshold,
        rng=rng,
    )
    return [offset for offset in selected for _ in range(2)]
