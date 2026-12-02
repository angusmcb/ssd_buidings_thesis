"""Geometry diagnostics for fractional building-presence rasters.

The helpers in this module are intentionally independent of the model.  They
describe what geometry is available in a label crop and how a crop-selection
policy exposes it.  "Rectangle-like" is a raster proxy, not a claim about the
source polygon: at 10 m resolution many genuine buildings occupy only one or
two pixels and cannot carry meaningful rectilinear geometry.
"""
from __future__ import annotations

import hashlib
import random

import numpy as np
from scipy import ndimage


_FOUR_CONNECTED = ndimage.generate_binary_structure(2, 1)
_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


def stable_random(key: str, *, seed: int = 0) -> random.Random:
    """Return a reproducible RNG whose result is independent of hash seeding."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def max_presence_offset(presence: np.ndarray, crop: int) -> tuple[int, int]:
    """Find the stride-one crop with the largest fractional-presence sum."""
    height, width = presence.shape
    if height != width:
        raise ValueError("presence must be square")
    if not 1 <= crop <= height:
        raise ValueError(f"crop must be in [1, {height}], got {crop}")
    integral = np.pad(
        presence.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    sums = (
        integral[crop:, crop:]
        - integral[:-crop, crop:]
        - integral[crop:, :-crop]
        + integral[:-crop, :-crop]
    )
    if float(sums.max()) <= 0:
        centre = (height - crop) // 2
        return centre, centre
    row, col = np.unravel_index(int(sums.argmax()), sums.shape)
    return int(row), int(col)


def label_aware_offset(
    presence: np.ndarray,
    crop: int,
    *,
    rng: random.Random,
    positive_probability: float = 0.3,
    edge_probability: float = 0.2,
    presence_threshold: float = 0.05,
) -> tuple[int, int]:
    """NumPy equivalent of the training loop's label-aware crop sampler."""
    size = presence.shape[-1]
    if presence.shape[-2] != size:
        raise ValueError("presence must be square")
    if not 1 <= crop <= size:
        raise ValueError(f"crop must be in [1, {size}], got {crop}")

    def uniform() -> tuple[int, int]:
        return rng.randint(0, size - crop), rng.randint(0, size - crop)

    positive = presence > presence_threshold
    edges = (
        ndimage.binary_dilation(positive, structure=_EIGHT_CONNECTED)
        != ndimage.binary_erosion(
            positive, structure=_EIGHT_CONNECTED, border_value=0)
    )
    draw = rng.random()
    candidates = None
    if draw < edge_probability:
        candidates = np.argwhere(edges)
    elif draw < edge_probability + positive_probability:
        candidates = np.argwhere(positive)
    if candidates is None or not len(candidates):
        return uniform()

    selected = candidates[rng.randrange(len(candidates))]
    jitter = max(crop // 4, 1)
    row = int(selected[0]) - crop // 2 + rng.randint(-jitter, jitter)
    col = int(selected[1]) - crop // 2 + rng.randint(-jitter, jitter)
    return (
        min(max(row, 0), size - crop),
        min(max(col, 0), size - crop),
    )


def geometry_metrics(
    presence: np.ndarray,
    *,
    presence_threshold: float = 0.05,
    component_threshold: float = 0.30,
    confident_threshold: float = 0.80,
    minimum_component_area: int = 4,
    minimum_extent: float = 0.68,
    minimum_shape_score: float = 0.55,
) -> dict[str, float | int | bool]:
    """Measure density, fractionality and rectangle-like component geometry.

    ``shape_score`` combines component bounding-box fill (extent) with a
    boundary-efficiency term.  A filled rectangle scores one; indented,
    branched or fragmented objects score lower.  Components smaller than four
    pixels are retained in the general counts but cannot be called
    rectangle-like because 10 m pixels do not resolve their shape.
    """
    values = np.asarray(presence, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("presence must be a 2D array")
    values = np.clip(values, 0.0, 1.0)
    support = values > presence_threshold
    hard = values >= component_threshold
    support_pixels = int(support.sum())
    hard_pixels = int(hard.sum())
    total_pixels = int(values.size)

    labels, component_count = ndimage.label(hard, structure=_FOUR_CONNECTED)
    objects = ndimage.find_objects(labels)
    component_areas: list[int] = []
    component_extents: list[float] = []
    component_shape_scores: list[float] = []
    rectangular_pixels = 0
    rectangular_components = 0
    resolvable_pixels = 0
    resolvable_components = 0

    for component_id, slices in enumerate(objects, 1):
        if slices is None:
            continue
        component = labels[slices] == component_id
        area = int(component.sum())
        height, width = component.shape
        extent = area / float(height * width)
        boundary = component & ~ndimage.binary_erosion(
            component, structure=_FOUR_CONNECTED, border_value=0)
        raster_perimeter = max(int(boundary.sum()), 1)
        box_perimeter = (
            area if min(height, width) == 1 else 2 * height + 2 * width - 4)
        boundary_efficiency = min(1.0, box_perimeter / raster_perimeter)
        shape_score = extent * boundary_efficiency
        mean_confidence = float(values[slices][component].mean())

        component_areas.append(area)
        component_extents.append(extent)
        component_shape_scores.append(shape_score)
        if area >= minimum_component_area and min(height, width) >= 2:
            resolvable_components += 1
            resolvable_pixels += area
            if (
                extent >= minimum_extent
                and shape_score >= minimum_shape_score
                and mean_confidence >= component_threshold
            ):
                rectangular_components += 1
                rectangular_pixels += area

    if hard_pixels:
        dilated = ndimage.binary_dilation(hard, structure=_EIGHT_CONNECTED)
        eroded = ndimage.binary_erosion(
            hard, structure=_EIGHT_CONNECTED, border_value=0)
        boundary_band = dilated != eroded
        local_contrast = (
            ndimage.maximum_filter(values, size=3)
            - ndimage.minimum_filter(values, size=3)
        )
        boundary_crispness = float(local_contrast[boundary_band].mean())
    else:
        boundary_crispness = 0.0

    fractional = support & (values < confident_threshold)
    return {
        "soft_mean": float(values.mean()),
        "soft_sum": float(values.sum()),
        "support_fraction": support_pixels / total_pixels,
        "hard_fraction": hard_pixels / total_pixels,
        "confident_fraction": float((values >= confident_threshold).sum())
        / total_pixels,
        "fractional_support_fraction": (
            float(fractional.sum()) / support_pixels if support_pixels else 0.0
        ),
        "component_count": int(component_count),
        "resolvable_component_count": resolvable_components,
        "rectangular_component_count": rectangular_components,
        "largest_component_area": max(component_areas, default=0),
        "mean_component_extent": (
            float(np.mean(component_extents)) if component_extents else 0.0),
        "mean_component_shape_score": (
            float(np.mean(component_shape_scores))
            if component_shape_scores else 0.0),
        "rectangular_pixel_fraction": (
            rectangular_pixels / hard_pixels if hard_pixels else 0.0),
        "resolvable_rectangular_pixel_fraction": (
            rectangular_pixels / resolvable_pixels
            if resolvable_pixels else 0.0),
        "boundary_crispness": boundary_crispness,
        "nonempty": bool(support_pixels),
        "rectangle_rich": bool(
            rectangular_components >= 1
            and rectangular_pixels / max(hard_pixels, 1) >= 0.25),
    }


def orthogonal_edge_coherence(
    presence: np.ndarray,
    *,
    minimum_gradient: float = 0.05,
) -> float:
    """Return orientation coherence for two perpendicular edge families.

    Gradient directions are periodic over 180 degrees. Raising their complex
    representation to the fourth harmonic additionally makes perpendicular
    directions equivalent: axis-aligned rectangles at any rotation approach
    one, while circular or randomly oriented boundaries approach zero.
    Gradient magnitude provides the weight, and low-contrast pixels are
    ignored so empty/background texture cannot manufacture a direction.
    """
    values = np.asarray(presence, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("presence must be a 2D array")
    gx = ndimage.sobel(values, axis=1, mode="nearest") / 8.0
    gy = ndimage.sobel(values, axis=0, mode="nearest") / 8.0
    magnitude = np.hypot(gx, gy)
    selected = magnitude >= minimum_gradient
    if int(selected.sum()) < 8:
        return 0.0
    angles = np.arctan2(gy[selected], gx[selected])
    weights = magnitude[selected].astype(np.float64)
    harmonic = np.exp(4j * angles.astype(np.float64))
    return float(abs(np.sum(weights * harmonic) / weights.sum()))
