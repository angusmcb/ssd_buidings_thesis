"""Building-change evidence shared by model COGs and web tile builds.

The durable analytic contract is an annual, single-band ``uint8`` presence
COG with values 0..100 and nodata 255.  Open Buildings is quantised to the
same contract before classification.  A period evidence COG has three binary
``uint8`` bands, in this order: loss, gain, stable.  Keeping those bands
separate prevents sparse changes being averaged into empty land at low zoom.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

EVIDENCE_BANDS = ("loss", "gain", "stable")
PRESENCE_NODATA = 255


def area_rescaled_threshold(
    threshold: float,
    source_pixel_scale: float,
    target_pixel_scale: float,
) -> int:
    """Scale a presence threshold after mean aggregation onto a coarser grid.

    Presence is an area fraction.  For compact evidence smaller than the
    target cell, mean aggregation reduces its value in proportion to pixel
    area, so classification thresholds must use the same factor.
    """
    if not 0 < threshold <= 100:
        raise ValueError("threshold must be in (0, 100]")
    if source_pixel_scale <= 0 or target_pixel_scale <= 0:
        raise ValueError("pixel scales must be positive")
    scaled = threshold * (source_pixel_scale / target_pixel_scale) ** 2
    return min(100, max(1, round(scaled)))


def local_maximum(values: np.ndarray, radius: int) -> np.ndarray:
    """Square moving maximum without a scipy dependency."""
    if radius < 0:
        raise ValueError("radius must be non-negative")
    if radius == 0:
        return values.copy()
    padded = np.pad(values, radius, mode="constant", constant_values=0)
    height, width = values.shape
    candidates = (
        padded[dy:dy + height, dx:dx + width]
        for dy in range(2 * radius + 1)
        for dx in range(2 * radius + 1)
    )
    return np.maximum.reduce(tuple(candidates))


def classify_presence(
    before: np.ndarray,
    after: np.ndarray,
    *,
    change_threshold: int = 30,
    stable_threshold: int = 30,
    tolerance_pixels: int = 1,
    nodata: int = PRESENCE_NODATA,
) -> np.ndarray:
    """Return binary ``loss, gain, stable`` bands for one period.

    Change is thresholded *after* subtracting tolerance-matched probabilities.
    Stable buildings use the later footprint, provided the earlier epoch has
    threshold-level evidence within the tolerance radius.  Thus a small epoch
    registration shift creates one stable footprint rather than a false
    loss/gain pair or two grey outlines.
    """
    if before.shape != after.shape or before.ndim != 2:
        raise ValueError("before and after must be equally shaped 2-D arrays")
    if not 1 <= change_threshold <= 100:
        raise ValueError("change_threshold must be in 1..100")
    if not 1 <= stable_threshold <= 100:
        raise ValueError("stable_threshold must be in 1..100")

    valid = (before != nodata) & (after != nodata)
    before_values = np.where(valid, before, 0).astype(np.int16)
    after_values = np.where(valid, after, 0).astype(np.int16)
    before_match = local_maximum(before_values, tolerance_pixels)
    after_match = local_maximum(after_values, tolerance_pixels)

    loss_residual = np.maximum(before_values - after_match, 0)
    gain_residual = np.maximum(after_values - before_match, 0)
    loss = valid & (loss_residual >= change_threshold) & (loss_residual > gain_residual)
    gain = valid & (gain_residual >= change_threshold) & (gain_residual >= loss_residual)
    stable = (valid & (after_values >= stable_threshold)
              & (before_match >= stable_threshold) & ~loss & ~gain)
    return np.stack((loss, gain, stable)).astype(np.uint8)


def write_period_evidence_cog(
    before_path: str | Path,
    after_path: str | Path,
    output_path: str | Path,
    *,
    change_threshold: int = 30,
    stable_threshold: int = 30,
    tolerance_pixels: int = 1,
    block_size: int = 1024,
) -> Path:
    """Classify aligned annual presence COGs into a three-band evidence COG.

    Processing is windowed with a tolerance halo, so this also works for the
    consolidated national inference products without loading a zone into RAM.
    """
    import rasterio
    from rasterio.shutil import copy as raster_copy
    from rasterio.windows import Window

    before_path, after_path, output_path = map(Path, (before_path, after_path, output_path))
    temporary = output_path.with_name(output_path.name + ".working.tif")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(before_path) as before, rasterio.open(after_path) as after:
        if (before.width, before.height, before.crs, before.transform) != (
                after.width, after.height, after.crs, after.transform):
            raise ValueError("annual presence COGs must have identical grid, CRS and extent")
        if before.count != 1 or after.count != 1:
            raise ValueError("annual presence products must be single-band COGs")
        profile = before.profile.copy()
        profile.update(driver="GTiff", count=3, dtype="uint8", nodata=0,
                       tiled=True, blockxsize=512, blockysize=512,
                       compress="ZSTD", predictor=2, BIGTIFF="IF_SAFER")
        with rasterio.open(temporary, "w", **profile) as output:
            for band, name in enumerate(EVIDENCE_BANDS, 1):
                output.set_band_description(band, name)
            for top in range(0, before.height, block_size):
                for left in range(0, before.width, block_size):
                    width = min(block_size, before.width - left)
                    height = min(block_size, before.height - top)
                    halo = tolerance_pixels
                    expanded = Window(left - halo, top - halo,
                                      width + 2 * halo, height + 2 * halo)
                    before_data = before.read(1, window=expanded, boundless=True,
                                              fill_value=PRESENCE_NODATA)
                    after_data = after.read(1, window=expanded, boundless=True,
                                            fill_value=PRESENCE_NODATA)
                    classified = classify_presence(
                        before_data, after_data,
                        change_threshold=change_threshold,
                        stable_threshold=stable_threshold,
                        tolerance_pixels=tolerance_pixels,
                    )[:, halo:halo + height, halo:halo + width]
                    output.write(classified, window=Window(left, top, width, height))
            output.update_tags(
                PRODUCT="building_change_evidence",
                CHANGE_THRESHOLD_PERCENT=str(change_threshold),
                STABLE_THRESHOLD_PERCENT=str(stable_threshold),
                SPATIAL_TOLERANCE_PIXELS=str(tolerance_pixels),
                SOURCE_BEFORE=str(before_path), SOURCE_AFTER=str(after_path),
            )
    raster_copy(temporary, output_path, driver="COG", compress="ZSTD", level=19,
                predictor=2, overview_resampling="nearest", BIGTIFF="IF_SAFER")
    temporary.unlink()
    return output_path
