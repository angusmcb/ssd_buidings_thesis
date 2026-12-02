"""Thresholded Open Buildings presence aggregates for the public viewer.

The viewer pilot deliberately measures *built-pixel coverage*, rather than an
estimated number of buildings.  Each Open Buildings ``building_presence``
image is first mean-pooled to the 4 m label grid, thresholded, and then
averaged over frozen 1200 m patches.  The resulting integer fields are parts
per ten thousand (``p2016`` etc.); a difference is consequently percentage
points of built coverage, not a building-count difference.

Earth Engine does the expensive reductions server-side.  This module retrieves
only one small feature table per chunk, which makes it suitable for a GCE CPU
VM and avoids making an archive of raw labels solely for the viewer.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable

import ee
import numpy as np
import pyproj
from PIL import Image

from .. import ee_setup, eeutils
from ..config import LABEL_SCALE, PATCH_M, X0, Y0, zone_crs

YEI_BBOX = (30.66, 4.05, 30.70, 4.11)
"""A roughly 4.5 x 6.5 km first-pass rectangle centred on Yei, in lon/lat."""

PRESENCE_THRESHOLD = 0.30
CHANGE_THRESHOLD = 0.30
SPATIAL_TOLERANCE_PIXELS = 1
PRESENCE_SCALE = 10_000
PERCENT_SCALE = 100
CHANGE_OFFSET = 100
PATCH_PIXELS = PATCH_M // LABEL_SCALE
PATCH_CELL_COUNT = PATCH_PIXELS * PATCH_PIXELS
DEFAULT_YEARS = (2016, 2018, 2019, 2023)
WEB_MERCATOR_HALF_WORLD_M = 20037508.342789244
WEB_TILE_PIXELS = 256

#: Largest value the annual count product can store. 65535 is about 239
#: buildings inside one 9.55 m cell at the default scale — far beyond physical.
COUNT_UINT16_MAX = 65535


@dataclass(frozen=True)
class Patch:
    """One frozen 1200 m patch, represented in its native UTM zone."""

    zone: int
    minx: int
    miny: int

    @property
    def name(self) -> str:
        return f"{self.zone}N_{self.minx}_{self.miny}_{PATCH_M}"


def patches_for_bbox(
    bbox: tuple[float, float, float, float], zone: int,
) -> list[Patch]:
    """Return every frozen patch whose centre is inside a lon/lat rectangle."""
    west, south, east, north = bbox
    if not (west < east and south < north):
        raise ValueError("bbox must be (west, south, east, north)")
    to_utm = pyproj.Transformer.from_crs(4326, 32600 + zone, always_xy=True)
    to_lonlat = pyproj.Transformer.from_crs(32600 + zone, 4326, always_xy=True)
    xs, ys = zip(*(to_utm.transform(lon, lat) for lon in (west, east)
                   for lat in (south, north)))
    first_x = X0 + math.floor((min(xs) - X0) / PATCH_M) * PATCH_M
    last_x = X0 + math.floor((max(xs) - X0) / PATCH_M) * PATCH_M
    first_y = Y0 - math.ceil((Y0 - min(ys)) / PATCH_M) * PATCH_M
    last_y = Y0 - math.ceil((Y0 - max(ys)) / PATCH_M) * PATCH_M

    patches = []
    for minx in range(first_x, last_x + PATCH_M, PATCH_M):
        for miny in range(first_y, last_y + PATCH_M, PATCH_M):
            longitude, latitude = to_lonlat.transform(minx + PATCH_M / 2, miny + PATCH_M / 2)
            if west <= longitude <= east and south <= latitude <= north:
                patches.append(Patch(zone, minx, miny))
    return sorted(patches, key=lambda patch: (patch.miny, patch.minx))


def pooled_presence(year: int, zone: int) -> ee.Image:
    """Open Buildings presence mean-pooled onto the frozen 4 m grid."""
    image = ee.Image(eeutils.open_buildings(zone, year).first())
    return (image.select("building_presence")
            .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=64)
            .reproject(crs=zone_crs(zone), scale=LABEL_SCALE))


def quantized_presence(year: int, zone: int) -> ee.Image:
    """A 0..100 uint8 presence probability, matching inference outputs."""
    return (pooled_presence(year, zone).multiply(PERCENT_SCALE).round()
            .clamp(0, PERCENT_SCALE).rename(f"p{year}").toUint8())


def webmercator_pixel_size(zoom: int) -> float:
    """Return metres per raster pixel on an XYZ Web Mercator zoom grid."""
    if not 0 <= zoom <= 24:
        raise ValueError("zoom must be in 0..24")
    return 2 * WEB_MERCATOR_HALF_WORLD_M / (WEB_TILE_PIXELS * (1 << zoom))


def webmercator_transform(zoom: int) -> list[float]:
    """Earth Engine affine transform aligned exactly to the global XYZ grid."""
    pixel_size = webmercator_pixel_size(zoom)
    return [pixel_size, 0, -WEB_MERCATOR_HALF_WORLD_M,
            0, -pixel_size, WEB_MERCATOR_HALF_WORLD_M]


def national_quantized_presence(
    year: int, zoom: int = 14, buffer_m: float = 50_000,
) -> ee.Image:
    """A single 0..100 presence band pulled from EE's mean pyramid at XYZ scale.

    Open Buildings is a continuous-valued asset with pre-built mean pyramid
    levels. The export's z14 output grid pulls the closest suitable level, so
    neither ``reduceResolution`` nor ``reproject`` belongs in this expression:
    either would force large per-asset intermediate reprojections. Evidence
    bands and overview zooms are derived locally.
    """
    from ..eeutils import open_buildings, south_sudan_geometry

    region = south_sudan_geometry(buffer_m)
    presence = (open_buildings(year=year).filterBounds(region)
                .select("building_presence").mosaic())
    return (presence.multiply(PERCENT_SCALE).round().clamp(0, PERCENT_SCALE)
            .rename(f"p{year}").toUint8())


def national_quantized_count(
    year: int, zoom: int = 14, buffer_m: float = 50_000,
    count_scale: float = 100_000.0,
) -> ee.Image:
    """A single ``building_fractional_count`` band as scaled ``uint16``.

    The count band is what the viewer's change representation needs: a mean
    ``building_fractional_count`` times 40 000 is buildings per hectare *at any
    pyramid level*, because the level's scale cancels (see
    ``ssd_rs.viewer.density.COUNT_DENSITY_PER_HECTARE``). Presence has no such
    property, which is why it needed a threshold rescaled per output scale.

    The same rule as :func:`national_quantized_presence` applies and matters
    more here: no ``reduceResolution``, ``reproject`` or ``clip``. Open Buildings
    is continuous-valued with pre-built mean pyramid levels, and the export's
    output grid pulls the closest suitable one. Adding an explicit reducer forces
    a full-scale per-asset intermediate, which is what made an earlier national
    attempt unable to serve even a 512-pixel window.

    Args:
        year: Open Buildings Temporal epoch.
        zoom: Web Mercator zoom whose pixel grid the export is aligned to.
        buffer_m: Publication buffer around South Sudan.
        count_scale: Stored units per unit fractional count. The reciprocal is
            written as the GeoTIFF band scale by the export, so readers do not
            have to know this value.

    Returns:
        A one-band ``uint16`` image named ``c{year}``.

    Raises:
        ValueError: If ``count_scale`` is not positive.
    """
    from ..eeutils import open_buildings, south_sudan_geometry

    if count_scale <= 0:
        raise ValueError("count_scale must be positive")
    region = south_sudan_geometry(buffer_m)
    counts = (open_buildings(year=year).filterBounds(region)
              .select("building_fractional_count").mosaic())
    return (counts.multiply(count_scale).round()
            .clamp(0, COUNT_UINT16_MAX).rename(f"c{year}").toUint16())


def thresholded_presence(year: int, zone: int, threshold: float) -> ee.Image:
    """Legacy 0/1 annual mask used only by the provisional GeoJSON table.

    Raster publication uses :func:`significant_change` instead: it subtracts
    quantized probabilities first and thresholds the signed difference.
    """
    return quantized_presence(year, zone).gte(round(threshold * PERCENT_SCALE)) \
        .rename(f"p{year}").toUint8()


def significant_change(
    before_year: int, after_year: int, zone: int,
    threshold: float = CHANGE_THRESHOLD,
    tolerance_pixels: int = SPATIAL_TOLERANCE_PIXELS,
) -> ee.Image:
    """Signed significant presence change encoded as uint8 ``delta + 100``.

    Presence is quantized exactly like inference (0..100). A one-cell local
    maximum in the opposite epoch treats a footprint displaced by up to 4 m
    as the same building. Remaining gain/loss must clear the signed deadband.
    Encoded values are 0..200, with 100 meaning no significant change.
    """
    if not 0 < threshold <= 1:
        raise ValueError("change threshold must be in (0, 1]")
    if tolerance_pixels < 0:
        raise ValueError("tolerance_pixels must be non-negative")
    before = quantized_presence(before_year, zone).toInt16()
    after = quantized_presence(after_year, zone).toInt16()
    if tolerance_pixels:
        before_match = before.focalMax(
            radius=tolerance_pixels, kernelType="square", units="pixels")
        after_match = after.focalMax(
            radius=tolerance_pixels, kernelType="square", units="pixels")
    else:
        before_match, after_match = before, after
    # Only unmatched positive evidence can be a change. Without the clamp,
    # choosing between two negative residuals and then negating the loss side
    # manufactures false gain pixels as the tolerance radius grows.
    loss = before.subtract(after_match).max(0)
    gain = after.subtract(before_match).max(0)
    signed = gain.where(loss.gt(gain), loss.multiply(-1))
    deadband = round(threshold * PERCENT_SCALE)
    signed = signed.where(signed.abs().lt(deadband), 0)
    return signed.add(CHANGE_OFFSET).rename(f"d{before_year}_{after_year}").toUint8()


def period_evidence(
    before_year: int, after_year: int, zone: int,
    change_threshold: float = CHANGE_THRESHOLD,
    stable_threshold: float = PRESENCE_THRESHOLD,
    tolerance_pixels: int = SPATIAL_TOLERANCE_PIXELS,
) -> ee.Image:
    """Return binary ``loss, gain, stable`` bands for a tiled web product.

    This is the Earth Engine equivalent of
    :func:`ssd_rs.viewer.evidence.classify_presence`. Stable pixels are drawn
    at the later epoch's location and require threshold-level earlier evidence
    within the registration tolerance.
    """
    if not 0 < change_threshold <= 1 or not 0 < stable_threshold <= 1:
        raise ValueError("thresholds must be in (0, 1]")
    if tolerance_pixels < 0:
        raise ValueError("tolerance_pixels must be non-negative")
    before_source = quantized_presence(before_year, zone)
    after_source = quantized_presence(after_year, zone)
    valid = before_source.mask().And(after_source.mask())
    before = before_source.unmask(0).toInt16()
    after = after_source.unmask(0).toInt16()
    if tolerance_pixels:
        before_match = before.focalMax(
            radius=tolerance_pixels, kernelType="square", units="pixels")
        after_match = after.focalMax(
            radius=tolerance_pixels, kernelType="square", units="pixels")
    else:
        before_match, after_match = before, after
    loss_residual = before.subtract(after_match).max(0)
    gain_residual = after.subtract(before_match).max(0)
    change_cutoff = round(change_threshold * PERCENT_SCALE)
    stable_cutoff = round(stable_threshold * PERCENT_SCALE)
    loss = loss_residual.gte(change_cutoff).And(loss_residual.gt(gain_residual))
    gain = gain_residual.gte(change_cutoff).And(gain_residual.gte(loss_residual))
    stable = (after.gte(stable_cutoff).And(before_match.gte(stable_cutoff))
              .And(loss.Not()).And(gain.Not()))
    evidence = (loss.rename("loss").addBands(gain.rename("gain"))
                .addBands(stable.rename("stable")).toUint8())
    return evidence.updateMask(evidence.reduce(ee.Reducer.max()).gt(0).And(valid))


def thresholded_stack(years: Iterable[int], zone: int, threshold: float) -> ee.Image:
    """Return all requested annual threshold masks as one 4 m EE image."""
    years = tuple(years)
    if not years:
        raise ValueError("at least one year is required")
    images = [thresholded_presence(year, zone, threshold) for year in years]
    stacked = images[0]
    for image in images[1:]:
        stacked = stacked.addBands(image)
    return stacked


def _ee_features(patches: Iterable[Patch]) -> ee.FeatureCollection:
    features = []
    for patch in patches:
        geometry = ee.Geometry.Rectangle(
            [patch.minx, patch.miny, patch.minx + PATCH_M, patch.miny + PATCH_M],
            proj=zone_crs(patch.zone), geodesic=False,
        )
        features.append(ee.Feature(geometry, {
            "id": patch.name,
            "zone": patch.zone,
            "minx": patch.minx,
            "miny": patch.miny,
        }))
    return ee.FeatureCollection(features)


def _sum_property(properties: dict, band: str) -> float:
    """Read EE's reducer output across API versions without guessing zero."""
    for key in (band, f"{band}_sum", "sum"):
        value = properties.get(key)
        if value is not None:
            return float(value)
    raise KeyError(f"Earth Engine reduction did not return a sum for {band}: {properties}")


def _coverage_value(built_cells: float) -> int:
    return int(round(PRESENCE_SCALE * built_cells / PATCH_CELL_COUNT))


def _patch_geometry(patch: Patch) -> dict:
    to_lonlat = pyproj.Transformer.from_crs(32600 + patch.zone, 4326, always_xy=True)
    corners = [
        (patch.minx, patch.miny),
        (patch.minx + PATCH_M, patch.miny),
        (patch.minx + PATCH_M, patch.miny + PATCH_M),
        (patch.minx, patch.miny + PATCH_M),
        (patch.minx, patch.miny),
    ]
    return {"type": "Polygon", "coordinates": [[list(to_lonlat.transform(*corner))
                                                       for corner in corners]]}


def reduce_presence(
    patches: list[Patch], years: Iterable[int] = DEFAULT_YEARS,
    threshold: float = PRESENCE_THRESHOLD, chunk_size: int = 100,
) -> list[dict]:
    """Return web features with fixed-point annual coverage properties."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between zero and one")
    if not patches:
        return []
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    years = tuple(years)
    stacked = thresholded_stack(years, patches[0].zone, threshold)
    features_by_id = {
        patch.name: {"type": "Feature", "geometry": _patch_geometry(patch),
                     "properties": {"id": patch.name, "kind": "patch", "zone": patch.zone,
                                    "minx": patch.minx, "miny": patch.miny}}
        for patch in patches
    }
    for offset in range(0, len(patches), chunk_size):
        batch = patches[offset:offset + chunk_size]
        table = _ee_features(batch)
        reduced = stacked.reduceRegions(
            collection=table, reducer=ee.Reducer.sum(), scale=LABEL_SCALE,
            crs=zone_crs(batch[0].zone), tileScale=4,
        ).getInfo()
        for result in reduced["features"]:
            properties = result["properties"]
            for year in years:
                features_by_id[properties["id"]]["properties"][f"p{year}"] = _coverage_value(
                    _sum_property(properties, f"p{year}"))
        print(f"reduced {min(offset + chunk_size, len(patches))}/{len(patches)} patches", flush=True)
    return list(features_by_id.values())


def aggregate_blocks(features: Iterable[dict], block_patches: int = 10) -> list[dict]:
    """Aggregate patch coverage into global-grid blocks without changing units."""
    groups: dict[tuple[int, int, int], list[dict]] = defaultdict(list)
    for feature in features:
        properties = feature["properties"]
        key = (properties["zone"], properties["minx"] // (PATCH_M * block_patches),
               properties["miny"] // (PATCH_M * block_patches))
        groups[key].append(feature)
    blocks = []
    for (zone, block_x, block_y), members in sorted(groups.items()):
        values = {f"p{year}": round(sum(member["properties"][f"p{year}"] for member in members)
                                      / len(members))
                  for year in DEFAULT_YEARS}
        coordinates = [[ring] for member in members
                       for ring in member["geometry"]["coordinates"]]
        blocks.append({
            "type": "Feature",
            "geometry": {"type": "MultiPolygon", "coordinates": coordinates},
            "properties": {"id": f"{zone}N_block_{block_x}_{block_y}_{block_patches}",
                           "kind": "block", "zone": zone, "block_patches": block_patches,
                           **values},
        })
    return blocks


def feature_collection(patches: list[dict], blocks: list[dict], *, area_name: str,
                       threshold: float) -> dict:
    """Build the self-describing GeoJSON consumed by the v0 viewer."""
    return {
        "type": "FeatureCollection",
        "metadata": {
            "area": area_name,
            "measure": "thresholded_4m_building_presence_coverage",
            "presence_threshold": threshold,
            "presence_scale": PRESENCE_SCALE,
            "years": list(DEFAULT_YEARS),
            "patch_m": PATCH_M,
            "block_patches": 10,
        },
        "features": [*blocks, *patches],
    }


def write_geojson(collection: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collection, separators=(",", ":")) + "\n")


def detail_extent(patches: Iterable[Patch]) -> tuple[int, int, int, int]:
    """Return a single UTM rectangle covering complete frozen patches."""
    patches = list(patches)
    if not patches:
        raise ValueError("at least one patch is required")
    return (min(patch.minx for patch in patches), min(patch.miny for patch in patches),
            max(patch.minx for patch in patches) + PATCH_M,
            max(patch.miny for patch in patches) + PATCH_M)


def _detail_coordinates(extent: tuple[int, int, int, int], zone: int) -> list[list[float]]:
    """MapLibre image-source corners: top-left, top-right, bottom-right, bottom-left."""
    minx, miny, maxx, maxy = extent
    to_lonlat = pyproj.Transformer.from_crs(32600 + zone, 4326, always_xy=True)
    return [list(to_lonlat.transform(*corner)) for corner in (
        (minx, maxy), (maxx, maxy), (maxx, miny), (minx, miny),
    )]


def change_category(encoded: np.ndarray) -> np.ndarray:
    """Map delta+100 values to 0=none, 1=loss, 2=gain."""
    return np.where(encoded < CHANGE_OFFSET, 1,
                    np.where(encoded > CHANGE_OFFSET, 2, 0)).astype(np.uint8)


def pack_change_categories(war: np.ndarray, post: np.ndarray) -> np.ndarray:
    """Pack the two categorical periods as base-3 digits (values 0..8)."""
    if war.shape != post.shape:
        raise ValueError("period surfaces must have the same shape")
    return change_category(war) + 3 * change_category(post)


def write_change_surfaces(
    patches: list[Patch], output_dir: Path, *, years: Iterable[int] = DEFAULT_YEARS,
    threshold: float = CHANGE_THRESHOLD,
    tolerance_pixels: int = SPATIAL_TOLERANCE_PIXELS,
    file_stem: str = "yei_change",
) -> list[Path]:
    """Write two categorical changes packed into one lossless WebP.

    Earth Engine computations retain uint8 percentage precision. Publication
    needs only loss / none / gain after the deadband, so each period is one
    base-3 digit and both periods fit in values 0..8. Visual colours and zoom
    aggregation remain browser concerns.
    """
    if not patches:
        raise ValueError("at least one patch is required")
    years = tuple(years)
    if len(years) != 4:
        raise ValueError("the viewer currently expects two pairs of years")
    if len({patch.zone for patch in patches}) != 1:
        raise ValueError("a detail image cannot span UTM zones")
    extent = detail_extent(patches)
    minx, miny, maxx, maxy = extent
    width, height = (maxx - minx) // LABEL_SCALE, (maxy - miny) // LABEL_SCALE
    period_specs = {
        "war": (years[0], years[1]),
        "post": (years[2], years[3]),
    }
    changes = {
        name: np.full((height, width), CHANGE_OFFSET, dtype=np.uint8)
        for name in period_specs
    }
    images = [significant_change(before, after, patches[0].zone, threshold,
                                 tolerance_pixels)
              for before, after in period_specs.values()]
    stacked = images[0].addBands(images[1])
    band_ids = [f"d{before}_{after}" for before, after in period_specs.values()]
    def fetch(patch: Patch):
        return patch, ee_setup.compute_pixels(
            stacked, patch.zone, patch.minx, patch.miny + PATCH_M,
            PATCH_PIXELS, LABEL_SCALE, band_ids=band_ids)

    # Pixels from frozen patches never overlap.  A small pool is enough to
    # avoid a long sequential build while remaining comfortably below the EE
    # read quota shared by the rest of the project.
    with ThreadPoolExecutor(max_workers=min(8, len(patches))) as executor:
        futures = [executor.submit(fetch, patch) for patch in patches]
        for index, future in enumerate(as_completed(futures), start=1):
            patch, pixels = future.result()
            row = (maxy - (patch.miny + PATCH_M)) // LABEL_SCALE
            col = (patch.minx - minx) // LABEL_SCALE
            for name, band_id in zip(period_specs, band_ids):
                changes[name][row:row + PATCH_PIXELS, col:col + PATCH_PIXELS] = pixels[band_id]
            print(f"downloaded detail {index}/{len(patches)} patches", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    packed = pack_change_categories(changes["war"], changes["post"])
    data_path = output_dir / f"{file_stem}.webp"
    Image.fromarray(packed).save(data_path, lossless=True, quality=100, method=6)
    outputs: list[Path] = [data_path]
    periods = {
        name: {"before": before, "after": after, "base3_digit": digit}
        for digit, (name, (before, after)) in enumerate(period_specs.items())
    }
    metadata_path = output_dir / f"{file_stem}.json"
    metadata_path.write_text(json.dumps({
        "type": "significant_4m_building_presence_change",
        "change_threshold_percent": round(threshold * PERCENT_SCALE),
        "spatial_tolerance_m": tolerance_pixels * LABEL_SCALE,
        "years": list(years),
        "scale_m": LABEL_SCALE,
        "dimensions": [width, height],
        "storage": "lossless WebP; two 2-bit-equivalent categorical periods",
        "file": data_path.name,
        "encoding": {
            "value": "war_category + 3 * post_category",
            "categories": {"0": "no significant change", "1": "loss", "2": "gain"},
            "valid_range": [0, 8],
        },
        "coordinates": _detail_coordinates(extent, patches[0].zone),
        "periods": periods,
    }, separators=(",", ":")) + "\n")
    return [*outputs, metadata_path]
