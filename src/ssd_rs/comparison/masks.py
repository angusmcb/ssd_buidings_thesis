"""Create comparable raster targets from independent source manifests."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from shapely import make_valid
from shapely.geometry import box

from ssd_rs.assets import asset_frame, output_path, safe_id

from .grids import GridSpec


def _read_vectors(path: str | Path) -> gpd.GeoDataFrame:
    file_path = Path(path)
    return (
        gpd.read_parquet(file_path)
        if file_path.suffix.lower() == ".parquet"
        else gpd.read_file(file_path)
    )


def _presence_band(
    source: rasterio.io.DatasetReader,
    source_path: Path,
) -> int:
    descriptions = [
        (description or "").lower()
        for description in source.descriptions
    ]
    if "building_presence" in descriptions:
        return descriptions.index("building_presence") + 1
    if source.count == 1 and "presence" in source_path.name.lower():
        return 1
    raise ValueError(
        f"cannot identify building_presence in {source_path}; "
        f"band descriptions are {source.descriptions}"
    )


def _fractional_building_targets(
    features: gpd.GeoDataFrame,
    *,
    grid: GridSpec,
) -> tuple[np.ndarray, np.ndarray]:
    presence = np.zeros((grid.height, grid.width), dtype=np.float32)
    fractional_count = np.zeros_like(presence)
    features = features.to_crs(grid.crs)
    resolution = grid.resolution_m
    for original in features.geometry:
        if original is None or original.is_empty:
            continue
        geometry = make_valid(original) if not original.is_valid else original
        building_area = float(geometry.area)
        if geometry.is_empty or building_area <= 0:
            continue
        minx, miny, maxx, maxy = geometry.bounds
        first_column = max(0, math.floor((minx - grid.left) / resolution))
        final_column = min(
            grid.width - 1,
            math.ceil((maxx - grid.left) / resolution) - 1,
        )
        first_row = max(0, math.floor((grid.top - maxy) / resolution))
        final_row = min(
            grid.height - 1,
            math.ceil((grid.top - miny) / resolution) - 1,
        )
        if final_column < first_column or final_row < first_row:
            continue
        for row in range(first_row, final_row + 1):
            pixel_top = grid.top - row * resolution
            pixel_bottom = pixel_top - resolution
            for column in range(first_column, final_column + 1):
                pixel_left = grid.left + column * resolution
                pixel = box(
                    pixel_left,
                    pixel_bottom,
                    pixel_left + resolution,
                    pixel_top,
                )
                intersection_area = float(geometry.intersection(pixel).area)
                if intersection_area <= 0:
                    continue
                presence[row, column] = 1
                fractional_count[row, column] += intersection_area / building_area
    return presence, fractional_count


def create_building_targets(
    polygon_assets: gpd.GeoDataFrame,
    grids: Mapping[str, GridSpec],
    output_dir: str | Path,
    *,
    sources: Iterable[str] | None = None,
    time_labels: Iterable[str] | None = None,
) -> gpd.GeoDataFrame:
    """Create exact two-band targets from polygon asset manifests.

    Band 1 is binary footprint presence.  Band 2 is a mass-conserving
    fractional building count: each building contributes
    ``area(building ∩ pixel) / area(building)`` to each intersected pixel.
    Separate source dates remain separate manifest rows and files.

    Args:
        polygon_assets: Asset GeoDataFrame returned by polygon downloaders or
            :func:`ssd_rs.comparison.register_vectors`.
        grids: Mapping from ``area_id`` to the exact target grid for this run.
        output_dir: Caller-owned directory for derived targets.
        sources: Optional source identifiers to include.
        time_labels: Optional temporal labels to include.

    Returns:
        Asset GeoDataFrame with one two-band target per area/source/product/date.

    Raises:
        KeyError: If a selected area has no supplied grid.
        ValueError: If required manifest fields or vector CRSs are missing.
    """
    required = {
        "area_id",
        "source",
        "product",
        "data_kind",
        "time_label",
        "path",
        "geometry",
    }
    missing = sorted(required.difference(polygon_assets.columns))
    if missing:
        raise ValueError(f"polygon asset manifest lacks columns: {missing}")
    vectors = polygon_assets[
        polygon_assets.data_kind == "building-polygons"
    ].copy()
    if sources is not None:
        vectors = vectors[vectors.source.isin(set(sources))]
    if time_labels is not None:
        vectors = vectors[vectors.time_label.isin(set(time_labels))]
    group_columns = ["area_id", "source", "product", "time_label"]
    records = []
    for keys, group in vectors.groupby(group_columns, dropna=False):
        area_id, source, product, time_label = keys
        if area_id not in grids:
            raise KeyError(f"no grid supplied for area {area_id!r}")
        grid = grids[str(area_id)]
        frames = []
        for path in group.path:
            frame = _read_vectors(path)
            if frame.crs is None:
                raise ValueError(f"building vectors have no CRS: {path}")
            frames.append(frame.to_crs(grid.crs))
        if not frames:
            continue
        features = gpd.GeoDataFrame(
            geometry=gpd.GeoSeries(
                [
                    geometry
                    for frame in frames
                    for geometry in frame.geometry
                ],
                crs=grid.crs,
            ),
            crs=grid.crs,
        )
        presence, fractional_count = _fractional_building_targets(
            features,
            grid=grid,
        )
        area_geometry = group.geometry.iloc[0]
        area_in_grid = gpd.GeoSeries([area_geometry], crs=4326).to_crs(grid.crs).iloc[0]
        valid = rasterize(
            [(area_in_grid, 255)],
            out_shape=(grid.height, grid.width),
            transform=grid.transform,
            fill=0,
            dtype="uint8",
            all_touched=True,
        )
        label_token = safe_id("undated" if time_label is None else time_label)
        destination = output_path(
            output_dir,
            "building-targets",
            str(area_id),
            safe_id(str(source)),
            f"{safe_id(str(product))}--{label_token}.tif",
        )
        with rasterio.open(
            destination,
            "w",
            driver="GTiff",
            width=grid.width,
            height=grid.height,
            count=2,
            dtype="float32",
            crs=grid.crs,
            transform=grid.transform,
            compress="ZSTD",
            tiled=True,
            BIGTIFF="IF_SAFER",
        ) as output:
            output.write(presence, 1)
            output.write(fractional_count, 2)
            output.set_band_description(1, "building_presence")
            output.set_band_description(2, "building_fractional_count")
            output.write_mask(valid)
            output.update_tags(
                SOURCE=str(source),
                PRODUCT=str(product),
                TIME_LABEL=str(time_label),
                GRID_FINGERPRINT=grid.fingerprint,
                PRESENCE_SEMANTICS="binary-positive-area-intersection",
                COUNT_SEMANTICS=(
                    "sum(area(building_intersection_pixel)/area(building))"
                ),
            )
        first = group.iloc[0]
        records.append({
            "area_id": area_id,
            "source": source,
            "product": "building-targets",
            "data_kind": "building-target-raster",
            "time_label": time_label,
            "time_start": first.get("time_start"),
            "time_end": first.get("time_end"),
            "time_semantics": first.get("time_semantics"),
            "publication_date": first.get("publication_date"),
            "native": False,
            "path": destination,
            "source_uri": ";".join(group.path.astype(str)),
            "license": first.get("license"),
            "feature_count": len(features),
            "size_bytes": destination.stat().st_size,
            "notes": (
                "Exact metric-CRS polygon/pixel intersections; buildings wholly "
                "inside the grid sum to one in band 2."
            ),
            "geometry": area_geometry,
            "grid_fingerprint": grid.fingerprint,
            "grid_crs": grid.crs,
            "resolution_m": grid.resolution_m,
            "derived_from": ";".join(group.path.astype(str)),
            "parameters": json.dumps({
                "presence": "positive-area intersection",
                "fractional_count": (
                    "area(building intersection pixel) / area(building)"
                ),
            }, sort_keys=True),
        })
    return asset_frame(records)


def threshold_temporal_presence(
    temporal_assets: gpd.GeoDataFrame,
    grids: Mapping[str, GridSpec],
    output_dir: str | Path,
    *,
    threshold: float = 0.3,
) -> gpd.GeoDataFrame:
    """Align and threshold temporal building-presence rasters.

    Native source rasters remain untouched.  Fragments sharing an area, source,
    product, and date are nearest-neighbour aligned to the supplied grid before
    applying the threshold.

    Args:
        temporal_assets: Probability-raster asset manifest.
        grids: Mapping from ``area_id`` to exact target grid.
        output_dir: Caller-owned directory for derived masks.
        threshold: Inclusive building-presence probability cutoff in ``[0, 1]``.

    Returns:
        Asset GeoDataFrame containing one binary mask per area/source/date.

    Raises:
        KeyError: If an area has no supplied grid.
        ValueError: If threshold or source band metadata is invalid.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")
    required = {"area_id", "source", "product", "time_label", "data_kind", "path"}
    missing = sorted(required.difference(temporal_assets.columns))
    if missing:
        raise ValueError(f"temporal asset manifest lacks columns: {missing}")
    temporal = temporal_assets[
        temporal_assets.data_kind == "probability-raster"
    ].copy()
    records = []
    group_columns = ["area_id", "source", "product", "time_label"]
    for keys, group in temporal.groupby(group_columns, dropna=False):
        area_id, source_name, product, time_label = keys
        if area_id not in grids:
            raise KeyError(f"no grid supplied for area {area_id!r}")
        grid = grids[str(area_id)]
        probability = np.zeros((grid.height, grid.width), dtype=np.float32)
        covered = np.zeros((grid.height, grid.width), dtype=np.uint8)
        for path_text in group.path:
            source_path = Path(path_text)
            with rasterio.open(source_path) as source:
                band = _presence_band(source, source_path)
                fragment = np.zeros_like(probability)
                valid = np.zeros_like(covered)
                reproject(
                    rasterio.band(source, band),
                    fragment,
                    src_transform=source.transform,
                    src_crs=source.crs,
                    dst_transform=grid.transform,
                    dst_crs=grid.crs,
                    src_nodata=source.nodata,
                    dst_nodata=0,
                    resampling=Resampling.nearest,
                )
                reproject(
                    source.read_masks(band),
                    valid,
                    src_transform=source.transform,
                    src_crs=source.crs,
                    dst_transform=grid.transform,
                    dst_crs=grid.crs,
                    src_nodata=0,
                    dst_nodata=0,
                    resampling=Resampling.nearest,
                )
                probability = np.maximum(probability, fragment)
                covered = np.maximum(covered, valid)
        binary = np.where(
            covered > 0,
            probability >= threshold,
            0,
        ).astype(np.uint8)
        threshold_token = str(threshold).replace(".", "p")
        destination = output_path(
            output_dir,
            "building-masks",
            str(area_id),
            safe_id(str(source_name)),
            f"{safe_id(str(time_label))}--t{threshold_token}.tif",
        )
        with rasterio.open(
            destination,
            "w",
            driver="GTiff",
            width=grid.width,
            height=grid.height,
            count=1,
            dtype="uint8",
            crs=grid.crs,
            transform=grid.transform,
            nodata=0,
            compress="ZSTD",
            tiled=True,
        ) as output:
            output.write(binary, 1)
            output.set_band_description(1, "building_presence")
            output.update_tags(
                SOURCE=str(source_name),
                TIME_LABEL=str(time_label),
                PRESENCE_THRESHOLD=str(threshold),
                ALIGNMENT="nearest",
                GRID_FINGERPRINT=grid.fingerprint,
            )
        first = group.iloc[0]
        records.append({
            "area_id": area_id,
            "source": f"{source_name}-threshold-{threshold_token}",
            "product": "building-presence-mask",
            "data_kind": "binary-mask",
            "time_label": time_label,
            "time_start": first.get("time_start"),
            "time_end": first.get("time_end"),
            "time_semantics": first.get("time_semantics"),
            "publication_date": first.get("publication_date"),
            "native": False,
            "path": destination,
            "source_uri": ";".join(group.path.astype(str)),
            "license": first.get("license"),
            "size_bytes": destination.stat().st_size,
            "notes": (
                f"Presence >= {threshold}; source fragments aligned with nearest "
                "neighbour resampling."
            ),
            "geometry": first.geometry,
            "grid_fingerprint": grid.fingerprint,
            "grid_crs": grid.crs,
            "resolution_m": grid.resolution_m,
            "derived_from": ";".join(group.path.astype(str)),
            "parameters": json.dumps({
                "threshold": threshold,
                "resampling": "nearest",
            }, sort_keys=True),
        })
    return asset_frame(records)


__all__ = ["create_building_targets", "threshold_temporal_presence"]
