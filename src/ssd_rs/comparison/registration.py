"""Register already available files as ordinary asset GeoDataFrames."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import geopandas as gpd
import rasterio

from ssd_rs.assets import asset_frame, file_metadata, prepare_areas


def _paths_by_area(
    areas: gpd.GeoDataFrame,
    paths: str | Path | Mapping[str, str | Path],
) -> dict[str, Path]:
    if isinstance(paths, (str, Path)):
        if len(areas) != 1:
            raise ValueError("a scalar path requires exactly one selected area")
        return {str(areas.iloc[0].area_id): Path(paths).expanduser().resolve()}
    result = {
        str(area_id): Path(path).expanduser().resolve()
        for area_id, path in paths.items()
    }
    missing = sorted(set(areas.area_id).difference(result))
    if missing:
        raise ValueError(f"paths are missing selected areas: {missing}")
    return result


def register_rasters(
    areas: gpd.GeoDataFrame,
    paths: str | Path | Mapping[str, str | Path],
    *,
    source: str,
    product: str = "optical-imagery",
    data_kind: str = "optical-imagery",
    time_label: str | None = None,
    time_start: str | None = None,
    time_end: str | None = None,
    time_semantics: str | None = None,
    publication_date: str | None = None,
    source_uri: str | None = None,
    license_name: str | None = None,
    notes: str | None = None,
    area_id_column: str = "area_id",
    checksum: bool = False,
) -> gpd.GeoDataFrame:
    """Describe existing georeferenced rasters with the common asset schema.

    This is useful for Sentinel-2/OBT patches or legitimately acquired imagery
    that should participate in comparisons without being copied into a
    managed workspace.

    Args:
        areas: Selected polygon areas corresponding to the rasters.
        paths: One path for a one-row area frame, or a mapping from area ID to
            raster path.
        source: Stable source identifier.
        product: Source product identifier.
        data_kind: Manifest kind, normally ``"optical-imagery"`` or
            ``"probability-raster"``.
        time_label: Human-readable observation label.
        time_start: Inclusive observation start date/time.
        time_end: Inclusive observation end date/time.
        time_semantics: Meaning of the temporal fields.
        publication_date: Source publication or release date.
        source_uri: Upstream identifier or URL.
        license_name: Applicable licence identifier or description.
        notes: Additional provenance notes.
        area_id_column: Input column containing stable area identifiers.
        checksum: Calculate SHA-256 digests when true.  It defaults to false
            because large imagery files can make hashing expensive.

    Returns:
        Asset GeoDataFrame with raster CRS, resolution, band count, and paths.

    Raises:
        FileNotFoundError: If any raster path is missing.
        ValueError: If a raster lacks a CRS or the path mapping is incomplete.
    """
    selected_areas = prepare_areas(areas, area_id_column=area_id_column)
    area_paths = _paths_by_area(selected_areas, paths)
    records = []
    for area in selected_areas.itertuples(index=False):
        path = area_paths[area.area_id]
        if not path.is_file():
            raise FileNotFoundError(path)
        with rasterio.open(path) as dataset:
            if dataset.crs is None:
                raise ValueError(f"raster has no CRS: {path}")
            records.append({
                "area_id": area.area_id,
                "source": source,
                "product": product,
                "data_kind": data_kind,
                "time_label": time_label,
                "time_start": time_start,
                "time_end": time_end,
                "time_semantics": time_semantics,
                "publication_date": publication_date,
                "native": True,
                "path": path,
                "source_uri": source_uri,
                "license": license_name,
                "notes": notes,
                "geometry": area.geometry,
                "raster_crs": dataset.crs.to_string(),
                "resolution_x": abs(float(dataset.transform.a)),
                "resolution_y": abs(float(dataset.transform.e)),
                "band_count": dataset.count,
                "size_bytes": path.stat().st_size,
                **(file_metadata(path) if checksum else {}),
            })
    return asset_frame(records)


def register_vectors(
    areas: gpd.GeoDataFrame,
    paths: str | Path | Mapping[str, str | Path],
    *,
    source: str,
    product: str = "building-polygons",
    time_label: str | None = None,
    time_start: str | None = None,
    time_end: str | None = None,
    time_semantics: str | None = None,
    publication_date: str | None = None,
    source_uri: str | None = None,
    license_name: str | None = None,
    notes: str | None = None,
    area_id_column: str = "area_id",
    checksum: bool = False,
) -> gpd.GeoDataFrame:
    """Describe existing building-vector files with the common asset schema.

    Args:
        areas: Selected polygon areas corresponding to the vector files.
        paths: One path for a one-row area frame, or a mapping from area ID to
            vector path.
        source: Stable source identifier.
        product: Source product identifier.
        time_label: Human-readable observation label.
        time_start: Inclusive observation start date/time.
        time_end: Inclusive observation end date/time.
        time_semantics: Meaning of the temporal fields.
        publication_date: Source publication or release date.
        source_uri: Upstream identifier or URL.
        license_name: Applicable licence identifier or description.
        notes: Additional provenance notes.
        area_id_column: Input column containing stable area identifiers.
        checksum: Calculate SHA-256 digests when true.

    Returns:
        Asset GeoDataFrame with vector feature counts and paths.

    Raises:
        FileNotFoundError: If any vector path is missing.
        ValueError: If a vector file lacks a CRS or paths are incomplete.
    """
    selected_areas = prepare_areas(areas, area_id_column=area_id_column)
    area_paths = _paths_by_area(selected_areas, paths)
    records = []
    for area in selected_areas.itertuples(index=False):
        path = area_paths[area.area_id]
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = (
            gpd.read_parquet(path)
            if path.suffix.lower() == ".parquet"
            else gpd.read_file(path)
        )
        if frame.crs is None:
            raise ValueError(f"vector file has no CRS: {path}")
        records.append({
            "area_id": area.area_id,
            "source": source,
            "product": product,
            "data_kind": "building-polygons",
            "time_label": time_label,
            "time_start": time_start,
            "time_end": time_end,
            "time_semantics": time_semantics,
            "publication_date": publication_date,
            "native": True,
            "path": path,
            "source_uri": source_uri,
            "license": license_name,
            "feature_count": len(frame),
            "notes": notes,
            "geometry": area.geometry,
            "vector_crs": frame.crs.to_string(),
            "size_bytes": path.stat().st_size,
            **(file_metadata(path) if checksum else {}),
        })
    return asset_frame(records)


__all__ = ["register_rasters", "register_vectors"]
