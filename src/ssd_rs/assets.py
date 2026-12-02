"""Common input and output conventions for selected-sample downloads.

The helpers in this module are intentionally small.  They do not own a
catalog, choose a comparison grid, or perform downloads.  They only normalize
download areas and construct portable GeoDataFrame manifests describing files
created by independent source modules.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

ASSET_COLUMNS = [
    "area_id",
    "source",
    "product",
    "data_kind",
    "time_label",
    "time_start",
    "time_end",
    "time_semantics",
    "publication_date",
    "native",
    "path",
    "source_uri",
    "license",
    "feature_count",
    "checksum",
    "size_bytes",
    "notes",
    "geometry",
]


def safe_id(value: object) -> str:
    """Convert an identifier to a stable filesystem-safe token.

    Args:
        value: Identifier-like value.

    Returns:
        Lowercase hyphen-separated identifier.

    Raises:
        ValueError: If no identifier characters remain after normalization.
    """
    token = "".join(
        character.lower() if character.isalnum() else "-"
        for character in str(value).strip()
    ).strip("-")
    token = "-".join(part for part in token.split("-") if part)
    if not token:
        raise ValueError(f"area identifier is empty after normalization: {value!r}")
    return token


def prepare_areas(
    areas: gpd.GeoDataFrame,
    *,
    area_id_column: str = "area_id",
) -> gpd.GeoDataFrame:
    """Normalize selected polygon download areas to WGS84.

    All source download functions call this helper, so they share the same
    validation and identifier rules.  Additional input columns are deliberately
    omitted from the returned frame; callers can join them back by ``area_id``.

    Args:
        areas: Polygon or multipolygon download areas with a declared CRS.
        area_id_column: Column containing stable area identifiers.  For
            convenience, ``location_id`` is accepted when the default
            ``area_id`` column is absent.

    Returns:
        WGS84 GeoDataFrame containing ``area_id`` and geometry.

    Raises:
        ValueError: If the CRS, identifiers, or geometries are invalid.
    """
    if not isinstance(areas, gpd.GeoDataFrame):
        raise TypeError("areas must be a GeoDataFrame")
    if areas.crs is None:
        raise ValueError("areas must have a CRS")
    if areas.empty:
        raise ValueError("areas must contain at least one row")
    id_column = area_id_column
    if id_column not in areas and id_column == "area_id" and "location_id" in areas:
        id_column = "location_id"
    if id_column not in areas:
        raise ValueError(f"areas must contain {area_id_column!r}")
    result = areas[[id_column, areas.geometry.name]].copy().to_crs(4326)
    result["area_id"] = [safe_id(value) for value in result[id_column]]
    if result.area_id.duplicated().any():
        duplicates = result.loc[result.area_id.duplicated(), "area_id"].tolist()
        raise ValueError(f"duplicate area_id values: {duplicates}")
    if not result.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).all():
        raise ValueError("download areas must contain only polygons or multipolygons")
    if (
        result.geometry.isna().any()
        or result.geometry.is_empty.any()
        or not result.geometry.is_valid.all()
    ):
        raise ValueError("download area geometries must be non-empty and valid")
    result = result[["area_id", result.geometry.name]]
    if result.geometry.name != "geometry":
        result = result.rename_geometry("geometry")
    return result.reset_index(drop=True)


def output_path(
    output_dir: str | Path,
    source: str,
    area_id: str,
    *parts: str,
) -> Path:
    """Return a deterministic writable path for a selected source artifact.

    Args:
        output_dir: Root chosen by the caller for downloaded data.
        source: Stable source identifier.
        area_id: Stable selected-area identifier.
        *parts: Filename or source-specific subdirectory components.

    Returns:
        Absolute path below ``output_dir/source/area_id``.  Its parent
        directory is created.
    """
    root = Path(output_dir).expanduser().resolve()
    path = root / safe_id(source) / safe_id(area_id)
    for part in parts:
        path /= part
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def file_metadata(path: str | Path) -> dict[str, object]:
    """Calculate reproducibility metadata for a local artifact.

    Args:
        path: Existing local file.

    Returns:
        Dictionary containing SHA-256 ``checksum`` and ``size_bytes``.

    Raises:
        FileNotFoundError: If ``path`` does not identify a file.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return {"checksum": digest.hexdigest(), "size_bytes": file_path.stat().st_size}


def asset_frame(
    records: Iterable[Mapping[str, Any]],
) -> gpd.GeoDataFrame:
    """Construct a source-agnostic artifact manifest.

    Missing common fields are filled with ``None`` and source-specific fields
    are retained.  Geometry always represents the selected download area, not
    an assertion that a raster completely covers that area.

    Args:
        records: Artifact dictionaries containing at least ``area_id``,
            ``source``, ``product``, ``data_kind``, ``path``, and WGS84
            ``geometry``.

    Returns:
        WGS84 GeoDataFrame with common columns first and any source-specific
        columns afterwards.

    Raises:
        ValueError: If a record lacks a required field or has an invalid path.
    """
    rows = [dict(record) for record in records]
    if not rows:
        return gpd.GeoDataFrame(
            {column: [] for column in ASSET_COLUMNS},
            geometry="geometry",
            crs=4326,
        )
    required = {"area_id", "source", "product", "data_kind", "path", "geometry"}
    for index, row in enumerate(rows):
        missing = sorted(required.difference(row))
        if missing:
            raise ValueError(f"asset record {index} lacks fields: {missing}")
        row["area_id"] = safe_id(row["area_id"])
        row["path"] = str(Path(row["path"]).expanduser().resolve())
        for column in ASSET_COLUMNS:
            row.setdefault(column, None)
    frame = gpd.GeoDataFrame(rows, geometry="geometry", crs=4326)
    extra = [column for column in frame.columns if column not in ASSET_COLUMNS]
    return frame[[*ASSET_COLUMNS, *extra]]


def combine_assets(
    *manifests: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Concatenate independent asset manifests.

    Args:
        *manifests: Source or derived GeoDataFrames returned by this API.

    Returns:
        One WGS84 asset GeoDataFrame.  An empty call returns an empty common
        manifest.

    Raises:
        ValueError: If a non-empty manifest lacks a CRS.
    """
    frames = []
    for manifest in manifests:
        if manifest.empty:
            continue
        if manifest.crs is None:
            raise ValueError("asset manifests must have a CRS")
        frames.append(manifest.to_crs(4326))
    if not frames:
        return asset_frame([])
    return gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True, sort=False),
        geometry="geometry",
        crs=4326,
    )


__all__ = [
    "ASSET_COLUMNS",
    "asset_frame",
    "combine_assets",
    "file_metadata",
    "output_path",
    "prepare_areas",
    "safe_id",
]
