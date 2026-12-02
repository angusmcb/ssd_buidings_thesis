"""Microsoft GlobalML Building Footprints."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box, shape

from ssd_rs.cache import Cache, default_cache
from ssd_rs.assets import (
    asset_frame,
    file_metadata,
    output_path,
    prepare_areas,
)

INDEX_URL = (
    "https://minedbuildings.z5.web.core.windows.net/"
    "global-buildings/dataset-links.csv"
)


def quadkey_bounds(quadkey: str) -> tuple[float, float, float, float]:
    """Convert a Bing Maps quadkey to WGS84 bounds.

    Args:
        quadkey: Bing tile quadkey.

    Returns:
        ``(left, bottom, right, top)`` in decimal degrees.
    """
    tile_x = tile_y = 0
    level = len(quadkey)
    for position, digit in enumerate(quadkey):
        mask_value = 1 << (level - position - 1)
        if digit in "13":
            tile_x |= mask_value
        if digit in "23":
            tile_y |= mask_value

    def pixel_edge(x: int, y: int) -> tuple[float, float]:
        count = 2**level
        longitude = x / count * 360.0 - 180.0
        latitude = math.degrees(
            math.atan(math.sinh(math.pi * (1 - 2 * y / count)))
        )
        return longitude, latitude

    left, top = pixel_edge(tile_x, tile_y)
    right, bottom = pixel_edge(tile_x + 1, tile_y + 1)
    return left, bottom, right, top


def _read_partition(url: str, cache: Cache) -> gpd.GeoDataFrame:
    key = cache.key({"url": url})
    path = cache.download(
        "microsoft-buildings",
        f"partition-{key}",
        url,
        suffix=".geojsonl.gz",
    )
    frame = pd.read_json(path, lines=True, compression="gzip")

    features = _geojson_features(frame)
    properties = pd.json_normalize([
        feature.get("properties", {})
        for feature in features
    ])
    geometry = gpd.GeoSeries(
        [shape(feature["geometry"]) for feature in features],
        crs=4326,
    )
    return gpd.GeoDataFrame(properties, geometry=geometry, crs=4326)


def _geojson_features(frame: pd.DataFrame) -> list[dict]:
    if {"geometry", "properties"}.issubset(frame.columns):
        return frame.to_dict(orient="records")
    if "features" in frame:
        return [
            feature
            for collection in frame["features"]
            for feature in collection
        ]
    raise ValueError(
        f"unrecognised Microsoft GeoJSONL schema: {frame.columns.tolist()}"
    )


def download(
    areas: gpd.GeoDataFrame,
    output_dir: str | Path,
    *,
    workers: int = 4,
    area_id_column: str = "area_id",
    cache: Cache | None = None,
) -> gpd.GeoDataFrame:
    """Download current Microsoft polygons for selected locations.

    The global partition index and intersecting GeoJSONL partitions are cached.
    Exact AOI intersections are stored as native vector artifacts in ``study``.

    Args:
        areas: Selected polygon download areas with stable identifiers.
        output_dir: Caller-owned root directory for downloaded artifacts.
        workers: Maximum concurrent partition downloads.
        area_id_column: Input column containing stable area identifiers.
        cache: Shared source cache for the index and partitions.

    Returns:
        Asset GeoDataFrame with one native polygon file per selected area.
    """
    store = cache if cache is not None else default_cache()
    if workers <= 0:
        raise ValueError("workers must be greater than zero")
    selected_areas = prepare_areas(areas, area_id_column=area_id_column)
    index_path = store.download(
        "microsoft-buildings",
        "dataset-links",
        INDEX_URL,
        suffix=".csv",
    )
    index = pd.read_csv(index_path, dtype={"QuadKey": str})
    index["geometry"] = [
        box(*quadkey_bounds(quadkey))
        for quadkey in index["QuadKey"]
    ]
    tile_index = gpd.GeoDataFrame(index, geometry="geometry", crs=4326)
    selected_rows = pd.concat([
        tile_index[tile_index.intersects(geometry)]
        for geometry in selected_areas.geometry
    ]).drop_duplicates(subset=["Url"])
    with ThreadPoolExecutor(max_workers=workers) as executor:
        partitions = list(executor.map(
            lambda url: _read_partition(url, store),
            selected_rows.Url,
        ))
    candidates = gpd.GeoDataFrame(
        pd.concat(partitions, ignore_index=True),
        crs=4326,
    )
    records = []
    publication_date = str(index.UploadDate.max())
    for area in selected_areas.itertuples(index=False):
        selected = candidates[candidates.intersects(area.geometry)].copy()
        destination = output_path(
            output_dir,
            "microsoft-global-buildings",
            area.area_id,
            "features.parquet",
        )
        selected.to_parquet(destination, index=False)
        records.append({
            "area_id": area.area_id,
            "source": "microsoft-global-buildings",
            "product": "building-polygons",
            "data_kind": "building-polygons",
            "time_label": f"release-{publication_date}",
            "time_semantics": "imagery-date-varies",
            "publication_date": publication_date,
            "native": True,
            "path": destination,
            "source_uri": INDEX_URL,
            "license": "CDLA-Permissive-2.0",
            "feature_count": len(selected),
            "notes": (
                "Release date is not the imagery date; Microsoft reports source "
                "imagery varying approximately 2014-2024 globally."
            ),
            "geometry": area.geometry,
            **file_metadata(destination),
        })
    return asset_frame(records)


__all__ = ["download", "quadkey_bounds"]
