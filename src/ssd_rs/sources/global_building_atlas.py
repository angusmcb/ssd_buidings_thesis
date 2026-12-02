"""GlobalBuildingAtlas polygon products."""

from __future__ import annotations

import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from ssd_rs.cache import Cache, default_cache
from ssd_rs.assets import (
    asset_frame,
    file_metadata,
    output_path,
    prepare_areas,
)


def tile_name(longitude: float, latitude: float) -> str:
    """Return the publisher's five-degree tile containing a coordinate.

    Args:
        longitude: Longitude in decimal degrees.
        latitude: Latitude in decimal degrees.

    Returns:
        GBA tile token such as ``"e030_n05_e035_n00"``.
    """
    left = math.floor(longitude / 5) * 5
    bottom = math.floor(latitude / 5) * 5
    right, top = left + 5, bottom + 5

    def longitude_token(value: float) -> str:
        return f"{'e' if value >= 0 else 'w'}{abs(value):03d}"

    def latitude_token(value: float) -> str:
        return f"{'n' if value >= 0 else 's'}{abs(value):02d}"

    return (
        f"{longitude_token(left)}_{latitude_token(top)}_"
        f"{longitude_token(right)}_{latitude_token(bottom)}"
    )


def _tiles(geometry: BaseGeometry) -> set[str]:
    minx, miny, maxx, maxy = geometry.bounds
    longitudes = np.arange(math.floor(minx / 5) * 5, maxx + 5, 5)
    latitudes = np.arange(math.floor(miny / 5) * 5, maxy + 5, 5)
    return {
        tile_name(float(longitude), float(latitude))
        for longitude in longitudes
        for latitude in latitudes
        if box(
            longitude,
            latitude,
            longitude + 5,
            latitude + 5,
        ).intersects(geometry)
    }


def download(
    areas: gpd.GeoDataFrame,
    output_dir: str | Path,
    *,
    include_noncommercial_part: bool = False,
    area_id_column: str = "area_id",
    cache: Cache | None = None,
) -> gpd.GeoDataFrame:
    """Download intersecting GBA polygons, keeping licence parts separate.

    The ODbL product is always separate from the optional CC-BY-NC product so
    downstream comparisons cannot silently erase licence restrictions.

    Args:
        areas: Selected polygon download areas with stable identifiers.
        output_dir: Caller-owned root directory for downloaded artifacts.
        include_noncommercial_part: Also acquire the separately cataloged
            CC-BY-NC LoD1 product when true.
        area_id_column: Input column containing stable area identifiers.
        cache: Shared source cache and Hugging Face download directory.

    Returns:
        Asset GeoDataFrame with one record per area and
        separately licensed product.

    Raises:
        FileNotFoundError: If a required GBA tile cannot be uniquely resolved.
    """
    from huggingface_hub import HfApi, hf_hub_download

    store = cache if cache is not None else default_cache()
    selected_areas = prepare_areas(areas, area_id_column=area_id_column)
    records = []
    parts = [
        (
            "zhu-xlab/GBA.ODbLPolygon",
            "",
            "global-building-atlas-odbl",
            "ODbL-1.0",
        ),
    ]
    if include_noncommercial_part:
        parts.append((
            "zhu-xlab/GBA.LoD1",
            "Polygon/africa",
            "global-building-atlas-cc-by-nc",
            "CC-BY-NC-4.0",
        ))
    api = HfApi()
    for area in selected_areas.itertuples(index=False):
        for repo_id, folder, source_name, license_name in parts:
            available = api.list_repo_files(repo_id, repo_type="dataset")
            frames = []
            source_paths = []
            for tile in sorted(_tiles(area.geometry)):
                suffix = f"/{tile}.geojson"
                candidates = [
                    path
                    for path in available
                    if path.endswith(suffix)
                    and (not folder or path.startswith(f"{folder}/"))
                ]
                if len(candidates) != 1:
                    raise FileNotFoundError(
                        f"expected one {repo_id} tile ending {suffix}, "
                        f"got {candidates}"
                    )
                filename = candidates[0]
                cached = hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=filename,
                    cache_dir=store.namespace("global-building-atlas"),
                )
                source_paths.append(filename)
                frame = gpd.read_file(cached)
                if frame.total_bounds[[0, 2]].max() > 180:
                    frame = (
                        frame.set_crs(3857, allow_override=True)
                        .to_crs(4326)
                    )
                else:
                    frame = frame.set_crs(4326, allow_override=True)
                frames.append(frame)
            candidates = gpd.GeoDataFrame(
                pd.concat(frames, ignore_index=True),
                crs=4326,
            )
            selected = candidates[
                candidates.intersects(area.geometry)
            ].copy()
            destination = output_path(
                output_dir,
                source_name,
                area.area_id,
                "features.parquet",
            )
            selected.to_parquet(destination, index=False)
            records.append({
                "area_id": area.area_id,
                "source": source_name,
                "product": "building-polygons",
                "data_kind": "building-polygons",
                "time_label": "release-2025",
                "time_semantics": "fused-source-dates-vary",
                "publication_date": "2025",
                "native": True,
                "path": destination,
                "source_uri": (
                    f"https://huggingface.co/datasets/{repo_id}; "
                    + ", ".join(source_paths)
                ),
                "license": license_name,
                "feature_count": len(selected),
                "notes": (
                    "GBA fuses earlier sources; release year is not a uniform "
                    "building or imagery observation date."
                ),
                "geometry": area.geometry,
                **file_metadata(destination),
            })
    return asset_frame(records)


__all__ = ["download", "tile_name"]
