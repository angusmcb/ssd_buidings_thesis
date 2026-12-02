"""Explicit raster-grid definitions for comparisons and training targets."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyproj
import rasterio
from rasterio.transform import Affine, array_bounds, from_origin
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform


def _safe_id(value: object) -> str:
    token = "".join(
        character.lower() if character.isalnum() else "-"
        for character in str(value).strip()
    ).strip("-")
    token = "-".join(part for part in token.split("-") if part)
    if not token:
        raise ValueError(f"area identifier is empty after normalization: {value!r}")
    return token


@dataclass(frozen=True)
class GridSpec:
    """Exact pixel grid used for one selected area.

    A grid is passed directly to comparison functions; it is not registered in
    a workspace.  This keeps CRS and pixel alignment explicit while allowing
    callers to retain multiple grids (for example, 10 m Sentinel-2 input and
    4 m targets) as separate ordinary mappings.

    Attributes:
        area_id: Stable selected-area identifier.
        crs: Projected coordinate reference system.
        transform: Exact pixel-to-coordinate affine transform.
        width: Number of pixel columns.
        height: Number of pixel rows.
    """

    area_id: str
    crs: str
    transform: Affine
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("grid dimensions must be positive")
        if self.transform.b != 0 or self.transform.d != 0:
            raise ValueError("rotated grids are not supported")
        if self.transform.a <= 0 or self.transform.e >= 0:
            raise ValueError("grid must be north-up")
        if not math.isclose(self.transform.a, -self.transform.e):
            raise ValueError("comparison grids require square pixels")
        object.__setattr__(self, "area_id", _safe_id(self.area_id))
        object.__setattr__(
            self,
            "crs",
            pyproj.CRS.from_user_input(self.crs).to_string(),
        )

    @property
    def resolution_m(self) -> float:
        """Return the positive square-pixel size.

        Returns:
            Pixel width in the grid CRS units.
        """
        return float(self.transform.a)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return exact grid bounds.

        Returns:
            ``(left, bottom, right, top)`` in the grid CRS.
        """
        return tuple(
            float(value)
            for value in array_bounds(self.height, self.width, self.transform)
        )

    @property
    def left(self) -> float:
        """Return the western grid edge.

        Returns:
            Western coordinate in the grid CRS.
        """
        return self.bounds[0]

    @property
    def bottom(self) -> float:
        """Return the southern grid edge.

        Returns:
            Southern coordinate in the grid CRS.
        """
        return self.bounds[1]

    @property
    def right(self) -> float:
        """Return the eastern grid edge.

        Returns:
            Eastern coordinate in the grid CRS.
        """
        return self.bounds[2]

    @property
    def top(self) -> float:
        """Return the northern grid edge.

        Returns:
            Northern coordinate in the grid CRS.
        """
        return self.bounds[3]

    @property
    def fingerprint(self) -> str:
        """Return a stable exact-alignment identifier.

        Returns:
            SHA-256 digest of CRS, transform, width, and height.
        """
        payload = {
            "crs": pyproj.CRS.from_user_input(self.crs).to_wkt(),
            "transform": tuple(float(value) for value in self.transform[:6]),
            "width": self.width,
            "height": self.height,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode()).hexdigest()

    @classmethod
    def from_raster(
        cls,
        area_id: str,
        path: str | Path,
    ) -> "GridSpec":
        """Read an exact grid from an existing georeferenced raster.

        Args:
            area_id: Stable selected-area identifier.
            path: Existing raster whose CRS and pixel grid should be preserved.

        Returns:
            Grid matching the raster exactly.

        Raises:
            ValueError: If the raster has no CRS or uses an unsupported grid.
        """
        with rasterio.open(path) as dataset:
            if dataset.crs is None:
                raise ValueError(f"raster has no CRS: {path}")
            return cls(
                area_id=area_id,
                crs=dataset.crs.to_string(),
                transform=dataset.transform,
                width=dataset.width,
                height=dataset.height,
            )


def utm_crs(longitude: float, latitude: float) -> str:
    """Choose the local WGS84 UTM CRS for a coordinate.

    Args:
        longitude: Longitude in decimal degrees.
        latitude: Latitude in decimal degrees.

    Returns:
        EPSG identifier such as ``"EPSG:32636"``.
    """
    zone = math.floor((longitude + 180) / 6) + 1
    return f"EPSG:{32600 + zone if latitude >= 0 else 32700 + zone}"


def make_grid(
    area_id: str,
    geometry: BaseGeometry,
    resolution_m: float,
) -> GridSpec:
    """Create a snapped local UTM grid enclosing one WGS84 area.

    Args:
        area_id: Stable selected-area identifier.
        geometry: Polygon in EPSG:4326 coordinates.
        resolution_m: Positive output pixel size in metres.

    Returns:
        Grid whose bounds are expanded to whole pixels.

    Raises:
        ValueError: If ``resolution_m`` is not positive.
    """
    if resolution_m <= 0:
        raise ValueError("resolution_m must be positive")
    centroid = geometry.centroid
    crs = utm_crs(centroid.x, centroid.y)
    to_metric = pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform
    left, bottom, right, top = transform(to_metric, geometry).bounds
    left = math.floor(left / resolution_m) * resolution_m
    bottom = math.floor(bottom / resolution_m) * resolution_m
    right = math.ceil(right / resolution_m) * resolution_m
    top = math.ceil(top / resolution_m) * resolution_m
    width = int(round((right - left) / resolution_m))
    height = int(round((top - bottom) / resolution_m))
    return GridSpec(
        area_id=area_id,
        crs=crs,
        transform=from_origin(left, top, resolution_m, resolution_m),
        width=width,
        height=height,
    )


def make_grids(
    areas: gpd.GeoDataFrame,
    *,
    resolution_m: float,
    area_id_column: str = "area_id",
) -> dict[str, GridSpec]:
    """Create one independent comparison grid per selected area.

    Args:
        areas: Polygon download areas with a declared CRS.
        resolution_m: Positive output pixel size in metres.
        area_id_column: Column containing stable area identifiers.

    Returns:
        Mapping from normalized area ID to snapped local UTM grid.

    Raises:
        ValueError: If areas, identifiers, or resolution are invalid.
    """
    if areas.crs is None:
        raise ValueError("areas must have a CRS")
    id_column = area_id_column
    if id_column not in areas and id_column == "area_id" and "location_id" in areas:
        id_column = "location_id"
    if id_column not in areas:
        raise ValueError(f"areas must contain {area_id_column!r}")
    wgs84 = areas.to_crs(4326)
    grids = {
        _safe_id(row[id_column]): make_grid(
            _safe_id(row[id_column]),
            row.geometry,
            resolution_m,
        )
        for _, row in wgs84.iterrows()
    }
    if len(grids) != len(areas):
        raise ValueError("area identifiers must be unique")
    return grids


def grids_from_patch_table(
    patches: pd.DataFrame,
    *,
    resolution_m: float,
    patch_size_m: float = 1_200,
    area_id_column: str = "name",
    zone_column: str = "zone",
    x_column: str = "minx",
    y_column: str = "miny",
    northern_hemisphere: bool = True,
) -> tuple[gpd.GeoDataFrame, dict[str, GridSpec]]:
    """Create exact grids and WGS84 areas from existing UTM patch metadata.

    This is the bridge for the repository's existing Sentinel-2 and Open
    Buildings Temporal patch tables.  Transforms are built directly from
    easting/northing values, avoiding a WGS84 round trip.

    Args:
        patches: Table containing area ID, UTM zone, minimum easting, and
            minimum northing.
        resolution_m: Desired pixel size; it must divide ``patch_size_m``.
        patch_size_m: Square patch edge length in metres.
        area_id_column: Stable patch identifier column.
        zone_column: UTM zone-number column.
        x_column: Minimum-easting column.
        y_column: Minimum-northing column.
        northern_hemisphere: Use northern WGS84 UTM zones when true.

    Returns:
        Tuple containing WGS84 polygon areas and a mapping of exact grids.

    Raises:
        ValueError: If columns, dimensions, identifiers, or resolution are
            invalid.
    """
    required = {area_id_column, zone_column, x_column, y_column}
    missing = sorted(required.difference(patches.columns))
    if missing:
        raise ValueError(f"patch table lacks columns: {missing}")
    if (
        resolution_m <= 0
        or patch_size_m <= 0
        or not float(patch_size_m / resolution_m).is_integer()
    ):
        raise ValueError("resolution_m must divide positive patch_size_m")
    location_frames = []
    grids: dict[str, GridSpec] = {}
    pixels = int(round(patch_size_m / resolution_m))
    for zone, rows in patches.groupby(zone_column):
        epsg = (32600 if northern_hemisphere else 32700) + int(zone)
        projected = gpd.GeoDataFrame(
            {
                "area_id": [_safe_id(value) for value in rows[area_id_column]],
            },
            geometry=[
                box(
                    float(row[x_column]),
                    float(row[y_column]),
                    float(row[x_column]) + patch_size_m,
                    float(row[y_column]) + patch_size_m,
                )
                for _, row in rows.iterrows()
            ],
            crs=f"EPSG:{epsg}",
        )
        location_frames.append(projected.to_crs(4326))
        for (_, row), area_id in zip(rows.iterrows(), projected.area_id):
            left = float(row[x_column])
            bottom = float(row[y_column])
            grids[area_id] = GridSpec(
                area_id=area_id,
                crs=f"EPSG:{epsg}",
                transform=from_origin(
                    left,
                    bottom + patch_size_m,
                    resolution_m,
                    resolution_m,
                ),
                width=pixels,
                height=pixels,
            )
    areas = gpd.GeoDataFrame(
        pd.concat(location_frames, ignore_index=True),
        geometry="geometry",
        crs=4326,
    )
    if areas.area_id.duplicated().any():
        raise ValueError("patch table creates duplicate area identifiers")
    return areas, grids


__all__ = [
    "GridSpec",
    "grids_from_patch_table",
    "make_grid",
    "make_grids",
    "utm_crs",
]
