"""Location validation and normalization."""

from __future__ import annotations

import geopandas as gpd

from .grids import utm_crs


def safe_id(value: object) -> str:
    """Normalize a value into a filesystem-safe identifier.

    Args:
        value: Identifier-like value to normalize.

    Returns:
        Lowercase hyphen-separated token.

    Raises:
        ValueError: If no identifier characters remain after normalization.
    """
    token = "".join(
        character.lower() if character.isalnum() else "-"
        for character in str(value).strip()
    ).strip("-")
    token = "-".join(part for part in token.split("-") if part)
    if not token:
        raise ValueError(f"location identifier is empty after normalisation: {value!r}")
    return token


def prepare_areas(
    locations: gpd.GeoDataFrame,
    *,
    id_column: str = "area_id",
    point_buffer_m: float | None = None,
) -> gpd.GeoDataFrame:
    """Normalize selected locations into WGS84 polygon download areas.

    Args:
        locations: Input GeoDataFrame with a declared CRS.
        id_column: Column containing stable area identifiers. ``location_id``
            is accepted when the default ``area_id`` is absent.
        point_buffer_m: Radius in metres used to convert point locations into
            polygons. Required when any input geometry is a point.

    Returns:
        GeoDataFrame containing only normalized ``area_id`` and WGS84
        polygon geometry columns.

    Raises:
        ValueError: If the CRS is missing, identifiers are duplicated, point
            buffering is unspecified, or geometries are invalid or unsupported.
    """
    if locations.crs is None:
        raise ValueError("locations must have a CRS")
    result = locations.copy()
    selected_id_column = id_column
    if (
        selected_id_column not in result
        and selected_id_column == "area_id"
        and "location_id" in result
    ):
        selected_id_column = "location_id"
    if selected_id_column not in result:
        raise ValueError(f"locations must contain {id_column!r}")
    result["area_id"] = [
        safe_id(value) for value in result[selected_id_column]
    ]
    if result.area_id.duplicated().any():
        duplicates = result.loc[
            result.area_id.duplicated(), "area_id"
        ].tolist()
        raise ValueError(f"duplicate area_id values: {duplicates}")

    result = result.to_crs(4326)
    point_mask = result.geometry.geom_type.isin(["Point", "MultiPoint"])
    if point_mask.any():
        if point_buffer_m is None or point_buffer_m <= 0:
            raise ValueError("point locations require a positive point_buffer_m")
        for index in result.index[point_mask]:
            point = result.geometry.loc[index].centroid
            result.loc[index, "geometry"] = (
                gpd.GeoSeries([point], crs=4326)
                .to_crs(utm_crs(point.x, point.y))
                .buffer(point_buffer_m)
                .to_crs(4326)
                .iloc[0]
            )
    if not result.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).all():
        raise ValueError("locations must contain only points or (multi)polygons")
    if result.geometry.is_empty.any() or not result.geometry.is_valid.all():
        raise ValueError("location geometries must be non-empty and valid")
    return result[["area_id", "geometry"]].reset_index(drop=True)


__all__ = ["prepare_areas", "safe_id"]
