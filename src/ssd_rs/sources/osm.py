"""Building footprints from a local OpenStreetMap history PBF.

The public API deliberately contains one operation: reconstruct the OSM state
at a UTC instant and return complete building footprints intersecting a WGS84
query geometry. All processing is local and uses ``osmium-tool``; no network
service or response cache is involved.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely import make_valid
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union


_Geometry = Polygon | MultiPolygon | GeometryCollection
_CRS = "EPSG:4326"
_CONTEXT_BUFFER_METRES = 1_000.0
_RESULT_COLUMNS = [
    "osm_type",
    "osm_id",
    "osm_version",
    "edited_at",
    "changeset",
    "building",
    "tags_json",
    "snapshot_at",
    "geometry",
]


def _normalise_geometry(value: _Geometry) -> Polygon | MultiPolygon:
    if not isinstance(value, (Polygon, MultiPolygon, GeometryCollection)):
        raise TypeError(
            "geometry must be a Shapely Polygon, MultiPolygon, or "
            "GeometryCollection"
        )
    if value.is_empty:
        raise ValueError("geometry must not be empty")
    if not value.is_valid:
        value = make_valid(value)

    if isinstance(value, (Polygon, MultiPolygon)):
        polygonal = value
    else:
        parts: list[BaseGeometry] = []
        for part in value.geoms:
            if isinstance(part, (Polygon, MultiPolygon)) and not part.is_empty:
                parts.append(part)
            elif isinstance(part, GeometryCollection) and not part.is_empty:
                try:
                    parts.append(_normalise_geometry(part))
                except ValueError:
                    pass
        if not parts:
            raise ValueError("GeometryCollection contains no polygonal geometry")
        polygonal = unary_union(parts)
        if not isinstance(polygonal, (Polygon, MultiPolygon)):
            raise ValueError(
                "geometry could not be normalised to polygonal content"
            )

    west, south, east, north = polygonal.bounds
    if west < -180 or east > 180 or south < -90 or north > 90:
        raise ValueError(
            "geometry coordinates must be WGS84 longitude/latitude"
        )
    return polygonal


def _normalise_timestamp(value: str | datetime) -> datetime:
    if not isinstance(value, (str, datetime)):
        raise TypeError("at must be an ISO string or datetime")
    if isinstance(value, datetime):
        parsed = value
    else:
        token = value.strip()
        try:
            if len(token) == 10:
                parsed = datetime.strptime(token, "%Y-%m-%d").replace(tzinfo=UTC)
            else:
                parsed = datetime.fromisoformat(token.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError(
                "at must be an ISO date or timestamp, for example "
                "'2023-01-01' or '2023-01-01T12:30:00Z'"
            ) from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).replace(microsecond=0)


def _osmium_timestamp(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _expanded_bounds(
    geometry: Polygon | MultiPolygon,
) -> tuple[float, float, float, float]:
    west, south, east, north = geometry.bounds
    middle_latitude = (south + north) / 2
    latitude_padding = _CONTEXT_BUFFER_METRES / 111_320
    longitude_scale = max(math.cos(math.radians(middle_latitude)), 0.01)
    longitude_padding = _CONTEXT_BUFFER_METRES / (111_320 * longitude_scale)
    return (
        max(-180.0, west - longitude_padding),
        max(-90.0, south - latitude_padding),
        min(180.0, east + longitude_padding),
        min(90.0, north + latitude_padding),
    )


def _run_osmium(arguments: list[str]) -> float:
    started = time.perf_counter()
    try:
        subprocess.run(
            ["osmium", *arguments],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() or error.stdout.strip() or "unknown error"
        raise RuntimeError(
            f"osmium {' '.join(arguments[:2])} failed: {detail}"
        ) from error
    return time.perf_counter() - started


def _empty_result(snapshot_at: datetime) -> gpd.GeoDataFrame:
    result = gpd.GeoDataFrame(
        {
            "osm_type": pd.Series(dtype="string"),
            "osm_id": pd.Series(dtype="Int64"),
            "osm_version": pd.Series(dtype="Int64"),
            "edited_at": pd.Series(dtype="datetime64[ns, UTC]"),
            "changeset": pd.Series(dtype="Int64"),
            "building": pd.Series(dtype="string"),
            "tags_json": pd.Series(dtype="string"),
            "snapshot_at": pd.Series(dtype="datetime64[ns, UTC]"),
        },
        geometry=gpd.GeoSeries([], crs=_CRS),
        crs=_CRS,
    )
    result.attrs["snapshot_at"] = _osmium_timestamp(snapshot_at)
    return result[_RESULT_COLUMNS]


def _attribute_timestamp(value: object) -> pd.Timestamp:
    if isinstance(value, (int, float)):
        return pd.to_datetime(value, unit="s", utc=True)
    return pd.to_datetime(value, utc=True)


def _read_export(
    path: Path,
    *,
    query: Polygon | MultiPolygon,
    snapshot_at: datetime,
) -> gpd.GeoDataFrame:
    records: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            token = line.lstrip("\x1e").strip()
            if not token:
                continue
            feature = json.loads(token)
            properties = dict(feature.get("properties", {}))
            building = properties.get("building")
            if building is None or str(building).strip().lower() == "no":
                continue
            candidate = shape(feature["geometry"])
            if not candidate.is_valid:
                candidate = make_valid(candidate)
            if isinstance(candidate, GeometryCollection):
                parts = [
                    part
                    for part in candidate.geoms
                    if isinstance(part, (Polygon, MultiPolygon))
                    and not part.is_empty
                ]
                if not parts:
                    continue
                candidate = unary_union(parts)
            if not isinstance(candidate, (Polygon, MultiPolygon)):
                continue
            if not candidate.intersects(query):
                continue

            tags = {
                key: value
                for key, value in properties.items()
                if not key.startswith("@")
            }
            records.append({
                "osm_type": properties.get("@type"),
                "osm_id": properties.get("@id"),
                "osm_version": properties.get("@version"),
                "edited_at": _attribute_timestamp(properties.get("@timestamp")),
                "changeset": properties.get("@changeset"),
                "building": str(building),
                "tags_json": json.dumps(
                    tags,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                "snapshot_at": pd.Timestamp(snapshot_at),
                "geometry": candidate,
            })

    if not records:
        return _empty_result(snapshot_at)
    result = gpd.GeoDataFrame(records, geometry="geometry", crs=_CRS)
    result = result.drop_duplicates(["osm_type", "osm_id"]).reset_index(drop=True)
    result["osm_type"] = result.osm_type.astype("string")
    result["osm_id"] = result.osm_id.astype("Int64")
    result["osm_version"] = result.osm_version.astype("Int64")
    result["changeset"] = result.changeset.astype("Int64")
    result["edited_at"] = result.edited_at.astype("datetime64[ns, UTC]")
    result["snapshot_at"] = result.snapshot_at.astype("datetime64[ns, UTC]")
    result["building"] = result.building.astype("string")
    result["tags_json"] = result.tags_json.astype("string")
    return result[_RESULT_COLUMNS]


def get_buildings(
    geometry: _Geometry,
    *,
    at: str | datetime,
    history_path: str | Path,
    work_dir: str | Path | None = None,
) -> gpd.GeoDataFrame:
    """Return complete historical OSM buildings intersecting ``geometry``.

    Args:
        geometry: Shapely Polygon, MultiPolygon, or GeometryCollection in
            WGS84 longitude/latitude coordinates. Non-polygonal members of a
            GeometryCollection are ignored.
        at: UTC snapshot date or timestamp. Naive values are interpreted as
            UTC and dates select midnight at the start of that day.
        history_path: Local reference-complete OSM history PBF, normally the
            African building-history artifact produced by
            ``scripts/build_africa_osm_building_history.py``.
        work_dir: Optional parent for temporary intermediates. On HPC this
            should be node-local storage with enough room for the dated
            African snapshot. The directory itself is not removed.

    Returns:
        A WGS84 GeoDataFrame with one row per building way or relation valid
        at ``at``. Full footprints are returned when they intersect the query;
        geometries are not clipped. Stage durations in seconds are available
        in ``result.attrs["timings_seconds"]``.

    Raises:
        FileNotFoundError: If the history PBF, work directory, or
            ``osmium-tool`` executable is unavailable.
        RuntimeError: If an Osmium processing stage fails.
        TypeError: If the geometry or timestamp has the wrong Python type.
        ValueError: If the geometry is empty/non-polygonal or the timestamp is
            malformed.
    """
    if shutil.which("osmium") is None:
        raise FileNotFoundError(
            "osmium-tool is required; install the 'osmium-tool' system package"
        )
    source = Path(history_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"OSM history PBF does not exist: {source}")
    temporary_parent = None
    if work_dir is not None:
        temporary_parent = Path(work_dir).expanduser().resolve()
        if not temporary_parent.is_dir():
            raise FileNotFoundError(
                f"temporary work directory does not exist: {temporary_parent}"
            )

    query = _normalise_geometry(geometry)
    snapshot_at = _normalise_timestamp(at)
    bounds = _expanded_bounds(query)
    bbox = ",".join(f"{coordinate:.9f}" for coordinate in bounds)
    timings: dict[str, float] = {}

    with tempfile.TemporaryDirectory(
        prefix="ssd-rs-osm-",
        dir=temporary_parent,
    ) as temporary_name:
        temporary = Path(temporary_name)
        snapshot = temporary / "snapshot.osm.pbf"
        local = temporary / "aoi.osm.pbf"
        tagged = temporary / "buildings.osm.pbf"
        exported = temporary / "buildings.geojsonseq"

        timings["time_filter"] = _run_osmium([
            "time-filter",
            str(source),
            _osmium_timestamp(snapshot_at),
            "-o",
            str(snapshot),
        ])
        timings["spatial_extract"] = _run_osmium([
            "extract",
            "--bbox",
            bbox,
            "--strategy",
            "smart",
            "--option",
            "types=multipolygon",
            "--option",
            "tags=building",
            str(snapshot),
            "-o",
            str(local),
        ])
        timings["tag_filter"] = _run_osmium([
            "tags-filter",
            str(local),
            "a/building",
            "-o",
            str(tagged),
        ])
        timings["export"] = _run_osmium([
            "export",
            "--geometry-types=polygon",
            "--attributes=type,id,version,changeset,timestamp",
            "--format=geojsonseq",
            "--format-option=print_record_separator=false",
            str(tagged),
            "-o",
            str(exported),
        ])
        parse_started = time.perf_counter()
        result = _read_export(
            exported,
            query=query,
            snapshot_at=snapshot_at,
        )
        timings["parse_and_intersect"] = time.perf_counter() - parse_started

    result.attrs["timings_seconds"] = timings
    result.attrs["total_seconds"] = sum(timings.values())
    result.attrs["history_path"] = str(source)
    result.attrs["snapshot_at"] = _osmium_timestamp(snapshot_at)
    result.attrs["context_buffer_metres"] = _CONTEXT_BUFFER_METRES
    return result


__all__ = ["get_buildings"]
