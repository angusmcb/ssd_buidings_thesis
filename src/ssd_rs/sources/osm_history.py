"""Materialized building polygons from an OpenStreetMap history file.

The module intentionally exposes only two operations: translate a
reference-complete OSM history into an immutable GeoParquet dataset, and read
the building polygons valid at one instant and intersecting a query geometry.

This first schema supports closed building ways. Building nodes are ignored and
building multipolygon relations are counted in the manifest but not emitted.
Pyosmium's ordinary location and area handlers cannot be used on history files
because they retain only the latest referenced object version. The builder
therefore creates a private, disposable SQLite index and resolves every node at
the timestamp of each effective way state.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import sqlite3
import tempfile
import uuid
from array import array
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import osmium
import pandas as pd
from shapely import make_valid, normalize, to_wkb
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

_CRS = "EPSG:4326"
_SCHEMA_VERSION = 1
_ROWS_PER_FILE = 250_000
_ROW_GROUP_SIZE = 65_536
_SQL_PARAMETER_BATCH = 900
_WAY_GROUP_BATCH = 1_000
_RESULT_COLUMNS = ["osm_id", "valid_from", "valid_to", "geometry"]


def _normalise_geometry(value: BaseGeometry) -> Polygon | MultiPolygon:
    if not isinstance(value, (Polygon, MultiPolygon, GeometryCollection)):
        raise TypeError(
            "geometry must be a Shapely Polygon, MultiPolygon, or "
            "GeometryCollection"
        )
    if value.is_empty:
        raise ValueError("geometry must not be empty")
    if not value.is_valid:
        value = make_valid(value)
    if isinstance(value, GeometryCollection):
        parts = [
            part
            for part in value.geoms
            if isinstance(part, (Polygon, MultiPolygon)) and not part.is_empty
        ]
        if not parts:
            raise ValueError("GeometryCollection contains no polygonal geometry")
        value = unary_union(parts)
    if not isinstance(value, (Polygon, MultiPolygon)) or value.is_empty:
        raise ValueError("geometry could not be normalised to polygonal content")
    west, south, east, north = value.bounds
    if west < -180 or east > 180 or south < -90 or north > 90:
        raise ValueError("geometry coordinates must be WGS84 longitude/latitude")
    return value


def _normalise_timestamp(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        parsed = value
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC).replace(microsecond=0)
    if not isinstance(value, str):
        raise TypeError("at must be an ISO string or datetime")
    token = value.strip()
    try:
        parsed = (
            datetime.strptime(token, "%Y-%m-%d").replace(tzinfo=UTC)
            if len(token) == 10
            else datetime.fromisoformat(token.replace("Z", "+00:00"))
        )
    except ValueError as error:
        raise ValueError(
            "at must be an ISO date or timestamp, for example "
            "'2023-01-01T12:30:00Z'"
        ) from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).replace(microsecond=0)


def _unix_seconds(value: datetime) -> int:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return int(value.timestamp())


def _utc_text(seconds: int) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat().replace("+00:00", "Z")


def _qualifies_as_building(tags: dict[str, str], visible: bool) -> bool:
    value = tags.get("building")
    return bool(
        visible
        and value is not None
        and value.strip()
        and value.strip().lower() != "no"
    )


def _encode_references(references: Iterable[int]) -> bytes:
    values = array("q", references)
    if values.itemsize != 8:
        raise RuntimeError("platform does not provide 64-bit signed array values")
    if os.sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def _decode_references(value: bytes) -> tuple[int, ...]:
    result = array("q")
    result.frombytes(value)
    if os.sys.byteorder != "little":
        result.byteswap()
    return tuple(result)


def _spread_bits(value: int) -> int:
    """Spread 31 coordinate bits across the even bits of a uint64."""
    value &= 0x7FFFFFFF
    value = (value | (value << 16)) & 0x0000FFFF0000FFFF
    value = (value | (value << 8)) & 0x00FF00FF00FF00FF
    value = (value | (value << 4)) & 0x0F0F0F0F0F0F0F0F
    value = (value | (value << 2)) & 0x3333333333333333
    return (value | (value << 1)) & 0x5555555555555555


def _spatial_key(geometry: Polygon | MultiPolygon) -> int:
    west, south, east, north = geometry.bounds
    longitude = (west + east) / 2
    latitude = (south + north) / 2
    scale = (1 << 31) - 1
    x = min(scale, max(0, round((longitude + 180.0) / 360.0 * scale)))
    y = min(scale, max(0, round((latitude + 90.0) / 180.0 * scale)))
    return _spread_bits(x) | (_spread_bits(y) << 1)


def _polygonal_way(coordinates: Sequence[tuple[float, float]]) -> Polygon | MultiPolygon | None:
    if len(coordinates) < 4 or coordinates[0] != coordinates[-1]:
        return None
    candidate: BaseGeometry = Polygon(coordinates)
    if candidate.is_empty:
        return None
    if not candidate.is_valid:
        candidate = make_valid(candidate)
    if isinstance(candidate, GeometryCollection):
        parts = [
            part
            for part in candidate.geoms
            if isinstance(part, (Polygon, MultiPolygon)) and not part.is_empty
        ]
        candidate = unary_union(parts) if parts else GeometryCollection()
    if not isinstance(candidate, (Polygon, MultiPolygon)) or candidate.is_empty:
        return None
    return normalize(candidate)


def _history_manifest_path(source: Path) -> Path:
    return source.with_suffix(source.suffix + ".manifest.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_manifest(source: Path) -> tuple[dict[str, object] | None, Path]:
    path = _history_manifest_path(source)
    if not path.is_file():
        return None, path
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"OSM history manifest is not an object: {path}")
    return value, path


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-262144")
    connection.executescript(
        """
        CREATE TABLE way_versions (
            osm_id INTEGER NOT NULL,
            version INTEGER NOT NULL,
            valid_from INTEGER NOT NULL,
            visible INTEGER NOT NULL,
            building INTEGER NOT NULL,
            node_references BLOB NOT NULL,
            PRIMARY KEY (osm_id, valid_from, version)
        ) WITHOUT ROWID;
        CREATE TABLE needed_nodes (
            node_id INTEGER PRIMARY KEY
        ) WITHOUT ROWID;
        CREATE TABLE node_versions (
            node_id INTEGER NOT NULL,
            valid_from INTEGER NOT NULL,
            version INTEGER NOT NULL,
            visible INTEGER NOT NULL,
            longitude_e7 INTEGER,
            latitude_e7 INTEGER,
            PRIMARY KEY (node_id, valid_from, version)
        ) WITHOUT ROWID;
        CREATE TABLE states (
            osm_id INTEGER NOT NULL,
            valid_from INTEGER NOT NULL,
            valid_to INTEGER,
            geometry BLOB NOT NULL,
            spatial_key INTEGER NOT NULL,
            PRIMARY KEY (osm_id, valid_from)
        ) WITHOUT ROWID;
        """
    )
    return connection


def _flush_way_group(
    connection: sqlite3.Connection,
    versions: list[tuple[int, int, int, int, int, bytes]],
) -> bool:
    if not versions or not any(version[4] for version in versions):
        return False
    connection.executemany(
        "INSERT INTO way_versions VALUES (?, ?, ?, ?, ?, ?)",
        versions,
    )
    needed = {
        node_id
        for _, _, _, _, building, encoded in versions
        if building
        for node_id in _decode_references(encoded)
    }
    connection.executemany(
        "INSERT OR IGNORE INTO needed_nodes VALUES (?)",
        ((node_id,) for node_id in needed),
    )
    return True


def _index_way_histories(
    source: Path,
    connection: sqlite3.Connection,
) -> dict[str, int | list[int]]:
    entities = osmium.osm.osm_entity_bits.WAY | osmium.osm.osm_entity_bits.RELATION
    current_way_id: int | None = None
    versions: list[tuple[int, int, int, int, int, bytes]] = []
    building_way_count = 0
    relation_ids: set[int] = set()
    maximum_timestamp = 0

    for obj in osmium.FileProcessor(source, entities):
        timestamp = _unix_seconds(obj.timestamp)
        maximum_timestamp = max(maximum_timestamp, timestamp)
        if obj.is_relation():
            if _qualifies_as_building(dict(obj.tags), bool(obj.visible)):
                relation_ids.add(int(obj.id))
            continue
        osm_id = int(obj.id)
        if current_way_id is not None and osm_id != current_way_id:
            building_way_count += int(_flush_way_group(connection, versions))
            versions = []
        current_way_id = osm_id
        tags = dict(obj.tags)
        building = int(_qualifies_as_building(tags, bool(obj.visible)))
        references = _encode_references(int(node.ref) for node in obj.nodes)
        versions.append((
            osm_id,
            int(obj.version),
            timestamp,
            int(bool(obj.visible)),
            building,
            references,
        ))
    building_way_count += int(_flush_way_group(connection, versions))
    connection.commit()
    return {
        "building_way_count": building_way_count,
        "unsupported_building_relation_count": len(relation_ids),
        "unsupported_building_relation_ids_sample": sorted(relation_ids)[:100],
        "maximum_object_timestamp": maximum_timestamp,
    }


def _index_node_histories(
    source: Path,
    connection: sqlite3.Connection,
) -> dict[str, int]:
    wanted_cursor = iter(
        connection.execute("SELECT node_id FROM needed_nodes ORDER BY node_id")
    )
    wanted_row = next(wanted_cursor, None)
    pending: list[tuple[int, int, int, int, int | None, int | None]] = []
    stored_versions = 0
    maximum_timestamp = 0

    for node in osmium.FileProcessor(source, osmium.osm.osm_entity_bits.NODE):
        node_id = int(node.id)
        while wanted_row is not None and int(wanted_row[0]) < node_id:
            wanted_row = next(wanted_cursor, None)
        if wanted_row is None:
            break
        if int(wanted_row[0]) != node_id:
            continue
        timestamp = _unix_seconds(node.timestamp)
        maximum_timestamp = max(maximum_timestamp, timestamp)
        visible = bool(node.visible)
        pending.append((
            node_id,
            timestamp,
            int(node.version),
            int(visible),
            int(node.location.x) if visible else None,
            int(node.location.y) if visible else None,
        ))
        if len(pending) >= 20_000:
            connection.executemany("INSERT INTO node_versions VALUES (?, ?, ?, ?, ?, ?)", pending)
            stored_versions += len(pending)
            pending.clear()
    if pending:
        connection.executemany("INSERT INTO node_versions VALUES (?, ?, ?, ?, ?, ?)", pending)
        stored_versions += len(pending)
    connection.commit()
    missing = int(connection.execute(
        """
        SELECT COUNT(*)
        FROM needed_nodes AS needed
        LEFT JOIN node_versions AS versions ON versions.node_id = needed.node_id
        WHERE versions.node_id IS NULL
        """
    ).fetchone()[0])
    return {
        "needed_node_count": int(
            connection.execute("SELECT COUNT(*) FROM needed_nodes").fetchone()[0]
        ),
        "stored_node_version_count": stored_versions,
        "missing_node_count": missing,
        "maximum_node_timestamp": maximum_timestamp,
    }


def _chunks(values: Sequence[int], size: int) -> Iterator[Sequence[int]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _load_node_histories(
    connection: sqlite3.Connection,
    node_ids: set[int],
) -> dict[int, tuple[tuple[int, int, int, int | None, int | None], ...]]:
    result: dict[int, list[tuple[int, int, int, int | None, int | None]]] = {
        node_id: [] for node_id in node_ids
    }
    ordered = sorted(node_ids)
    for batch in _chunks(ordered, _SQL_PARAMETER_BATCH):
        placeholders = ",".join("?" for _ in batch)
        rows = connection.execute(
            f"""
            SELECT node_id, valid_from, version, visible, longitude_e7, latitude_e7
            FROM node_versions
            WHERE node_id IN ({placeholders})
            ORDER BY node_id, valid_from, version
            """,
            tuple(batch),
        )
        for node_id, valid_from, version, visible, longitude, latitude in rows:
            result[int(node_id)].append((
                int(valid_from),
                int(version),
                int(visible),
                None if longitude is None else int(longitude),
                None if latitude is None else int(latitude),
            ))
    return {key: tuple(value) for key, value in result.items()}


def _way_group_batches(
    connection: sqlite3.Connection,
) -> Iterator[list[list[tuple[int, int, int, int, int, bytes]]]]:
    rows = connection.execute(
        """
        SELECT osm_id, version, valid_from, visible, building, node_references
        FROM way_versions
        ORDER BY osm_id, valid_from, version
        """
    )
    batch: list[list[tuple[int, int, int, int, int, bytes]]] = []
    for _, group in itertools.groupby(rows, key=lambda row: int(row[0])):
        batch.append(list(group))
        if len(batch) >= _WAY_GROUP_BATCH:
            yield batch
            batch = []
    if batch:
        yield batch


def _node_state(
    history: tuple[tuple[int, int, int, int | None, int | None], ...],
    at: int,
) -> tuple[int, int] | None:
    index = bisect_right(history, (at, 2**31, 2, 0, 0)) - 1
    if index < 0:
        return None
    selected = history[index]
    if not selected[2] or selected[3] is None or selected[4] is None:
        return None
    return selected[3], selected[4]


def _way_geometry(
    version: tuple[int, int, int, int, int, bytes],
    node_histories: dict[
        int, tuple[tuple[int, int, int, int | None, int | None], ...]
    ],
    at: int,
) -> Polygon | MultiPolygon | None:
    _, _, _, visible, building, encoded = version
    if not visible or not building:
        return None
    references = _decode_references(encoded)
    if len(references) < 4 or references[0] != references[-1]:
        return None
    integer_coordinates: list[tuple[int, int]] = []
    for node_id in references:
        state = _node_state(node_histories.get(node_id, ()), at)
        if state is None:
            return None
        integer_coordinates.append(state)
    coordinates = [(longitude / 10_000_000, latitude / 10_000_000)
                   for longitude, latitude in integer_coordinates]
    return _polygonal_way(coordinates)


def _store_state(
    connection: sqlite3.Connection,
    *,
    osm_id: int,
    valid_from: int,
    valid_to: int | None,
    geometry: Polygon | MultiPolygon,
    selection_geometry: Polygon | MultiPolygon | None,
) -> bool:
    if selection_geometry is not None and not geometry.intersects(selection_geometry):
        return False
    encoded = to_wkb(geometry, output_dimension=2, byte_order=1)
    connection.execute(
        "INSERT INTO states VALUES (?, ?, ?, ?, ?)",
        (osm_id, valid_from, valid_to, encoded, _spatial_key(geometry)),
    )
    return True


def _materialize_states(
    connection: sqlite3.Connection,
    selection_geometry: Polygon | MultiPolygon | None,
) -> dict[str, int]:
    state_count = 0
    invalid_geometry_event_count = 0
    for groups in _way_group_batches(connection):
        needed = {
            node_id
            for group in groups
            for _, _, _, _, building, encoded in group
            if building
            for node_id in _decode_references(encoded)
        }
        node_histories = _load_node_histories(connection, needed)
        for group in groups:
            osm_id = int(group[0][0])
            events = {int(row[2]) for row in group}
            group_node_ids = {
                node_id
                for _, _, _, _, building, encoded in group
                if building
                for node_id in _decode_references(encoded)
            }
            for node_id in group_node_ids:
                events.update(row[0] for row in node_histories.get(node_id, ()))
            current_version: tuple[int, int, int, int, int, bytes] | None = None
            version_index = -1
            current_geometry: Polygon | MultiPolygon | None = None
            current_wkb: bytes | None = None
            current_start: int | None = None
            for event in sorted(events):
                while (
                    version_index + 1 < len(group)
                    and int(group[version_index + 1][2]) <= event
                ):
                    version_index += 1
                current_version = group[version_index] if version_index >= 0 else None
                geometry = (
                    None
                    if current_version is None
                    else _way_geometry(current_version, node_histories, event)
                )
                if current_version is not None and current_version[4] and geometry is None:
                    invalid_geometry_event_count += 1
                encoded = (
                    None
                    if geometry is None
                    else to_wkb(geometry, output_dimension=2, byte_order=1)
                )
                if encoded == current_wkb:
                    continue
                if current_geometry is not None and current_start is not None:
                    state_count += int(_store_state(
                        connection,
                        osm_id=osm_id,
                        valid_from=current_start,
                        valid_to=event,
                        geometry=current_geometry,
                        selection_geometry=selection_geometry,
                    ))
                current_geometry = geometry
                current_wkb = encoded
                current_start = event if geometry is not None else None
            if current_geometry is not None and current_start is not None:
                state_count += int(_store_state(
                    connection,
                    osm_id=osm_id,
                    valid_from=current_start,
                    valid_to=None,
                    geometry=current_geometry,
                    selection_geometry=selection_geometry,
                ))
        connection.commit()
    return {
        "state_count": state_count,
        "invalid_geometry_event_count": invalid_geometry_event_count,
    }


def _empty_states() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "osm_id": pd.Series(dtype="int64"),
            "valid_from": pd.Series(dtype="datetime64[s, UTC]"),
            "valid_to": pd.Series(dtype="datetime64[s, UTC]"),
        },
        geometry=gpd.GeoSeries([], crs=_CRS),
        crs=_CRS,
    )


def _state_frame(rows: Sequence[tuple[int, int, int | None, bytes]]) -> gpd.GeoDataFrame:
    if not rows:
        return _empty_states()
    frame = pd.DataFrame(rows, columns=["osm_id", "valid_from", "valid_to", "geometry"])
    geometry = gpd.GeoSeries.from_wkb(frame.pop("geometry"), crs=_CRS)
    frame["valid_from"] = pd.to_datetime(frame.valid_from, unit="s", utc=True)
    frame["valid_to"] = pd.to_datetime(frame.valid_to, unit="s", utc=True)
    return gpd.GeoDataFrame(frame, geometry=geometry, crs=_CRS)[_RESULT_COLUMNS]


def _write_parquet(connection: sqlite3.Connection, data_dir: Path) -> list[dict[str, object]]:
    data_dir.mkdir(parents=True)
    cursor = connection.execute(
        """
        SELECT osm_id, valid_from, valid_to, geometry
        FROM states
        ORDER BY spatial_key, osm_id, valid_from
        """
    )
    files: list[dict[str, object]] = []
    file_index = 0
    while True:
        rows = cursor.fetchmany(_ROWS_PER_FILE)
        if not rows and file_index:
            break
        frame = _state_frame(rows)
        path = data_dir / f"part-{file_index:05d}.parquet"
        frame.to_parquet(
            path,
            index=False,
            compression="zstd",
            geometry_encoding="WKB",
            write_covering_bbox=True,
            schema_version="1.1.0",
            row_group_size=_ROW_GROUP_SIZE,
        )
        files.append({
            "path": str(path.relative_to(data_dir.parent)),
            "rows": len(frame),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        })
        file_index += 1
        if not rows:
            break
    return files


def _coverage(
    source_manifest: dict[str, object] | None,
    observed_maximum: int,
) -> tuple[int, str]:
    if source_manifest is not None and source_manifest.get("history_valid_through"):
        parsed = _normalise_timestamp(str(source_manifest["history_valid_through"]))
        valid_through = _unix_seconds(parsed)
        if observed_maximum > valid_through:
            raise ValueError(
                "OSM history contains object timestamps after its declared "
                "history_valid_through"
            )
        return valid_through, "source-manifest"
    if observed_maximum <= 0:
        raise ValueError("OSM history contains no timestamped objects")
    return observed_maximum, "maximum-object-timestamp"


def _validate_intervals(connection: sqlite3.Connection) -> None:
    invalid = int(connection.execute(
        "SELECT COUNT(*) FROM states WHERE valid_to IS NOT NULL AND valid_to <= valid_from"
    ).fetchone()[0])
    if invalid:
        raise RuntimeError(f"materialized history contains {invalid} invalid intervals")
    overlapping = int(connection.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT valid_from,
                   LAG(valid_to) OVER (
                       PARTITION BY osm_id ORDER BY valid_from
                   ) AS previous_to,
                   ROW_NUMBER() OVER (
                       PARTITION BY osm_id ORDER BY valid_from
                   ) AS interval_number
            FROM states
        ) WHERE interval_number > 1
              AND (previous_to IS NULL OR previous_to > valid_from)
        """
    ).fetchone()[0])
    if overlapping:
        raise RuntimeError(f"materialized history contains {overlapping} overlapping intervals")


def build_building_history(
    source_history_path: str | Path,
    output_path: str | Path,
    *,
    geometry: BaseGeometry | None = None,
) -> Path:
    """Translate building-way history into an immutable GeoParquet dataset.

    Args:
        source_history_path: Reference-complete local OSM history PBF or XML.
        output_path: New directory in which to publish the immutable dataset.
        geometry: Optional WGS84 polygonal selection. States are retained when
            their full footprint intersects it; footprints are not clipped.

    Returns:
        The resolved output directory path.

    Building-tagged relations are deliberately omitted by schema 1 and counted
    in ``manifest.json``. Temporary storage follows Python's standard
    ``TMPDIR`` selection. The destination must not already exist.
    """
    source = Path(source_history_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"OSM history does not exist: {source}")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    selection = None if geometry is None else _normalise_geometry(geometry)
    output.parent.mkdir(parents=True, exist_ok=True)
    source_manifest, source_manifest_path = _source_manifest(source)

    temporary_output = output.parent / f".{output.name}.part-{uuid.uuid4().hex}"
    temporary_output.mkdir()
    try:
        with tempfile.TemporaryDirectory(prefix="ssd-rs-osm-history-") as temporary_name:
            database_path = Path(temporary_name) / "history.sqlite"
            connection = _connect(database_path)
            try:
                way_statistics = _index_way_histories(source, connection)
                node_statistics = _index_node_histories(source, connection)
                state_statistics = _materialize_states(connection, selection)
                _validate_intervals(connection)
                files = _write_parquet(connection, temporary_output / "data")
            finally:
                connection.close()

        observed_maximum = max(
            int(way_statistics["maximum_object_timestamp"]),
            int(node_statistics["maximum_node_timestamp"]),
        )
        valid_through, coverage_source = _coverage(source_manifest, observed_maximum)
        manifest = {
            "schema_version": _SCHEMA_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
            "source_history": str(source),
            "source_history_size": source.stat().st_size,
            "source_manifest": (
                str(source_manifest_path) if source_manifest is not None else None
            ),
            "history_valid_through": _utc_text(valid_through),
            "history_coverage_source": coverage_source,
            "crs": _CRS,
            "geometry_selection_wkb_hex": (
                None if selection is None else to_wkb(selection).hex()
            ),
            "semantics": {
                "supported_objects": "closed building ways",
                "unsupported_objects": "building nodes and relations",
                "interval": "valid_from inclusive, valid_to exclusive",
                "state_boundary": "normalized polygon geometry or building presence",
                "spatial_query": "GeoParquet bbox covering then exact intersection",
            },
            "statistics": {
                **way_statistics,
                **node_statistics,
                **state_statistics,
            },
            "files": files,
        }
        manifest_path = temporary_output / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary_output.replace(output)
    except BaseException:
        shutil.rmtree(temporary_output, ignore_errors=True)
        raise
    return output


def read_buildings(
    building_history_path: str | Path,
    geometry: BaseGeometry,
    *,
    at: str | datetime,
) -> gpd.GeoDataFrame:
    """Return full building footprints valid at one instant.

    Args:
        building_history_path: Materialized dataset directory.
        geometry: WGS84 polygonal query geometry. Returned footprints intersect
            it and are not clipped.
        at: UTC snapshot date or timestamp. Naive values are interpreted as UTC.

    Returns:
        WGS84 building polygons whose half-open validity interval contains
        ``at`` and whose geometry intersects ``geometry``.
    """
    root = Path(building_history_path).expanduser().resolve()
    manifest_path = root / "manifest.json"
    data_path = root / "data"
    if not manifest_path.is_file() or not data_path.is_dir():
        raise FileNotFoundError(f"building history dataset is incomplete: {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError(
            f"unsupported building history schema {manifest.get('schema_version')!r}"
        )
    query = _normalise_geometry(geometry)
    requested = _normalise_timestamp(at)
    valid_through = _normalise_timestamp(str(manifest["history_valid_through"]))
    if requested > valid_through:
        raise ValueError(
            f"requested snapshot {requested.isoformat()} exceeds history coverage "
            f"{valid_through.isoformat()}"
        )
    frame = gpd.read_parquet(
        data_path,
        bbox=query.bounds,
        filters=[("valid_from", "<=", requested)],
    )
    if frame.empty:
        return _empty_states()
    active = frame.valid_to.isna() | frame.valid_to.gt(pd.Timestamp(requested))
    result = frame.loc[active & frame.geometry.intersects(query)].copy()
    result = result.sort_values("osm_id").reset_index(drop=True)
    return result[_RESULT_COLUMNS]


__all__ = ["build_building_history", "read_buildings"]
