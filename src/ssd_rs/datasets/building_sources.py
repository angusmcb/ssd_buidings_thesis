"""CSV-controlled building-label sources and area exclusions.

One source row pins one OSM snapshot and one Esri Wayback release. HOT
projects expand to their validated task polygons; polygon sources load one or
more areas from a repository-tracked GeoJSON file. Downstream code consumes
the same resolved project/task tables for both source kinds.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import pandas as pd

SOURCE_COLUMNS = (
    "source_id",
    "source_kind",
    "hot_project_id",
    "polygon_path",
    "osm_snapshot_at",
    "esri_release_id",
    "zoom",
    "country",
    "split",
    "estimated",
    "notes",
)
EXCLUSION_COLUMNS = (
    "source_id",
    "area_id",
    "reason",
    "reviewed_on",
    "notes",
)
SOURCE_KINDS = frozenset({"hot", "polygon"})
SPLITS = frozenset({"train", "validation", "test"})


@dataclass(frozen=True)
class SourceTable:
    path: Path
    sha256: str
    rows: pd.DataFrame


@dataclass(frozen=True)
class ExclusionTable:
    path: Path
    sha256: str
    rows: pd.DataFrame


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _read_csv(
    path: Path,
    columns: tuple[str, ...],
    *,
    allow_empty: bool = False,
) -> tuple[bytes, pd.DataFrame]:
    path = Path(path)
    payload = path.read_bytes()
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(columns) - set(frame.columns)
    extra = set(frame.columns) - set(columns)
    if missing or extra:
        raise ValueError(
            f"{path} columns differ from the required schema; "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    if frame.empty and not allow_empty:
        raise ValueError(f"{path} must contain at least one row")
    return payload, frame.loc[:, columns].copy()


def _boolean(value: str, *, field: str) -> bool:
    token = str(value).strip().lower()
    if token not in {"true", "false"}:
        raise ValueError(f"{field} must be true or false, not {value!r}")
    return token == "true"


def _utc(value: str, *, field: str) -> pd.Timestamp:
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be an ISO timestamp") from error
    if stamp.tzinfo is None:
        raise ValueError(f"{field} must include an explicit UTC offset")
    return stamp.tz_convert("UTC").floor("s")


def load_sources(path: Path) -> SourceTable:
    """Load and validate the Git-tracked source spreadsheet."""
    payload, rows = _read_csv(path, SOURCE_COLUMNS)
    for column in ("source_id", "source_kind", "osm_snapshot_at", "esri_release_id"):
        if rows[column].str.strip().eq("").any():
            raise ValueError(f"source CSV has an empty {column}")
    if rows.source_id.duplicated().any():
        duplicate = sorted(rows.loc[rows.source_id.duplicated(False), "source_id"])
        raise ValueError(f"source CSV has duplicate source IDs: {duplicate}")
    unsupported = set(rows.source_kind) - SOURCE_KINDS
    if unsupported:
        raise ValueError(f"unsupported source kinds: {sorted(unsupported)}")
    unsupported = set(rows.split) - SPLITS
    if unsupported:
        raise ValueError(f"unsupported dataset splits: {sorted(unsupported)}")

    rows["osm_snapshot_at"] = [
        _utc(value, field=f"{source_id}.osm_snapshot_at")
        for source_id, value in rows[["source_id", "osm_snapshot_at"]].itertuples(index=False)
    ]
    rows["zoom"] = pd.to_numeric(rows.zoom, errors="raise").astype("int64")
    if (~rows.zoom.between(0, 23)).any():
        raise ValueError("source zoom must lie between 0 and 23")
    rows["estimated"] = [
        _boolean(value, field=f"{source_id}.estimated")
        for source_id, value in rows[["source_id", "estimated"]].itertuples(index=False)
    ]
    for row in rows.itertuples(index=False):
        if not str(row.esri_release_id).startswith("WB_"):
            raise ValueError(f"{row.source_id} has invalid Esri release ID {row.esri_release_id!r}")
        if row.source_kind == "hot":
            if not str(row.hot_project_id).strip() or str(row.polygon_path).strip():
                raise ValueError(
                    f"HOT source {row.source_id} requires hot_project_id and no polygon_path"
                )
        elif str(row.hot_project_id).strip() or not str(row.polygon_path).strip():
            raise ValueError(
                f"polygon source {row.source_id} requires polygon_path and no hot_project_id"
            )
    rows["hot_project_id"] = pd.to_numeric(
        rows.hot_project_id.replace("", pd.NA), errors="raise"
    ).astype("Int64")
    return SourceTable(Path(path), _sha256(payload), rows)


def load_exclusions(path: Path) -> ExclusionTable:
    """Load simple source/area exclusions from a second CSV."""
    payload, rows = _read_csv(path, EXCLUSION_COLUMNS, allow_empty=True)
    if rows.empty:
        return ExclusionTable(Path(path), _sha256(payload), rows)
    for column in ("source_id", "area_id", "reason", "reviewed_on"):
        if rows[column].str.strip().eq("").any():
            raise ValueError(f"exclusion CSV has an empty {column}")
    duplicate = rows.duplicated(["source_id", "area_id"], keep=False)
    if duplicate.any():
        keys = rows.loc[duplicate, ["source_id", "area_id"]].agg("/".join, axis=1)
        raise ValueError(f"duplicate source/area exclusions: {sorted(keys)}")
    rows["reviewed_on"] = pd.to_datetime(
        rows.reviewed_on, format="%Y-%m-%d", errors="raise"
    ).dt.date.astype(str)
    return ExclusionTable(Path(path), _sha256(payload), rows)


def _synthetic_project_id(source_id: str) -> int:
    # Keep polygon sources away from real HOT IDs while retaining the int field
    # required by the current materializer. source_id remains authoritative.
    digest = hashlib.sha256(source_id.encode("utf-8")).digest()
    return 1_500_000_000 + int.from_bytes(digest[:4], "big") % 500_000_000


def _polygon_areas(source, config_dir: Path) -> gpd.GeoDataFrame:
    path = (config_dir / str(source.polygon_path)).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"polygon source does not exist: {path}")
    areas = gpd.read_file(path).to_crs(4326)
    if areas.empty or areas.geometry.isna().any() or areas.geometry.is_empty.any():
        raise ValueError(f"polygon source has empty geometry: {path}")
    if not areas.geometry.is_valid.all():
        raise ValueError(f"polygon source has invalid geometry: {path}")
    if "area_id" not in areas:
        if len(areas) != 1:
            raise ValueError(f"multi-feature polygon source requires area_id properties: {path}")
        areas["area_id"] = str(source.source_id)
    areas["area_id"] = areas.area_id.astype(str)
    if areas.area_id.str.strip().eq("").any() or areas.area_id.duplicated().any():
        raise ValueError(f"polygon area IDs must be non-empty and unique: {path}")
    return areas[["area_id", "geometry"]].copy()


def resolve_sources(
    sources: SourceTable,
    exclusions: ExclusionTable,
    *,
    hot_projects: gpd.GeoDataFrame,
    hot_tasks: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    """Resolve CSV rows into project and task/area tables.

    Every retained area in one source receives the source's single configured
    OSM timestamp and Esri release. Exclusions are applied before project
    coverage is dissolved.
    """
    projects = hot_projects.to_crs(4326).copy()
    tasks = hot_tasks.to_crs(4326).copy()
    if "task_status" in tasks:
        tasks = tasks.loc[tasks.task_status.astype(str).eq("VALIDATED")].copy()
    required_projects = {"project_id", "geometry"}
    required_tasks = {"project_id", "task_id", "geometry"}
    if missing := required_projects - set(projects.columns):
        raise ValueError(f"HOT projects lack columns: {sorted(missing)}")
    if missing := required_tasks - set(tasks.columns):
        raise ValueError(f"HOT tasks lack columns: {sorted(missing)}")

    unknown_exclusions = set(exclusions.rows.source_id) - set(sources.rows.source_id)
    if unknown_exclusions:
        raise ValueError(f"exclusions reference unknown source IDs: {sorted(unknown_exclusions)}")

    resolved_projects: list[gpd.GeoDataFrame] = []
    resolved_tasks: list[gpd.GeoDataFrame] = []
    audit_rows: list[dict[str, object]] = []
    used_project_ids: set[int] = set()
    config_dir = sources.path.parent

    for source in sources.rows.itertuples(index=False):
        if source.source_kind == "hot":
            project_id = int(source.hot_project_id)
            project = projects.loc[projects.project_id.astype(int).eq(project_id)].copy()
            area = tasks.loc[tasks.project_id.astype(int).eq(project_id)].copy()
            if project.empty or area.empty:
                raise ValueError(
                    f"HOT source {source.source_id} is absent or has no validated tasks"
                )
            area["area_id"] = area.task_id.astype(int).astype(str)
        else:
            project_id = _synthetic_project_id(str(source.source_id))
            area = _polygon_areas(source, config_dir)
            area["project_id"] = project_id
            area["task_id"] = range(1, len(area) + 1)
            area["task_status"] = "VALIDATED"
            project = gpd.GeoDataFrame(
                {
                    "project_id": [project_id],
                    "project_name": [str(source.source_id)],
                    "country": [str(source.country)],
                    "has_buildings": [True],
                    "geometry": [area.geometry.union_all()],
                },
                geometry="geometry",
                crs=4326,
            )
        if project_id in used_project_ids:
            raise ValueError(f"resolved numeric project ID collision: {project_id}")
        used_project_ids.add(project_id)

        scoped = exclusions.rows.loc[exclusions.rows.source_id.eq(str(source.source_id))]
        available = set(area.area_id.astype(str))
        requested = set(scoped.area_id.astype(str))
        if missing := requested - available:
            raise ValueError(
                f"source {source.source_id} exclusions do not match areas: {sorted(missing)}"
            )
        for exclusion in scoped.itertuples(index=False):
            audit_rows.append(
                {
                    "source_id": str(source.source_id),
                    "area_id": str(exclusion.area_id),
                    "reason": str(exclusion.reason),
                    "reviewed_on": str(exclusion.reviewed_on),
                    "notes": str(exclusion.notes),
                    "source_sha256": sources.sha256,
                    "exclusion_sha256": exclusions.sha256,
                }
            )
        area = area.loc[~area.area_id.astype(str).isin(requested)].copy()
        if area.empty:
            raise ValueError(f"exclusions removed every area from {source.source_id}")

        snapshot = pd.Timestamp(source.osm_snapshot_at)
        area["source_id"] = str(source.source_id)
        area["source_kind"] = str(source.source_kind)
        area["country"] = str(source.country)
        area["split"] = str(source.split)
        area["estimated_source"] = bool(source.estimated)
        area["source_notes"] = str(source.notes)
        area["source_csv_sha256"] = sources.sha256
        area["source_exclusion_csv_sha256"] = exclusions.sha256
        area["osm_snapshot_at"] = snapshot
        area["label_snapshot_at"] = snapshot
        area["snapshot_date"] = snapshot
        area["label_snapshot_policy"] = "configured-project-snapshot"
        area["label_snapshot_audit_status"] = "configured-csv"
        area["label_snapshot_review_required"] = False
        area["label_snapshot_review_decision"] = ""
        area["label_snapshot_review_notes"] = str(source.notes)
        area["imagery"] = "EsriWorldImagery"
        area["configured_esri_release_id"] = str(source.esri_release_id)
        area["release_id"] = str(source.esri_release_id)
        area["imagery_zoom"] = int(source.zoom)
        if "mapping_start" not in area:
            area["mapping_start"] = snapshot
        if "validation_end" not in area:
            area["validation_end"] = snapshot
        if "validation_snapshot_at" not in area:
            area["validation_snapshot_at"] = snapshot
        area["area_id"] = [f"{source.source_id}-area-{value}" for value in area.area_id.astype(str)]

        project = project.iloc[[0]].copy()
        project["source_id"] = str(source.source_id)
        project["source_kind"] = str(source.source_kind)
        project["configured_osm_snapshot_at"] = snapshot
        project["configured_esri_release_id"] = str(source.esri_release_id)
        project["imagery_zoom"] = int(source.zoom)
        project["split"] = str(source.split)
        project["estimated_source"] = bool(source.estimated)
        project["source_notes"] = str(source.notes)
        project["source_csv_sha256"] = sources.sha256
        project["source_exclusion_csv_sha256"] = exclusions.sha256
        project["geometry"] = area.geometry.union_all()
        resolved_projects.append(project)
        resolved_tasks.append(area)

    project_frame = gpd.GeoDataFrame(
        pd.concat(resolved_projects, ignore_index=True), geometry="geometry", crs=4326
    )
    task_frame = gpd.GeoDataFrame(
        pd.concat(resolved_tasks, ignore_index=True), geometry="geometry", crs=4326
    )
    audit = pd.DataFrame(
        audit_rows,
        columns=(
            "source_id",
            "area_id",
            "reason",
            "reviewed_on",
            "notes",
            "source_sha256",
            "exclusion_sha256",
        ),
    )
    task_frame.attrs["source_sha256"] = sources.sha256
    task_frame.attrs["exclusion_sha256"] = exclusions.sha256
    return project_frame, task_frame, audit


def write_resolution_manifest(
    path: Path,
    *,
    sources: SourceTable,
    exclusions: ExclusionTable,
    projects: gpd.GeoDataFrame,
    tasks: gpd.GeoDataFrame,
) -> None:
    value = {
        "schema_version": 1,
        "source_csv": str(sources.path),
        "source_csv_sha256": sources.sha256,
        "exclusion_csv": str(exclusions.path),
        "exclusion_csv_sha256": exclusions.sha256,
        "source_ids": sorted(projects.source_id.astype(str)),
        "source_count": int(projects.source_id.nunique()),
        "area_count": len(tasks),
        "excluded_area_count": len(exclusions.rows),
        "project_15802_included": bool(projects.project_id.astype(int).eq(15802).any()),
    }
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


__all__ = [
    "EXCLUSION_COLUMNS",
    "SOURCE_COLUMNS",
    "ExclusionTable",
    "SourceTable",
    "load_exclusions",
    "load_sources",
    "resolve_sources",
    "write_resolution_manifest",
]
