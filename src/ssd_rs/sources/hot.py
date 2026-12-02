"""HOT Tasking Manager API.

This module only knows about HOT projects and tasks. OSM snapshots live in
``ssd_rs.sources.osm`` and Esri imagery metadata lives in
``ssd_rs.sources.esri_ge_imagery``.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator
from datetime import timedelta
from typing import Any, Literal

import geopandas as gpd
import pandas as pd
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from ssd_rs.cache import Cache, default_cache

API_ROOT = "https://tasking-manager-tm4-production-api.hotosm.org/api/v2"
AOI = gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry
ImageryDateMethod = Literal["declared", "esri-wayback"]
MONTHS = {
    month: index + 1
    for index, month in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun",
         "jul", "aug", "sep", "oct", "nov", "dec"]
    )
}


def _cache(cache: Cache | None) -> Cache:
    return cache if cache is not None else default_cache()


def _request_json(url: str, timeout: int = 300) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={"Accept-Language": "en", "User-Agent": "ssd-rs/0.1"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _get(
    path: str,
    *,
    cache: Cache | None = None,
    max_age: timedelta | None = timedelta(days=1),
    refresh: bool = False,
) -> dict[str, Any]:
    store = _cache(cache)
    url = f"{API_ROOT}{path}"
    key = store.key({"url": url})
    return store.get_json(
        "hot",
        key,
        lambda: _request_json(url),
        # Offline mode means use the available snapshot regardless of age;
        # otherwise a present but stale cache behaves like an inexplicable
        # miss that cannot be refreshed.
        max_age=None if store.offline else max_age,
        refresh=refresh,
    )


def parse_imagery_date(imagery: str | None) -> str | None:
    """Parse an acquisition date embedded in a HOT imagery description.

    Args:
        imagery: Free-text HOT imagery label or description.

    Returns:
        ISO ``YYYY-MM-DD`` date when a day-month-year token is present;
        otherwise ``None``.
    """
    match = re.search(r"(\d{1,2})\s*([A-Za-z]{3,9})[,\s]*(\d{4})", imagery or "")
    if not match or match.group(2)[:3].lower() not in MONTHS:
        return None
    month = MONTHS[match.group(2)[:3].lower()]
    return f"{match.group(3)}-{month:02d}-{int(match.group(1)):02d}"


def imagery_date_method(imagery: str | None) -> ImageryDateMethod | None:
    """Return how an imagery acquisition date can be resolved.

    ``declared`` means the HOT imagery description embeds a literal date.
    ``esri-wayback`` means task-level capture metadata can be resolved later
    through :mod:`ssd_rs.sources.esri_ge_imagery`. Other provider labels are not assumed
    datable without separate provenance.

    Args:
        imagery: Free-text HOT imagery label or description.

    Returns:
        ``"declared"`` for a literal embedded date, ``"esri-wayback"`` for
        supported Esri labels, or ``None`` when no method is known.
    """
    if parse_imagery_date(imagery) is not None:
        return "declared"
    if str(imagery or "").strip().startswith("EsriWorldImagery"):
        return "esri-wayback"
    return None


def parse_id_editor_offset(extra_id_params: str | None) -> tuple[float, float] | None:
    """Parse HOT's project-wide iD background offset in metres.

    iD defines the ``offset`` URL parameter as ``east,north`` in metres. HOT
    stores editor URL parameters in ``extraIdParams``, commonly alongside
    unrelated parameters such as ``presets=building``.

    A malformed declaration raises instead of being silently ignored because
    that could misregister source imagery and labels.

    Args:
        extra_id_params: Editor URL query parameters, with or without a
            leading question mark.

    Returns:
        East and north offsets in metres, or ``None`` when not declared.

    Raises:
        ValueError: If a declared offset is repeated, malformed, non-numeric,
            or non-finite.
    """
    if not extra_id_params:
        return None
    parameters = urllib.parse.parse_qs(
        str(extra_id_params).lstrip("?#"),
        keep_blank_values=True,
    )
    values = parameters.get("offset")
    if values is None:
        return None
    if len(values) != 1:
        raise ValueError("HOT extraIdParams contains repeated offset parameters")
    parts = [part.strip() for part in values[0].split(",")]
    if len(parts) != 2:
        raise ValueError("HOT iD offset must be formatted as east,north")
    try:
        offset = (float(parts[0]), float(parts[1]))
    except ValueError as error:
        raise ValueError("HOT iD offset coordinates must be numeric") from error
    if not all(math.isfinite(value) for value in offset):
        raise ValueError("HOT iD offset coordinates must be finite")
    return offset


def project_editor_metadata(detail: dict[str, Any]) -> dict[str, object]:
    """Normalize project prose and declared editor imagery alignment.

    Args:
        detail: Unabbreviated HOT project API document.

    Returns:
        Project introduction/instruction fields, parsed east/north imagery
        offsets, their sources, and a manual-review status.
    """
    project_info = detail.get("projectInfo", {})
    introduction = project_info.get("description")
    instructions = project_info.get("instructions")
    per_task_instructions = project_info.get("perTaskInstructions")
    extra_id_params = detail.get("extraIdParams")
    offset = parse_id_editor_offset(extra_id_params)
    prose = "\n".join(
        str(value or "")
        for value in (introduction, instructions, per_task_instructions)
    )
    offset_mentioned = re.search(r"\boffset\b", prose, flags=re.IGNORECASE)
    prose_offsets = {
        (float(match.group(1)), float(match.group(2)))
        for match in re.finditer(
            r"\boffset(?:\s+of|\s*[:=])?\s*"
            r"([-+]?\d+(?:\.\d+)?)\s*,\s*"
            r"([-+]?\d+(?:\.\d+)?)",
            prose,
            flags=re.IGNORECASE,
        )
    }
    prose_offset = next(iter(prose_offsets)) if len(prose_offsets) == 1 else None
    if offset is not None and prose_offsets == {offset}:
        offset_review_status = "declared-text-match-unverified"
    elif offset is not None and prose_offsets and prose_offsets != {offset}:
        offset_review_status = "manual-review-conflict"
    elif offset is not None:
        offset_review_status = "declared-unverified"
    elif offset_mentioned:
        offset_review_status = "manual-review-text-only"
    else:
        offset_review_status = "not-declared"
    return {
        "introduction": introduction,
        "instructions": instructions,
        "per_task_instructions": per_task_instructions,
        "short_description": project_info.get("shortDescription"),
        "content_locale": project_info.get("locale"),
        "extra_id_params": extra_id_params,
        "imagery_offset_east_m": offset[0] if offset is not None else None,
        "imagery_offset_north_m": offset[1] if offset is not None else None,
        "instruction_offset_east_m": (
            prose_offset[0] if prose_offset is not None else None
        ),
        "instruction_offset_north_m": (
            prose_offset[1] if prose_offset is not None else None
        ),
        "imagery_offset_source": (
            "hot-extra-id-params" if offset is not None else None
        ),
        "imagery_offset_scope": (
            "project-editor-background" if offset is not None else None
        ),
        "imagery_offset_review_status": offset_review_status,
    }


def project_current_status(detail: dict[str, Any]) -> dict[str, object]:
    """Return explicitly live HOT task-status totals from a project document.

    These fields describe HOT when the API response was fetched.  They must
    not be confused with the subset of tasks present in a frozen historical
    OSM snapshot artifact.

    Args:
        detail: Unabbreviated HOT project API document.

    Returns:
        Live task totals, fractions, and the project's last-update timestamp.
    """
    features = detail.get("tasks", {}).get("features", [])
    statuses = [
        str(feature.get("properties", {}).get("taskStatus", "UNKNOWN"))
        for feature in features
    ]
    task_count = len(features)
    validated = statuses.count("VALIDATED")
    return {
        "hot_current_task_count": task_count,
        "hot_current_validated_task_count": validated,
        "hot_current_has_validated_tasks": validated > 0,
        "hot_current_validated_fraction": (
            validated / task_count if task_count else 0.0
        ),
        "hot_current_mapped_task_count": statuses.count("MAPPED"),
        "hot_current_bad_imagery_task_count": statuses.count("BADIMAGERY"),
        "hot_current_unmapped_task_count": statuses.count("READY"),
        "hot_current_last_updated": detail.get("lastUpdated"),
    }


def get_project(
    project_id: int,
    *,
    cache: Cache | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Fetch one unabbreviated HOT project.

    Args:
        project_id: HOT Tasking Manager project identifier.
        cache: Shared source cache.
        refresh: Ignore a fresh cached response when true.

    Returns:
        Decoded HOT project document, including task features when available.
    """
    return _get(
        f"/projects/{int(project_id)}/?as_file=false&abbreviated=false",
        cache=cache,
        refresh=refresh,
    )


def get_activity_window(
    project_id: int,
    *,
    cache: Cache | None = None,
    refresh: bool = False,
) -> tuple[str, str, str] | None:
    """Find the observed mapping and validation activity window.

    Args:
        project_id: HOT Tasking Manager project identifier.
        cache: Shared source cache.
        refresh: Ignore a fresh cached response when true.

    Returns:
        ``(first_mapping, last_mapping, last_validation)`` ISO dates, or
        ``None`` when the project has no mapped and validated activity.
    """
    payload = _get(
        f"/projects/{int(project_id)}/contributions/queries/day/",
        cache=cache,
        refresh=refresh,
    )
    statistics = payload["stats"]
    mapped = [row["date"] for row in statistics if row["mapped"] > 0]
    validated = [row["date"] for row in statistics if row["validated"] > 0]
    if not mapped or not validated:
        return None
    return min(mapped), max(mapped), max(validated)


def get_latest_task_activity(
    project_id: int,
    *,
    cache: Cache | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return the latest exact status transition for every task in a project.

    HOT's project contribution endpoint aggregates activity by calendar day.
    The ``activities/latest`` endpoint instead returns one current status row
    per task with the underlying UTC ``actionDate`` timestamp.

    Args:
        project_id: HOT Tasking Manager project identifier.
        cache: Shared source cache.
        refresh: Ignore a fresh cached response when true.

    Returns:
        A table with ``project_id``, ``task_id``, ``task_status``,
        ``action_date`` and ``action_by``. ``action_date`` is UTC.
    """
    payload = _get(
        f"/projects/{int(project_id)}/activities/latest/",
        cache=cache,
        refresh=refresh,
    )
    rows = payload.get("activity") or []
    result = pd.DataFrame.from_records(rows).rename(columns={
        "taskId": "task_id",
        "taskStatus": "task_status",
        "actionDate": "action_date",
        "actionBy": "action_by",
    })
    if result.empty:
        return pd.DataFrame({
            "project_id": pd.Series(dtype="int64"),
            "task_id": pd.Series(dtype="int64"),
            "task_status": pd.Series(dtype="string"),
            "action_date": pd.Series(dtype="datetime64[ns, UTC]"),
            "action_by": pd.Series(dtype="string"),
        })
    required = {"task_id", "task_status", "action_date", "action_by"}
    missing = required.difference(result.columns)
    if missing:
        raise ValueError(
            f"HOT latest task activity lacks columns: {sorted(missing)}"
        )
    result.insert(0, "project_id", int(project_id))
    result["task_id"] = result.task_id.astype("int64")
    result["task_status"] = result.task_status.astype("string")
    result["action_date"] = pd.to_datetime(result.action_date, utc=True)
    result["action_by"] = result.action_by.astype("string")
    return result[[
        "project_id", "task_id", "task_status", "action_date", "action_by"
    ]]


def _project_pages(
    country: str,
    *,
    cache: Cache | None = None,
    refresh: bool = False,
) -> Iterator[dict[str, Any]]:
    page = 1
    while True:
        query = urllib.parse.urlencode({
            "country": country,
            "projectStatuses": "PUBLISHED,ARCHIVED",
            "omitMapResults": "true",
            "page": page,
        })
        payload = _get(f"/projects/?{query}", cache=cache, refresh=refresh)
        yield from payload["results"]
        if not payload["pagination"]["hasNext"]:
            return
        page += 1
        time.sleep(0.15)


def search_projects(
    *,
    country: str,
    aoi: AOI | None = None,
    activity_start: str | None = None,
    activity_end: str | None = None,
    has_declared_imagery_date: bool | None = None,
    has_resolvable_imagery_date: bool | None = None,
    mapping_type: str | None = "BUILDINGS",
    cache: Cache | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Search HOT projects with explicit spatial, activity, and date filters.

    ``has_declared_imagery_date`` means a date is written in the project's
    imagery string. ``has_resolvable_imagery_date`` additionally treats Esri
    World Imagery as resolvable through task-level Wayback metadata. The two
    filters are mutually exclusive to keep their meaning explicit.

    Args:
        country: HOT country search term.
        aoi: Optional geometry used to require spatial intersection with at
            least one project task.
        activity_start: Optional inclusive lower activity bound.
        activity_end: Optional inclusive upper activity bound.
        has_declared_imagery_date: Require or exclude literal imagery dates.
        has_resolvable_imagery_date: Require or exclude dates resolvable either
            literally or through a supported imagery provider.
        mapping_type: Required HOT mapping type, or ``None`` for any type.
        cache: Shared source cache.
        refresh: Ignore fresh cached HOT responses when true.

    Returns:
        One row per matching project with imagery-date method and activity
        window fields.

    Raises:
        ValueError: If both imagery-date filters are specified.
    """
    if (
        has_declared_imagery_date is not None
        and has_resolvable_imagery_date is not None
    ):
        raise ValueError(
            "choose either has_declared_imagery_date or "
            "has_resolvable_imagery_date"
        )
    rows = []
    aoi_geometry = None
    if aoi is not None:
        if isinstance(aoi, gpd.GeoDataFrame):
            aoi_geometry = aoi.to_crs(4326).geometry.union_all()
        elif isinstance(aoi, gpd.GeoSeries):
            aoi_geometry = aoi.to_crs(4326).union_all()
        else:
            aoi_geometry = aoi

    for summary in _project_pages(country, cache=cache, refresh=refresh):
        project_id = int(summary["projectId"])
        detail = get_project(project_id, cache=cache, refresh=refresh)
        if detail.get("database") not in (None, "OSM"):
            continue
        mapping_types = detail.get("mappingTypes") or []
        if mapping_type and mapping_types and mapping_type not in mapping_types:
            continue
        if aoi_geometry is not None:
            task_geometries = [
                shape(feature["geometry"])
                for feature in detail.get("tasks", {}).get("features", [])
            ]
            if not any(geometry.intersects(aoi_geometry) for geometry in task_geometries):
                continue
        window = get_activity_window(project_id, cache=cache, refresh=refresh)
        if window is None:
            continue
        mapping_start, mapping_end, validation_end = window
        if activity_start and validation_end < activity_start:
            continue
        if activity_end and mapping_start > activity_end:
            continue
        declared_date = parse_imagery_date(detail.get("imagery"))
        date_method = imagery_date_method(detail.get("imagery"))
        if has_declared_imagery_date is True and declared_date is None:
            continue
        if has_declared_imagery_date is False and declared_date is not None:
            continue
        if has_resolvable_imagery_date is True and date_method is None:
            continue
        if has_resolvable_imagery_date is False and date_method is not None:
            continue
        rows.append({
            "project_id": project_id,
            "name": detail.get("projectInfo", {}).get("name"),
            "imagery": detail.get("imagery"),
            "declared_imagery_date": declared_date,
            "imagery_date_method": date_method,
            "imagery_date_resolvable": date_method is not None,
            "mapping_start": mapping_start,
            "mapping_end": mapping_end,
            "validation_end": validation_end,
            "mapping_types": mapping_types,
        })
    return pd.DataFrame(rows)


def get_tasks(
    project_id: int,
    *,
    statuses: set[str] | None = None,
    aoi: AOI | None = None,
    cache: Cache | None = None,
    refresh: bool = False,
) -> gpd.GeoDataFrame:
    """Fetch and filter task polygons for one HOT project.

    Args:
        project_id: HOT Tasking Manager project identifier.
        statuses: Optional accepted task statuses, for example
            ``{"VALIDATED"}``.
        aoi: Optional geometry used to retain intersecting tasks.
        cache: Shared source cache.
        refresh: Ignore a fresh cached project response when true.

    Returns:
        WGS84 task polygons with normalized ``task_id``, ``task_status``, and
        ``project_id`` columns.
    """
    detail = get_project(project_id, cache=cache, refresh=refresh)
    features = detail.get("tasks", {}).get("features", [])
    frame = gpd.GeoDataFrame.from_features(features, crs=4326)
    if frame.empty:
        return frame
    frame = frame.rename(columns={"taskId": "task_id", "taskStatus": "task_status"})
    frame["project_id"] = int(project_id)
    if statuses is not None:
        frame = frame[frame.task_status.isin(statuses)]
    if aoi is not None:
        if isinstance(aoi, gpd.GeoDataFrame):
            geometry = aoi.to_crs(4326).geometry.union_all()
        elif isinstance(aoi, gpd.GeoSeries):
            geometry = aoi.to_crs(4326).union_all()
        else:
            geometry = aoi
        frame = frame[frame.intersects(geometry)]
    return frame.reset_index(drop=True)


__all__ = [
    "get_activity_window",
    "get_latest_task_activity",
    "get_project",
    "get_tasks",
    "imagery_date_method",
    "parse_id_editor_offset",
    "parse_imagery_date",
    "project_editor_metadata",
    "project_current_status",
    "search_projects",
]
