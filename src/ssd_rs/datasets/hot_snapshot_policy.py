"""Select reproducible OSM label snapshots for validated HOT projects.

The exact task-validation transition remains immutable provenance.  This
module compares project-wide building snapshots after the final validation and
classifies a later project-final snapshot only when a substantial, spatially
broad change is followed by a quiet period.  It contains no acquisition code;
callers reconstruct the requested snapshots from the local OSM history PBF.
"""

from __future__ import annotations

from collections.abc import Mapping

import geopandas as gpd
import pandas as pd

CHECKPOINT_DAYS = (1, 2, 3, 7, 14, 30)
REVIEW_DECISIONS = {
    "use-validation",
    "approve-auto-finalization",
    "override",
    "exclude",
}


def utc_timestamp(value) -> pd.Timestamp:
    """Return a second-precision UTC timestamp."""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.floor("s")


def validation_snapshot_column(tasks: gpd.GeoDataFrame) -> str:
    """Return the immutable validation-snapshot column in ``tasks``."""
    if "validation_snapshot_at" in tasks:
        return "validation_snapshot_at"
    if "osm_snapshot_at" in tasks:
        return "osm_snapshot_at"
    raise ValueError("HOT tasks require validation_snapshot_at or osm_snapshot_at")


def project_audit_timestamps(
    tasks: gpd.GeoDataFrame,
    *,
    project_last_updated=None,
    checkpoint_days: tuple[int, ...] = CHECKPOINT_DAYS,
    history_valid_through=None,
) -> list[pd.Timestamp]:
    """Return unique snapshots needed for one post-validation audit."""
    source = validation_snapshot_column(tasks)
    validation = max(utc_timestamp(value) for value in tasks[source])
    requested = [validation]
    requested.extend(validation + pd.Timedelta(days=int(day)) for day in checkpoint_days)
    if project_last_updated is not None and not pd.isna(project_last_updated):
        updated = utc_timestamp(project_last_updated)
        if validation <= updated <= validation + pd.Timedelta(days=14):
            requested.append(updated)
    if history_valid_through is not None:
        limit = utc_timestamp(history_valid_through)
        requested = [stamp for stamp in requested if stamp <= limit]
    return sorted(set(requested))


def _rows_by_identity(frame: gpd.GeoDataFrame) -> dict[tuple[str, int], object]:
    if frame.empty:
        return {}
    required = {"osm_type", "osm_id", "geometry"}
    if missing := required - set(frame.columns):
        raise ValueError(f"building snapshot lacks columns: {sorted(missing)}")
    return {(str(row.osm_type), int(row.osm_id)): row for row in frame.itertuples(index=False)}


def compare_building_snapshots(
    before: gpd.GeoDataFrame,
    after: gpd.GeoDataFrame,
    tasks: gpd.GeoDataFrame,
) -> dict[str, object]:
    """Summarize identity, geometry and tag changes between two snapshots."""
    before_rows = _rows_by_identity(before)
    after_rows = _rows_by_identity(after)
    before_ids = set(before_rows)
    after_ids = set(after_rows)
    created = after_ids - before_ids
    deleted = before_ids - after_ids
    geometry_changed: set[tuple[str, int]] = set()
    tag_changed: set[tuple[str, int]] = set()
    for identity in before_ids & after_ids:
        old = before_rows[identity]
        new = after_rows[identity]
        if not old.geometry.equals(new.geometry):
            geometry_changed.add(identity)
        old_tags = getattr(old, "tags_json", None)
        new_tags = getattr(new, "tags_json", None)
        old_building = getattr(old, "building", None)
        new_building = getattr(new, "building", None)
        if old_tags != new_tags or old_building != new_building:
            tag_changed.add(identity)

    changed = created | deleted | geometry_changed | tag_changed
    changed_geometries = []
    for identity in sorted(changed):
        row = after_rows.get(identity) or before_rows[identity]
        if row.geometry is not None and not row.geometry.is_empty:
            changed_geometries.append(row.geometry)
    changed_task_ids: set[int] = set()
    if changed_geometries and not tasks.empty:
        changed_frame = gpd.GeoDataFrame(
            {"change_id": range(len(changed_geometries))},
            geometry=changed_geometries,
            crs=before.crs or after.crs or tasks.crs,
        )
        if changed_frame.crs != tasks.crs:
            changed_frame = changed_frame.to_crs(tasks.crs)
        joined = gpd.sjoin(
            changed_frame,
            tasks[["task_id", "geometry"]],
            how="inner",
            predicate="intersects",
        )
        changed_task_ids = set(joined.task_id.astype(int))

    denominator = max(len(before_rows), len(after_rows), 1)
    return {
        "before_building_count": len(before_rows),
        "after_building_count": len(after_rows),
        "created_count": len(created),
        "deleted_count": len(deleted),
        "geometry_changed_count": len(geometry_changed),
        "tag_changed_count": len(tag_changed),
        "changed_building_count": len(changed),
        "changed_building_fraction": len(changed) / denominator,
        "changed_task_count": len(changed_task_ids),
        "changed_task_ids": sorted(changed_task_ids),
    }


def is_significant(
    difference: Mapping[str, object],
    *,
    minimum_changes: int,
    minimum_fraction: float,
) -> bool:
    """Return whether a snapshot delta passes both absolute and relative gates."""
    return int(difference["changed_building_count"]) >= int(minimum_changes) and float(
        difference["changed_building_fraction"]
    ) >= float(minimum_fraction)


def classify_project_audit(
    tasks: gpd.GeoDataFrame,
    snapshots: Mapping[pd.Timestamp, gpd.GeoDataFrame],
    *,
    project_last_updated=None,
    history_valid_through=None,
    grace_days: int = 14,
    quiet_days: int = 30,
    minimum_changes: int = 25,
    minimum_fraction: float = 0.005,
    minimum_tasks: int = 3,
) -> dict[str, object]:
    """Classify one project's selected snapshot from reconstructed states.

    Automatic finalization requires a nearby HOT project-update timestamp,
    significant and spatially broad change since final task validation, and no
    further significant net change by the quiet checkpoint.  Coarse daily
    checkpoints still expose likely cleanup in projects lacking a safe exact
    project timestamp, but those cases remain on validation labels for review.
    """
    if tasks.empty:
        raise ValueError("cannot audit an empty HOT project")
    source = validation_snapshot_column(tasks)
    validation = max(utc_timestamp(value) for value in tasks[source])
    normalized = {utc_timestamp(stamp): frame for stamp, frame in snapshots.items()}
    if validation not in normalized:
        raise ValueError("audit snapshots do not contain final validation state")
    project_id = int(tasks.project_id.iloc[0])
    task_count = int(tasks.task_id.nunique())
    required_changed_tasks = min(max(1, int(minimum_tasks)), task_count)
    quiet_at = validation + pd.Timedelta(days=int(quiet_days))
    history_limit = (
        utc_timestamp(history_valid_through)
        if history_valid_through is not None
        else max(normalized)
    )

    checkpoint_rows = []
    ordered = sorted(
        stamp
        for stamp in normalized
        if validation <= stamp <= validation + pd.Timedelta(days=grace_days)
    )
    previous = validation
    for stamp in ordered:
        if stamp == validation:
            continue
        difference = compare_building_snapshots(normalized[previous], normalized[stamp], tasks)
        checkpoint_rows.append(
            {
                "start_at": previous.isoformat(),
                "end_at": stamp.isoformat(),
                "significant": is_significant(
                    difference,
                    minimum_changes=minimum_changes,
                    minimum_fraction=minimum_fraction,
                ),
                **difference,
            }
        )
        previous = stamp

    result: dict[str, object] = {
        "project_id": project_id,
        "task_count": task_count,
        "validation_snapshot_at": validation,
        "project_last_updated": (
            utc_timestamp(project_last_updated)
            if project_last_updated is not None and not pd.isna(project_last_updated)
            else pd.NaT
        ),
        "history_valid_through": history_limit,
        "grace_days": int(grace_days),
        "quiet_days": int(quiet_days),
        "minimum_changes": int(minimum_changes),
        "minimum_fraction": float(minimum_fraction),
        "minimum_changed_tasks": required_changed_tasks,
        "audit_checkpoint_differences": checkpoint_rows,
        "automatic_candidate_at": pd.NaT,
        "recommended_snapshot_at": validation,
        "recommended_policy": "exact-task-validation",
        "audit_status": "quiet-after-validation",
        "review_required": False,
    }

    significant_intervals = [row for row in checkpoint_rows if bool(row["significant"])]
    updated = result["project_last_updated"]
    candidate_is_safe = (
        not pd.isna(updated)
        and validation <= updated <= validation + pd.Timedelta(days=int(grace_days))
        and updated in normalized
    )
    quiet_available = quiet_at <= history_limit and quiet_at in normalized

    if candidate_is_safe and quiet_available:
        leading = compare_building_snapshots(normalized[validation], normalized[updated], tasks)
        trailing = compare_building_snapshots(normalized[updated], normalized[quiet_at], tasks)
        result.update(
            {
                "automatic_candidate_at": updated,
                **{f"candidate_{key}": value for key, value in leading.items()},
                **{f"post_candidate_{key}": value for key, value in trailing.items()},
            }
        )
        leading_significant = is_significant(
            leading,
            minimum_changes=minimum_changes,
            minimum_fraction=minimum_fraction,
        )
        trailing_significant = is_significant(
            trailing,
            minimum_changes=minimum_changes,
            minimum_fraction=minimum_fraction,
        )
        spatially_broad = int(leading["changed_task_count"]) >= required_changed_tasks
        if leading_significant and spatially_broad and not trailing_significant:
            result.update(
                {
                    "recommended_snapshot_at": updated,
                    "recommended_policy": "automatic-project-finalization",
                    "audit_status": "auto-finalization-approved",
                }
            )
            return result
        if leading_significant:
            result.update(
                {
                    "audit_status": (
                        "post-candidate-activity"
                        if trailing_significant
                        else "localized-post-validation-change"
                    ),
                    "review_required": True,
                }
            )
            return result

    if significant_intervals:
        last = significant_intervals[-1]
        result.update(
            {
                "audit_status": "significant-change-without-safe-exact-cutoff",
                "review_required": True,
                "last_significant_interval_start": pd.Timestamp(last["start_at"]),
                "last_significant_interval_end": pd.Timestamp(last["end_at"]),
            }
        )
    elif not quiet_available:
        result.update(
            {
                "audit_status": "insufficient-history-for-quiet-check",
                "review_required": True,
            }
        )
    return result


def apply_project_policy(
    tasks: gpd.GeoDataFrame,
    audit: Mapping[str, object],
    *,
    review_decision: str | None = None,
    override_snapshot_at=None,
    review_notes: str = "",
) -> gpd.GeoDataFrame:
    """Attach immutable validation and selected label-snapshot provenance."""
    result = tasks.copy()
    source = validation_snapshot_column(result)
    result["validation_snapshot_at"] = [utc_timestamp(value) for value in result[source]]
    recommended = utc_timestamp(audit["recommended_snapshot_at"])
    policy = str(audit["recommended_policy"])
    decision = (review_decision or "").strip()
    if decision and decision not in REVIEW_DECISIONS:
        raise ValueError(f"unsupported snapshot review decision: {decision}")
    excluded = False
    if decision == "use-validation":
        selected = result.validation_snapshot_at
        policy = "manual-use-validation"
    elif decision == "approve-auto-finalization":
        candidate = audit.get("automatic_candidate_at")
        if candidate is None or pd.isna(candidate):
            raise ValueError("approve-auto-finalization requires an audit candidate")
        selected = pd.Series([utc_timestamp(candidate)] * len(result), index=result.index)
        policy = "manual-approved-project-finalization"
    elif decision == "override":
        if override_snapshot_at is None or pd.isna(override_snapshot_at):
            raise ValueError("override decision requires override_snapshot_at")
        selected = pd.Series(
            [utc_timestamp(override_snapshot_at)] * len(result), index=result.index
        )
        policy = "manual-override"
    elif decision == "exclude":
        selected = result.validation_snapshot_at
        policy = "manual-exclude"
        excluded = True
    elif policy == "automatic-project-finalization":
        selected = pd.Series([recommended] * len(result), index=result.index)
    else:
        selected = result.validation_snapshot_at

    result["label_snapshot_at"] = pd.to_datetime(selected, utc=True)
    # Existing downstream readers use osm_snapshot_at.  It now means the
    # selected label state; validation_snapshot_at preserves the old meaning.
    result["osm_snapshot_at"] = result.label_snapshot_at
    result["label_snapshot_policy"] = policy
    result["label_snapshot_audit_status"] = str(audit["audit_status"])
    result["label_snapshot_review_required"] = bool(
        audit["review_required"] and not decision
    )
    result["label_snapshot_review_decision"] = decision
    result["label_snapshot_review_notes"] = str(review_notes or "")
    result["label_snapshot_excluded"] = excluded
    result["snapshot_date_source"] = policy
    return result


__all__ = [
    "CHECKPOINT_DAYS",
    "REVIEW_DECISIONS",
    "apply_project_policy",
    "classify_project_audit",
    "compare_building_snapshots",
    "is_significant",
    "project_audit_timestamps",
    "utc_timestamp",
    "validation_snapshot_column",
]
