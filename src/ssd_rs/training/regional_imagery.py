"""Conservative regional imagery changes from paired, unshifted evidence.

This module never scores, aligns, excludes, or chooses imagery for one tile.
Missing evidence and unclear regional winners always retain the default.
"""
from dataclasses import dataclass
from datetime import date
import math

import numpy as np
import pandas as pd
from pyproj import Transformer

_TO_MERCATOR = Transformer.from_crs(4326, 3857, always_xy=True)

@dataclass(frozen=True)
class RegionalImageryCriteria:
    """Initial research thresholds, to be calibrated on independent examples."""

    region_metres: int = 20_000
    poor_iou: float = 0.2
    minimum_poor_examples: int = 3
    minimum_controls: int = 2
    minimum_separated_examples: int = 3
    separation_metres: float = 1_000
    minimum_tile_gain: float = 0.05
    minimum_improved_fraction: float = 0.8
    minimum_median_gain: float = 0.1
    maximum_tile_loss: float = 0.02
    minimum_winner_margin: float = 0.05


def imagery_region_key(bounds_wgs84, region_metres=20_000):
    """Use the same date-independent review grid for evidence and new squares."""
    west, south, east, north = bounds_wgs84
    left, bottom = _TO_MERCATOR.transform(west, south)
    right, top = _TO_MERCATOR.transform(east, north)
    return f"{math.floor((left + right) / 2 / region_metres)},{math.floor((bottom + top) / 2 / region_metres)}"


def _separated_count(rows, distance):
    # Deterministic spatial anchors; adjacent points across a grid edge do not
    # become independent evidence merely because they have different cell IDs.
    anchors = []
    for row in rows.sort_values(["easting", "northing"]).itertuples():
        point = np.array([row.easting, row.northing])
        if all(np.linalg.norm(point - anchor) >= distance for anchor in anchors):
            anchors.append(point)
    return len(anchors)


def select_regional_cutoffs(evidence, *, latest_capture, criteria=None):
    """Return one audited keep/switch decision per evidenced region.

    Each candidate_id identifies a whole area's image-version vector, not a
    calendar date. Equivalent cutoffs must share an ID. One row per training
    tile and candidate is required, including NaN scores for unscored versions.
    Every candidate is compared on the same complete regional cohort. Scores
    must be fixed-grid IoU, never aligned IoU. Held-out scores are ignored.
    """
    criteria = criteria or RegionalImageryCriteria()
    columns = ["region_key", "decision", "cutoff", "reason", "poor_examples",
               "controls", "separated_poor_examples", "winner_mean_gain",
               "runner_up_margin", "complete_candidates", "incomplete_candidates"]
    if evidence.empty:
        return pd.DataFrame(columns=columns)
    if evidence.attrs.get("region_metres", criteria.region_metres) != criteria.region_metres:
        raise ValueError("Evidence grid size must match the builder's regional criteria")
    baseline_cutoff = evidence.attrs.get("baseline_cutoff")
    if baseline_cutoff is not None and date.fromisoformat(baseline_cutoff) != latest_capture:
        raise ValueError("Paired evidence must use the builder's original baseline cutoff")
    required = {"region_key", "candidate_id", "cutoff", "split", "tile_x", "tile_y",
                "easting", "northing", "baseline_iou", "candidate_iou", "metric"}
    if not required.issubset(evidence.columns):
        raise ValueError(f"Missing paired evidence columns: {sorted(required - set(evidence.columns))}")
    if not evidence.metric.eq("unshifted_iou").all():
        raise ValueError("Regional selection requires unshifted_iou; registration is forbidden")
    frame = evidence.loc[evidence.split.eq("train")].copy()
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame["cutoff"] = pd.to_datetime(frame.cutoff).dt.date
    if frame.cutoff.isna().any() or frame.cutoff.gt(latest_capture).any():
        raise ValueError("Candidate cutoffs must be dated and no later than the default cutoff")
    keys = ["tile_x", "tile_y"]
    if frame.duplicated(["region_key", "candidate_id", *keys]).any():
        raise ValueError("Duplicate tile evidence would inflate regional support")
    for name in ["baseline_iou", "candidate_iou"]:
        values = frame[name].dropna()
        if not np.isfinite(values).all() or not values.between(0, 1).all():
            raise ValueError(f"{name} must contain IoU values in [0, 1] or missing scores")
    decisions = []
    for region, rows in frame.groupby("region_key", sort=True):
        if rows.groupby(keys).baseline_iou.nunique(dropna=False).gt(1).any():
            raise ValueError("All alternatives must use the same original baseline")
        if rows.groupby(keys)[["easting", "northing"]].nunique().gt(1).any().any():
            raise ValueError("Tile positions must be identical across alternatives")
        if not np.isfinite(rows[["easting", "northing", "baseline_iou"]]).all().all():
            raise ValueError("Original IoU and spatial positions must be known")
        cohort = rows.drop_duplicates(keys)
        poor = cohort.loc[cohort.baseline_iou.lt(criteria.poor_iou)]
        controls = cohort.loc[cohort.baseline_iou.ge(criteria.poor_iou)]
        separated = _separated_count(poor, criteria.separation_metres)
        result = dict(region_key=region, decision="keep_original", cutoff=latest_capture,
                      reason="insufficient regional evidence", poor_examples=len(poor),
                      controls=len(controls), separated_poor_examples=separated,
                      winner_mean_gain=np.nan, runner_up_margin=np.nan,
                      complete_candidates=0, incomplete_candidates=0)
        candidates = []
        for candidate_id, pairs in rows.groupby("candidate_id", sort=True):
            if pairs.cutoff.nunique() != 1:
                raise ValueError("Collapse equivalent cutoff intervals to one representative cutoff first")
            if len(pairs) != len(cohort) or pairs.candidate_iou.isna().any():
                result["incomplete_candidates"] += 1
                continue
            gain = pairs.candidate_iou - pairs.baseline_iou
            # The original-image vector is a reference, not an alternative.
            if pairs.cutoff.iloc[0] == latest_capture:
                continue
            candidates.append((float(gain.mean()), candidate_id, pairs, gain))
        result["complete_candidates"] = len(candidates)
        enough = (len(poor) >= criteria.minimum_poor_examples
                  and len(controls) >= criteria.minimum_controls
                  and separated >= criteria.minimum_separated_examples)
        if not enough or not candidates:
            decisions.append(result)
            continue
        candidates.sort(key=lambda item: (-item[0], item[1]))
        best_gain, _, pairs, gain = candidates[0]
        runner_gain = max(0.0, candidates[1][0]) if len(candidates) > 1 else 0.0
        result.update(winner_mean_gain=best_gain, runner_up_margin=best_gain - runner_gain)
        poor_gain = gain.loc[pairs.baseline_iou.lt(criteria.poor_iou)]
        control_gain = gain.loc[pairs.baseline_iou.ge(criteria.poor_iou)]
        supported = (poor_gain.ge(criteria.minimum_tile_gain).mean() >= criteria.minimum_improved_fraction
                     and poor_gain.median() >= criteria.minimum_median_gain
                     and poor_gain.min() >= -criteria.maximum_tile_loss
                     and control_gain.min() >= -criteria.maximum_tile_loss)
        if not supported:
            result["reason"] = "no consistent regional improvement without regressions"
        elif best_gain - runner_gain < criteria.minimum_winner_margin:
            result["reason"] = "alternatives are ambiguous"
        else:
            result.update(decision="switch_region", cutoff=pairs.cutoff.iloc[0],
                          reason="clear regional winner with separated support and controls")
        decisions.append(result)
    return pd.DataFrame(decisions, columns=columns)


def apply_regional_imagery(original, decision, fetch_mosaic, *, latest_capture):
    """Replace RGB/dates only for a winning region, retaining all labels/tiles.

    fetch_mosaic(cutoff) returns native PNG bytes and four dates, or None for
    unavailable coverage. Transport/authentication errors must propagate.
    """
    record = dict(original)
    record.update(selection_cutoff=latest_capture, imagery_selection="original")
    if decision is None or decision["decision"] != "switch_region":
        return record
    cutoff = pd.Timestamp(decision["cutoff"]).date()
    if cutoff >= latest_capture:
        raise ValueError("A replacement must use a strictly earlier cutoff")
    mosaic = fetch_mosaic(cutoff)
    if mosaic is None:
        record["imagery_selection"] = "original_alternative_unavailable"
        return record
    payload, captures = mosaic
    if len(captures) != 4 or any(d is None or d > cutoff for d in captures):
        raise ValueError("Replacement imagery must have four known dates on/before its cutoff")
    record.update(image={"bytes": payload, "path": None}, capture_dates=captures,
                  capture_date=captures[0] if len(set(captures)) == 1 else None,
                  selection_cutoff=cutoff, imagery_selection="regional_switch")
    return record
