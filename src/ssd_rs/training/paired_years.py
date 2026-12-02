"""Leakage-safe paired-year holdouts and count-change metrics.

The paired-year evaluation is deliberately separate from the small validation
subset used during training.  Locations are the unit of exclusion, selection,
pairing, and bootstrap resampling.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd


def _location_order(name: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()


def build_paired_holdout(
    index: pd.DataFrame,
    excluded_locations: Iterable[str],
    *,
    years: tuple[int, int] = (2019, 2022),
    pairs: int = 1000,
    seed: int = 20260729,
) -> tuple[pd.DataFrame, dict]:
    """Select paired years from spatial-validation-only locations.

    Every selected location must be held out spatially for *all* records in
    the materialized index.  Exclusions are applied by location name, rather
    than by ``(name, year)``, so a location used by any existing validation
    record cannot enter this independent holdout in another year.
    """
    required = {"name", "year", "split", "validation_axis"}
    missing = required - set(index.columns)
    if missing:
        raise ValueError(f"dataset index is missing columns: {sorted(missing)}")
    if len(years) != 2 or years[0] == years[1]:
        raise ValueError("paired evaluation requires two distinct years")
    if pairs < 1:
        raise ValueError("pairs must be positive")
    years = tuple(int(year) for year in years)
    excluded = {str(name) for name in excluded_locations}

    spatial = index[
        index["split"].eq("val")
        & index["validation_axis"].eq("spatial")
        & index["year"].isin(years)
    ].copy()
    counts = spatial.groupby("name")["year"].agg(
        lambda values: tuple(sorted(set(map(int, values)))))
    complete_names = {
        str(name) for name, available in counts.items()
        if available == tuple(sorted(years))
    }

    # A spatial holdout location must never have a training or temporal row in
    # any year.  Fail closed if the index violates that invariant.
    location_states = index[index["name"].isin(complete_names)].groupby(
        "name")[["split", "validation_axis"]].agg(
            lambda values: tuple(sorted(set(map(str, values)))))
    valid_state = (
        location_states["split"].map(lambda value: value == ("val",))
        & location_states["validation_axis"].map(
            lambda value: value == ("spatial",))
    )
    invalid = location_states[~valid_state]
    if len(invalid):
        raise ValueError(
            f"{len(invalid)} candidate locations are not spatial-only, "
            f"for example {invalid.index[:3].tolist()}")

    eligible = sorted(
        complete_names - excluded,
        key=lambda name: (_location_order(name, seed), name),
    )
    if len(eligible) < pairs:
        raise ValueError(
            f"only {len(eligible)} disjoint paired locations are available; "
            f"{pairs} requested")
    selected_names = eligible[:pairs]
    selected = spatial[spatial["name"].isin(selected_names)].copy()
    selected["_location_order"] = selected["name"].map(
        {name: position for position, name in enumerate(selected_names)})
    selected["_year_order"] = selected["year"].map(
        {year: position for position, year in enumerate(years)})
    selected = selected.sort_values(
        ["_location_order", "_year_order"]).drop(
            columns=["_location_order", "_year_order"]).reset_index(drop=True)
    selected.insert(
        0, "pair_id",
        selected["name"].map(
            {name: position for position, name in enumerate(selected_names)}),
    )

    if len(selected) != pairs * 2:
        raise AssertionError("paired holdout does not contain two rows per location")
    if selected.duplicated(["name", "year"]).any():
        raise AssertionError("paired holdout contains duplicate name/year rows")
    if set(selected["name"]) & excluded:
        raise AssertionError("paired holdout overlaps excluded validation locations")
    selected_years = selected.groupby("name")["year"].agg(
        lambda values: tuple(map(int, values)))
    if not selected_years.map(lambda value: value == years).all():
        raise AssertionError("paired holdout year order or completeness is invalid")

    summary = {
        "years": list(years),
        "seed": int(seed),
        "requested_pairs": int(pairs),
        "selected_pairs": int(selected["name"].nunique()),
        "selected_records": len(selected),
        "spatial_locations_with_both_years": len(complete_names),
        "excluded_locations": len(excluded),
        "eligible_locations_after_exclusion": len(eligible),
        "selected_exclusion_overlap": 0,
        "selected_non_spatial_rows": 0,
        "selected_training_location_overlap": 0,
    }
    return selected, summary


def _pearson(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    left_rank = pd.Series(left).rank(method="average").to_numpy()
    right_rank = pd.Series(right).rank(method="average").to_numpy()
    return _pearson(left_rank, right_rank)


def paired_table(records: pd.DataFrame, years: tuple[int, int]) -> pd.DataFrame:
    """Convert one-row-per-epoch predictions into one-row-per-location pairs."""
    required = {
        "name", "year", "predicted_count", "actual_count",
        "hard_intersection", "hard_union", "soft_intersection", "soft_union",
        "label_support_pixels", "valid_pixels",
    }
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"record metrics are missing: {sorted(missing)}")
    if records.duplicated(["name", "year"]).any():
        raise ValueError("record metrics contain duplicate name/year rows")
    years = tuple(map(int, years))
    if set(map(int, records["year"].unique())) != set(years):
        raise ValueError("record metrics do not contain exactly the requested years")
    counts = records.groupby("name")["year"].nunique()
    if not counts.eq(2).all():
        raise ValueError("every paired location must contain both years")

    indexed = records.set_index(["name", "year"]).sort_index()
    rows = []
    for name in sorted(records["name"].unique()):
        first = indexed.loc[(name, years[0])]
        second = indexed.loc[(name, years[1])]
        actual_first = float(first.actual_count)
        actual_second = float(second.actual_count)
        predicted_first = float(first.predicted_count)
        predicted_second = float(second.predicted_count)
        row = {
            "name": str(name),
            f"actual_{years[0]}": actual_first,
            f"actual_{years[1]}": actual_second,
            f"predicted_{years[0]}": predicted_first,
            f"predicted_{years[1]}": predicted_second,
            f"error_{years[0]}": predicted_first - actual_first,
            f"error_{years[1]}": predicted_second - actual_second,
            "actual_delta": actual_second - actual_first,
            "predicted_delta": predicted_second - predicted_first,
            "hard_intersection": (
                float(first.hard_intersection)
                + float(second.hard_intersection)),
            "hard_union": float(first.hard_union) + float(second.hard_union),
            "soft_intersection": (
                float(first.soft_intersection)
                + float(second.soft_intersection)),
            "soft_union": float(first.soft_union) + float(second.soft_union),
            "label_support_fraction": (
                float(first.label_support_pixels)
                + float(second.label_support_pixels)
            ) / max(
                float(first.valid_pixels) + float(second.valid_pixels), 1.0),
        }
        row["delta_error"] = row["predicted_delta"] - row["actual_delta"]
        rows.append(row)
    return pd.DataFrame(rows)


def paired_metrics(
    pairs: pd.DataFrame,
    years: tuple[int, int],
    *,
    deadbands: tuple[float, ...] = (5.0, 10.0, 20.0),
) -> dict:
    """Mission-oriented count-change metrics for a paired location table."""
    years = tuple(map(int, years))
    actual_delta = pairs["actual_delta"].to_numpy(dtype=np.float64)
    predicted_delta = pairs["predicted_delta"].to_numpy(dtype=np.float64)
    delta_error = predicted_delta - actual_delta
    first_error = pairs[f"error_{years[0]}"].to_numpy(dtype=np.float64)
    second_error = pairs[f"error_{years[1]}"].to_numpy(dtype=np.float64)
    result: dict[str, object] = {
        "locations": len(pairs),
        "delta_MAE": float(np.abs(delta_error).mean()),
        "delta_bias": float(delta_error.mean()),
        "delta_RMSE": float(np.sqrt(np.square(delta_error).mean())),
        "zero_change_MAE": float(np.abs(actual_delta).mean()),
        "predicted_vs_actual_delta_pearson": _pearson(
            predicted_delta, actual_delta),
        "predicted_vs_actual_delta_spearman": _spearman(
            predicted_delta, actual_delta),
        "epoch_error_correlation": _pearson(first_error, second_error),
        "hardIoU": float(pairs["hard_intersection"].sum())
        / max(float(pairs["hard_union"].sum()), 1.0),
        "softIoU": float(pairs["soft_intersection"].sum())
        / max(float(pairs["soft_union"].sum()), 1.0),
        "deadbands": {},
    }
    for deadband in deadbands:
        deadband = float(deadband)
        changed = np.abs(actual_delta) > deadband
        stable = ~changed
        if changed.any():
            sign_accuracy = float(
                (np.sign(predicted_delta[changed])
                 == np.sign(actual_delta[changed])).mean())
        else:
            sign_accuracy = None
        result["deadbands"][f"{deadband:g}"] = {
            "changed_locations": int(changed.sum()),
            "stable_locations": int(stable.sum()),
            "changed_sign_accuracy": sign_accuracy,
            "stable_false_change_rate": (
                float((np.abs(predicted_delta[stable]) > deadband).mean())
                if stable.any() else None),
        }
    return result


def bootstrap_confidence_intervals(
    pairs: pd.DataFrame,
    years: tuple[int, int],
    *,
    repetitions: int = 2000,
    seed: int = 20260729,
    confidence: float = 0.95,
) -> Mapping[str, dict[str, float | None]]:
    """Location-clustered paired-bootstrap confidence intervals."""
    if repetitions < 1:
        raise ValueError("bootstrap repetitions must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    rng = np.random.default_rng(seed)
    size = len(pairs)
    if not size:
        raise ValueError("cannot bootstrap an empty paired table")
    years = tuple(map(int, years))
    samples: dict[str, list[float]] = {
        "delta_MAE": [], "delta_bias": [], "delta_RMSE": [],
        "epoch_error_correlation": [], "predicted_vs_actual_delta_pearson": [],
        "hardIoU": [], "softIoU": [],
    }
    for _ in range(repetitions):
        draw = pairs.iloc[rng.integers(0, size, size=size)]
        metrics = paired_metrics(draw, years)
        for name, values in samples.items():
            value = metrics[name]
            if value is not None and np.isfinite(value):
                values.append(float(value))
    alpha = (1 - confidence) / 2
    intervals: dict[str, dict[str, float | None]] = {}
    for name, values in samples.items():
        if not values:
            intervals[name] = {"low": None, "high": None}
        else:
            low, high = np.quantile(values, [alpha, 1 - alpha])
            intervals[name] = {"low": float(low), "high": float(high)}
    return intervals
