"""Pairwise metrics for mask asset GeoDataFrames."""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio


def _mask_and_signature(
    path: str | Path,
) -> tuple[np.ndarray, tuple[object, ...], str]:
    with rasterio.open(path) as dataset:
        descriptions = [
            (description or "").lower()
            for description in dataset.descriptions
        ]
        band = (
            descriptions.index("building_presence") + 1
            if "building_presence" in descriptions
            else 1
        )
        mask = dataset.read(band).astype(bool)
        signature = (
            dataset.crs,
            dataset.transform,
            dataset.width,
            dataset.height,
        )
        payload = {
            "crs": pyproj.CRS.from_user_input(dataset.crs).to_wkt(),
            "transform": tuple(float(value) for value in dataset.transform[:6]),
            "width": dataset.width,
            "height": dataset.height,
        }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return mask, signature, hashlib.sha256(encoded.encode()).hexdigest()


def pairwise_mask_metrics(
    mask_assets: gpd.GeoDataFrame,
    *,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Compute pixel IoU and Dice between exactly aligned masks.

    Multiple observations are preserved as separate rows.  Comparisons are
    made within each area and exact raster-grid fingerprint; this prevents
    accidental pixel comparisons across different CRSs or resolutions.

    Args:
        mask_assets: Asset GeoDataFrame containing ``binary-mask`` or
            ``building-target-raster`` files.
        output_path: Optional Parquet destination for the returned table.

    Returns:
        One row per unordered compatible mask pair, including source/date
        labels, intersection and union pixel counts, IoU, and Dice.

    Raises:
        ValueError: If required manifest fields are missing.
    """
    required = {"area_id", "source", "time_label", "data_kind", "path"}
    missing = sorted(required.difference(mask_assets.columns))
    if missing:
        raise ValueError(f"mask asset manifest lacks columns: {missing}")
    selected = mask_assets[
        mask_assets.data_kind.isin(["binary-mask", "building-target-raster"])
    ].copy()
    loaded = {}
    fingerprints = {}
    for index, record in selected.iterrows():
        mask, signature, fingerprint = _mask_and_signature(record.path)
        loaded[index] = (mask, signature)
        fingerprints[index] = fingerprint
    selected["_grid_fingerprint"] = pd.Series(fingerprints)

    rows = []
    for (area_id, fingerprint), group in selected.groupby(
        ["area_id", "_grid_fingerprint"],
        dropna=False,
    ):
        for first_index, second_index in combinations(group.index, 2):
            first = selected.loc[first_index]
            second = selected.loc[second_index]
            first_mask, first_signature = loaded[first_index]
            second_mask, second_signature = loaded[second_index]
            if first_signature != second_signature:
                raise ValueError(
                    "mask grid fingerprint collision; refusing comparison"
                )
            intersection = int(np.logical_and(first_mask, second_mask).sum())
            first_area = int(first_mask.sum())
            second_area = int(second_mask.sum())
            union = first_area + second_area - intersection
            rows.append({
                "area_id": area_id,
                "grid_fingerprint": fingerprint,
                "path_a": first.path,
                "source_a": first.source,
                "product_a": first.get("product"),
                "time_label_a": first.time_label,
                "path_b": second.path,
                "source_b": second.source,
                "product_b": second.get("product"),
                "time_label_b": second.time_label,
                "intersection_pixels": intersection,
                "union_pixels": union,
                "iou": intersection / union if union else 1.0,
                "dice": (
                    2 * intersection / (first_area + second_area)
                    if first_area + second_area
                    else 1.0
                ),
            })
    result = pd.DataFrame(rows)
    if output_path is not None:
        destination = Path(output_path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(destination, index=False)
    return result


__all__ = ["pairwise_mask_metrics"]
