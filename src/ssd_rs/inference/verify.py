"""Pilot acceptance gates (docs/inference_methodology.md §11).

Three families of checks, each runnable independently before any national
processing:

- :func:`compare_archive_pairs` — the §12 phase-1 input-equivalence gate:
  raw-derived patch arrays against the Earth Engine-derived archive for
  sampled (patch, acquisition) pairs spanning both processing-baseline eras.
  Any systematic offset, one-pixel shift or resampling difference is a
  blocking failure; this is also what settles the §5.1 dark-pixel clamp
  question empirically.
- :func:`selection_agreement` — the §4.3 assumption check: does the
  cs_cdf-footprint coverage rule reproduce the archive's B2 > 0 rule and its
  recorded accept/reject decisions on a sample of patches?
- :func:`margin_curve` — the §9.1 halo validation: predict an area once as a
  single large window and again as smaller windows, and measure output
  disagreement as a function of distance from the window edge. Metadata is
  held fixed across sub-windows so the curve isolates spatial context (the
  tiny window-centre metadata offset is bounded separately by the
  model-output comparison).

Network sizes (tiny-benchmark convention): archive pairs download one
~150-170 KiB v2 tif per pair plus remote JP2 window reads; selection
agreement issues one 57 KB two-band computePixels request per
(patch, acquisition) — about 280 MB for 12 patches x ~400 acquisitions.
Estimate before raising the sample.
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .. import ee_setup, gcs
from ..config import BANDS, PATCH_M, PATCH_PX, PREFIX, SCALE
from .config import InferenceConfig
from .reader import RawReader

if TYPE_CHECKING:
    from .engine import InferenceModel
    from .stacks import BlockStack


# ------------------------------------------------------- input equivalence

def _archive_frame(bucket, zone: int, patch_name: str, dt_key: str):
    """One archive tif via the pipeline's tifffile decoder (v2 zstd
    single-strip; reads frozen v1 deflate identically — no GDAL/zstd build
    dependency): (bands (15, 120, 120), GDAL tags,
    (pixel_x, pixel_y, origin_x, origin_y))."""
    import io

    import tifffile

    from ..training.data import _tiff_array_and_tags

    blob_name = f"{PREFIX}/z{zone}/{patch_name}/{dt_key}.tif"
    data = gcs.blob_bytes(bucket, blob_name)
    bands, tags = _tiff_array_and_tags(io.BytesIO(data))
    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        page = tif.pages[0]
        scale = page.tags.valueof(33550)      # ModelPixelScaleTag
        tiepoint = page.tags.valueof(33922)   # ModelTiepointTag (i j k x y z)
    origin_x = tiepoint[3] - tiepoint[0] * scale[0]
    origin_y = tiepoint[4] + tiepoint[1] * scale[1]
    return bands, tags, (float(scale[0]), float(scale[1]),
                         float(origin_x), float(origin_y))


def sample_archive_pairs(bucket, zone: int, n_pairs: int,
                         seed: int) -> pd.DataFrame:
    """(patch, acquisition) pairs stratified across the Processing Baseline
    04.00 boundary (2022-01-25) so both harmonization regimes are exercised."""
    state = gcs.read_parquet(bucket, f"{PREFIX}/state/z{zone}.parquet")
    if state is None:
        raise FileNotFoundError(f"no archive state for zone {zone}")
    written = state[state.status == "written"].copy()
    written["t"] = pd.to_datetime(written.dt_key.str[:15], format="%Y%m%dT%H%M%S")
    new_era = written[written.t >= "2022-02-01"]
    # The production targets are 2019 and 2022 with +/-540-day windows, so
    # pre-2018 acquisitions can never enter an inference stack. Excluding
    # them also avoids testing obsolete multi-granule S2*_OPER product layout
    # that is outside this run's input domain.
    old_era = written[(written.t >= "2018-01-01")
                      & (written.t < "2022-02-01")]
    half = n_pairs // 2
    parts = [era.sample(min(count, len(era)), random_state=seed)
             for era, count in ((old_era, n_pairs - half), (new_era, half))]
    sample = pd.concat(parts, ignore_index=True)

    patch_table = gcs.read_parquet(bucket, f"{PREFIX}/index/patches_z{zone}.parquet")
    return sample.merge(patch_table[["name", "minx", "miny"]], on="name")


def compare_archive_pairs(n_pairs: int = 100, zone: int = 36, seed: int = 0,
                          fetch_mode: str = "window",
                          dark_dn_policy: str = "clamp0",
                          cache_dir: Path = Path("./cache"),
                          workers: int = 8,
                          reference: str = "archive") -> dict:
    """The §11 correctness comparison. Requires ``ee_setup.init()`` only for
    the archive bucket. Earth Engine supplies the exact ``PRODUCT_ID`` for
    each archived granule; object discovery and pixels come from the public
    mirror."""
    import ee

    from .manifest import resolve_granules_and_objects

    bucket = ee_setup.bucket
    assert bucket is not None, "call ee_setup.init() first"
    if reference not in {"archive", "current-ee"}:
        raise ValueError("reference must be 'archive' or 'current-ee'")
    pairs = sample_archive_pairs(bucket, zone, n_pairs, seed)
    print(f"comparing {len(pairs)} archive pairs "
          f"({(pairs.t < '2022-02-01').sum()} old-baseline, "
          f"{(pairs.t >= '2022-02-01').sum()} new-baseline)")

    archive_lock = threading.Lock()
    archive: dict[tuple[str, str], tuple] = {}

    def fetch_archive(row) -> None:
        frame = _archive_frame(bucket, zone, row.name, row.dt_key)
        with archive_lock:
            archive[(row.name, row.dt_key)] = frame

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fetch_archive, pairs.itertuples()))

    ee_granules = sorted({
        granule
        for _, tags, _ in archive.values()
        for granule in tags["S2_GRANULES"].split(",")
    })
    collection = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filter(
        ee.Filter.inList("system:index", ee_granules))
    rows = ee.List(collection.reduceColumns(
        ee.Reducer.toList(2), ["system:index", "PRODUCT_ID"]
    ).get("list")).getInfo()
    ee_to_product_id = dict(rows)
    missing = set(ee_granules) - set(ee_to_product_id)
    if missing or any(not value for value in ee_to_product_id.values()):
        raise ValueError(f"missing PRODUCT_ID for archived granules: {missing}")
    granule_records, objects = resolve_granules_and_objects(
        ee_to_product_id, workers=workers)

    from .engine import build_sources
    sources = build_sources(granule_records, objects)
    reader_config = InferenceConfig(
        run_name="verify_equivalence", zone=zone, years=(2020,),
        fetch_mode=fetch_mode, dark_dn_policy=dark_dn_policy,
        cache_dir=cache_dir)
    reader = RawReader(reader_config)

    def compare_pair(row) -> dict:
        arrays, tags, geo = archive[(row.name, row.dt_key)]
        granule_ids = tags["S2_GRANULES"].split(",")
        bounds = (int(row.minx), int(row.miny),
                  int(row.minx) + PATCH_M, int(row.miny) + PATCH_M)
        raw = reader.datatake_window([sources[g] for g in granule_ids], bounds)
        if reference == "current-ee":
            from ..s2_export import datatake_image

            current = ee_setup.compute_pixels(
                datatake_image(tuple(granule_ids)), zone, int(row.minx),
                int(row.miny) + PATCH_M, PATCH_PX, SCALE, band_ids=BANDS)
            reference_spectral = np.stack([current[band] for band in BANDS])
        else:
            reference_spectral = arrays[:13]
        difference = np.abs(
            raw.astype(np.int32) - reference_spectral.astype(np.int32))
        changed = np.any(difference > 0, axis=0)
        reference_valid = reference_spectral[1] > 0
        raw_valid = raw[1] > 0
        pixel_x, pixel_y, origin_x, origin_y = geo
        record = {
            "name": row.name, "dt_key": row.dt_key, "t": row.t,
            "era": "new" if row.t >= pd.Timestamp("2022-02-01") else "old",
            "granules": len(granule_ids),
            "max_abs_diff": int(difference.max()),
            "mean_abs_diff": float(difference.mean()),
            "changed_pixels": int(changed.sum()),
            "mask_agreement": float((reference_valid == raw_valid).mean()),
            "affine_ok": (pixel_x == SCALE and pixel_y == SCALE
                          and origin_x == row.minx
                          and origin_y == row.miny + PATCH_M),
        }
        if changed.any():
            changed_rows, changed_columns = np.where(changed)
            record["changed_bbox_rc"] = ",".join(map(str, (
                changed_rows.min(), changed_columns.min(),
                changed_rows.max() + 1, changed_columns.max() + 1,
            )))
        else:
            record["changed_bbox_rc"] = ""
        for band_index, band in enumerate(BANDS):
            record[f"max_diff_{band}"] = int(difference[band_index].max())
        return record

    with ThreadPoolExecutor(workers) as pool:
        results = pd.DataFrame(list(pool.map(compare_pair, pairs.itertuples())))

    summary = {
        "pairs": len(results),
        "exact_pairs": int((results.max_abs_diff == 0).sum()),
        "max_abs_diff": int(results.max_abs_diff.max()),
        "worst_mean_abs_diff": float(results.mean_abs_diff.max()),
        "min_mask_agreement": float(results.mask_agreement.min()),
        "all_affine_ok": bool(results.affine_ok.all()),
        "max_abs_diff_by_era": {
            era: int(rows.max_abs_diff.max())
            for era, rows in results.groupby("era")},
        "dark_dn_policy": dark_dn_policy,
        "reference": reference,
    }
    print("equivalence summary:", summary)
    return {"pairs": results, "granules": granule_records, "summary": summary}


# ------------------------------------------------------ selection agreement

def selection_agreement(years: tuple[int, ...], n_patches: int = 12,
                        zone: int = 36, seed: int = 0,
                        half_window_days: int = 540,
                        workers: int = 32) -> dict:
    """The §4.3 validation: per sampled patch, screen every candidate
    acquisition with a two-band (B2 + cs_cdf) request and compare three
    decisions — the archive's recorded status, the B2-footprint rule
    recomputed, and the planner's cs_cdf-footprint rule."""
    import ee
    import pyproj
    import shapely.geometry

    from ..config import CS_CLEAR, MAX_CLOUD_FRAC, MIN_COVERAGE
    from .manifest import CS_PLUS_COLLECTION, S2_COLLECTION

    bucket = ee_setup.bucket
    assert bucket is not None, "call ee_setup.init() first"

    patch_table = gcs.read_parquet(bucket, f"{PREFIX}/index/patches_z{zone}.parquet")
    sample = patch_table.sample(min(n_patches, len(patch_table)),
                                random_state=seed)
    granules = gcs.read_parquet(bucket, f"{PREFIX}/index/granules_z{zone}.parquet")
    footprints = {
        tile: shapely.geometry.shape(geometry) for tile, geometry in
        json.loads(gcs.blob_bytes(
            bucket, f"{PREFIX}/index/tiles_z{zone}.json")).items()}
    state = gcs.read_parquet(bucket, f"{PREFIX}/state/z{zone}.parquet")
    recorded = {(row.name_, row.dt_key): row.status for row in
                state.rename(columns={"name": "name_"}).itertuples()} \
        if state is not None else {}

    anchors = [pd.Timestamp(f"{year}-06-30", tz="UTC") for year in years]
    window = pd.Timedelta(days=half_window_days)
    in_window = granules[(granules.t >= min(anchors) - window)
                         & (granules.t < max(anchors) + window)]
    to_lonlat = pyproj.Transformer.from_crs(32600 + zone, 4326, always_xy=True)
    clear_threshold = int(round(CS_CLEAR * 10000))

    def screen_expression(granule_ids: tuple[str, ...]) -> ee.Image:
        spectral = [ee.Image(f"{S2_COLLECTION}/{g}") for g in granule_ids]
        cloud = [ee.Image(f"{CS_PLUS_COLLECTION}/{g}") for g in granule_ids]
        spectral_mosaic = (spectral[0] if len(spectral) == 1
                           else ee.ImageCollection.fromImages(spectral).mosaic())
        cloud_mosaic = (cloud[0] if len(cloud) == 1
                        else ee.ImageCollection.fromImages(cloud).mosaic())
        return (spectral_mosaic.select(["B2"])
                .addBands(cloud_mosaic.select("cs_cdf").multiply(10000))
                .toUint16())

    def rule_status(valid: np.ndarray, cloud_score: np.ndarray) -> str:
        valid_fraction = float(valid.mean())
        if valid_fraction == 0.0:
            return "off"
        if valid_fraction < MIN_COVERAGE:
            return "nodata"
        cloud_fraction = float((cloud_score[valid] < clear_threshold).mean())
        return "cloud" if cloud_fraction > MAX_CLOUD_FRAC else "accepted"

    jobs = []
    for patch in sample.itertuples():
        longitudes, latitudes = to_lonlat.transform(
            [patch.minx, patch.minx + PATCH_M],
            [patch.miny, patch.miny + PATCH_M])
        box = shapely.geometry.box(min(longitudes), min(latitudes),
                                   max(longitudes), max(latitudes))
        covering = {tile for tile, footprint in footprints.items()
                    if footprint.intersects(box)}
        candidates = in_window[in_window.tile.isin(covering)]
        for dt_key, group in candidates.groupby("dt_key"):
            jobs.append((patch, dt_key, tuple(sorted(group.granule))))
    print(f"selection agreement: {len(jobs)} (patch, acquisition) screens "
          f"(~{len(jobs) * 57 / 1024:.0f} MiB)")

    def screen_one(job) -> dict:
        patch, dt_key, granule_ids = job
        arrays = ee_setup.compute_pixels(
            screen_expression(granule_ids), zone, patch.minx,
            patch.miny + PATCH_M, PATCH_PX, SCALE)
        blue, cloud_score = arrays["B2"], arrays["cs_cdf"]
        b2_status = rule_status(blue > 0, cloud_score)
        cs_status = rule_status(cloud_score > 0, cloud_score)
        return {
            "name": patch.name, "dt_key": dt_key,
            "recorded_status": recorded.get((patch.name, dt_key), "absent"),
            "b2_rule_status": b2_status, "cs_rule_status": cs_status,
            "footprint_agreement": float(((blue > 0) == (cloud_score > 0)).mean()),
        }

    with ThreadPoolExecutor(workers) as pool:
        results = pd.DataFrame(list(pool.map(screen_one, jobs)))

    with_record = results[results.recorded_status != "absent"].copy()
    # Archive state calls an accepted frame "written" after its TIFF upload;
    # the screening rule calls the same pre-write decision "accepted".
    normalized_recorded = with_record.recorded_status.replace(
        {"written": "accepted"})
    summary = {
        "screens": len(results),
        "with_recorded_status": len(with_record),
        "b2_matches_recorded": float(
            (with_record.b2_rule_status == normalized_recorded).mean())
            if len(with_record) else None,
        "cs_matches_b2": float(
            (results.cs_rule_status == results.b2_rule_status).mean()),
        "cs_accepted_set_matches_b2": float((
            (results.cs_rule_status == "accepted")
            == (results.b2_rule_status == "accepted")
        ).mean()),
        "min_footprint_agreement": float(results.footprint_agreement.min()),
        "disagreements": results[
            results.cs_rule_status != results.b2_rule_status
        ][["name", "dt_key", "b2_rule_status", "cs_rule_status"]]
        .to_dict("records")[:20],
    }
    print("selection summary:", {key: value for key, value in summary.items()
                                 if key != "disagreements"})
    return {"screens": results, "summary": summary}


# ------------------------------------------------------------- margin gate

def margin_curve(model: "InferenceModel", stack: "BlockStack",
                 sub_window_m: int = 1680, stride_m: int = 600) -> pd.DataFrame:
    """§9.1 halo validation on one assembled stack: reference prediction over
    the full window versus sub-window predictions, disagreement binned by
    distance from the sub-window edge (in metres at the 4 m output grid)."""
    import dataclasses

    from ..training.crops import sliding_positions

    if sub_window_m % 60 or stride_m % 60:
        raise ValueError("sub_window_m and stride_m must be multiples of 60")
    native_side = stack.x.shape[-1]
    sub_native = sub_window_m // SCALE
    if sub_native > native_side:
        raise ValueError(f"sub window {sub_window_m} m exceeds the stack "
                         f"window {native_side * SCALE} m")
    reference = model.predict_window(stack)

    positions = sliding_positions(native_side, sub_native, stride_m // SCALE)
    sub_output = int(sub_native * 2.5)
    rows_index, columns_index = np.indices((sub_output, sub_output))
    distance = np.minimum(
        np.minimum(rows_index, sub_output - 1 - rows_index),
        np.minimum(columns_index, sub_output - 1 - columns_index)).ravel()

    frames_records = []
    for row0 in positions:
        for col0 in positions:
            sub_stack = dataclasses.replace(
                stack, x=np.ascontiguousarray(
                    stack.x[:, :, row0:row0 + sub_native,
                            col0:col0 + sub_native]))
            prediction = model.predict_window(sub_stack)
            out_row = int(row0 * 2.5)
            out_col = int(col0 * 2.5)
            for band in ("presence", "count"):
                sub_view = prediction[band]
                reference_view = reference[band][
                    out_row:out_row + sub_output, out_col:out_col + sub_output]
                frames_records.append(pd.DataFrame({
                    "band": band, "distance_px": distance,
                    "abs_diff": np.abs(sub_view - reference_view).ravel(),
                }))
    combined = pd.concat(frames_records, ignore_index=True)
    curve = combined.groupby(["band", "distance_px"]).abs_diff.agg(
        pixels="size", mean="mean",
        p99=lambda values: float(np.quantile(values, 0.99)), max="max",
    ).reset_index()
    curve["distance_m"] = curve.distance_px * 4
    return curve
