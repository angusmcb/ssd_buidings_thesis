"""Which (patch, year) samples to train on.

Reads the shared archive state parquet (never lists the bucket for this),
keeps patches with enough frames inside the window around every label year's
30 June, splits train/val by spatial blocks, and loads the per-granule
viewing-angle index used for the metadata channels. No Earth Engine and no
torch: everything here is small parquet reads over GCS.
"""
from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from .. import gcs
from ..config import MODELS_PREFIX, PREFIX
from .config import TrainingConfig

if TYPE_CHECKING:
    from google.cloud.storage import Bucket


# A run freezes two immutable parquet tables beside its checkpoints:
# ``sample`` (the selected patches and their train/val split) and ``frames``
# (the exact image/label blobs those patches resolved to). Both are written
# once before training and only ever read back, so they share one path pair.
def run_table_path(cache_dir: Path, run_name: str, table: str) -> Path:
    """Local path of one of a run's frozen tables."""
    return cache_dir / "runs" / run_name / f"{table}.parquet"


def run_table_blob(run_name: str, table: str) -> str:
    """Bucket path of one of a run's frozen tables."""
    return f"{MODELS_PREFIX}/{run_name}/{table}.parquet"


def save_run_table(bucket: "Bucket | None", frame: pd.DataFrame,
                   cache_dir: Path, run_name: str, table: str,
                   upload: bool = True) -> Path:
    """Freeze one run table locally and, when ``upload``, in the bucket.

    The archive state grows while the imagery worker runs, so a saved patch
    table is what makes a resumed VM see the same split — and the same exact
    frames — rather than drawing again from newer state.
    """
    path = run_table_path(cache_dir, run_name, table)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    if upload and bucket is not None:
        bucket.blob(run_table_blob(run_name, table)).upload_from_filename(path)
        print(f"saved run {table}:", run_table_blob(run_name, table))
    else:
        print(f"saved run {table} (local):", path)
    return path


def load_run_table(bucket: "Bucket | None", cache_dir: Path, run_name: str,
                   table: str) -> pd.DataFrame | None:
    """Load one frozen run table, downloading its bucket copy on a new VM."""
    path = run_table_path(cache_dir, run_name, table)
    if path.exists():
        return pd.read_parquet(path)
    if bucket is None:
        return None
    blob = bucket.blob(run_table_blob(run_name, table))
    if not blob.exists():
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    blob.download_to_filename(path)
    print(f"downloaded run {table}:", run_table_blob(run_name, table))
    return pd.read_parquet(path)


def save_run_sample(bucket: "Bucket | None", sample: pd.DataFrame,
                    cache_dir: Path, run_name: str, upload: bool = True) -> Path:
    return save_run_table(bucket, sample, cache_dir, run_name, "sample", upload)


def load_run_sample(bucket: "Bucket | None", cache_dir: Path,
                    run_name: str) -> pd.DataFrame | None:
    return load_run_table(bucket, cache_dir, run_name, "sample")


def save_run_frames(bucket: "Bucket | None", frames: pd.DataFrame,
                    cache_dir: Path, run_name: str, upload: bool = True) -> Path:
    return save_run_table(bucket, frames, cache_dir, run_name, "frames", upload)


def load_run_frames(bucket: "Bucket | None", cache_dir: Path,
                    run_name: str) -> pd.DataFrame | None:
    return load_run_table(bucket, cache_dir, run_name, "frames")


def select_sample(bucket: "Bucket", config: TrainingConfig) -> pd.DataFrame:
    """Sample ``config.n_patches`` patches that the archive job has finished
    with at least ``config.min_frames`` frames inside the window around every
    label year, and assign a spatial-block train/val split (entire
    ``val_block_km`` blocks go to one side: no leakage). Sampling and split
    are driven by ``config.sample_seed`` only, so the same sample reproduces
    across runs regardless of the training seed."""
    state = gcs.read_parquet(bucket, f"{PREFIX}/state/z{config.zone}.parquet")
    assert state is not None, f"no archive state for zone {config.zone}"
    state["t"] = pd.to_datetime(state.dt_key.str[:15], format="%Y%m%dT%H%M%S")
    written = state[state.status == "written"]

    patch_table = gcs.read_parquet(bucket, f"{PREFIX}/index/patches_z{config.zone}.parquet")
    assert patch_table is not None, f"no patch table for zone {config.zone}"
    patch_table = patch_table.set_index("name")

    frames_ok: set | None = None
    window = pd.Timedelta(days=config.half_window_days)
    for year in config.years:
        anchor = pd.Timestamp(f"{year}-06-30")
        in_window = written[(written.t - anchor).abs() < window]
        per_patch = in_window.groupby("name").size()
        enough = set(per_patch[per_patch >= config.min_frames].index)
        frames_ok = enough if frames_ok is None else frames_ok & enough
    print(f"{len(frames_ok)} patches have >= {config.min_frames} frames "
          f"for every year in {list(config.years)}")

    rng = random.Random(config.sample_seed)
    names = rng.sample(sorted(frames_ok), min(config.n_patches, len(frames_ok)))
    sample = patch_table.loc[names].reset_index()

    block = ((sample.minx // (config.val_block_km * 1000)).astype(int).astype(str)
             + "_"
             + (sample.miny // (config.val_block_km * 1000)).astype(int).astype(str))
    val_blocks = {b for b in sorted(set(block)) if rng.random() < config.val_frac}
    sample["split"] = ["val" if b in val_blocks else "train" for b in block]
    print(sample.split.value_counts().to_dict())
    return sample


def select_all_indexed_patches(bucket: "Bucket", config: TrainingConfig) -> pd.DataFrame:
    """Return every indexed patch with a deterministic spatial split.

    This deliberately makes no claim about temporal coverage.  Full archive
    materialization uses it to build a ragged set of the tile/year pairs that
    actually have a label and at least one in-window Sentinel-2 frame.
    """
    patch_table = gcs.read_parquet(bucket, f"{PREFIX}/index/patches_z{config.zone}.parquet")
    assert patch_table is not None, f"no patch table for zone {config.zone}"
    return _spatially_split_indexed_patches(patch_table, config)


def select_all_indexed_patches_local(config: TrainingConfig) -> pd.DataFrame:
    """Return the complete patch index from a local v2 archive mirror only."""
    path = config.cache_dir / PREFIX / "index" / f"patches_z{config.zone}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"local patch index is absent: {path}")
    return _spatially_split_indexed_patches(pd.read_parquet(path), config)


def _spatially_split_indexed_patches(patch_table: pd.DataFrame,
                                     config: TrainingConfig) -> pd.DataFrame:
    """Assign the deterministic spatial split to a loaded patch index."""
    sample = patch_table.reset_index(drop=True).copy()
    block = ((sample.minx // (config.val_block_km * 1000)).astype(int).astype(str)
             + "_"
             + (sample.miny // (config.val_block_km * 1000)).astype(int).astype(str))
    rng = random.Random(config.sample_seed)
    val_blocks = {value for value in sorted(set(block))
                  if rng.random() < config.val_frac}
    sample["split"] = ["val" if value in val_blocks else "train" for value in block]
    print(f"selected all {len(sample):,} indexed patches; "
          f"split={sample.split.value_counts().to_dict()}")
    return sample


def load_incidence(bucket: "Bucket | None", zone: int,
                   cache_dir: Path | None = None) -> tuple[dict, tuple[float, float]]:
    """Per-granule satellite viewing angles (one row per granule, built by
    ``s2_export.build_angles_index``). Frames join to these via their
    ``S2_GRANULES`` tif tag; the ~3 swath-edge granules that genuinely lack
    angle metadata at source fall back to the index mean."""
    local_path = (None if cache_dir is None else
                  cache_dir / PREFIX / "index" / f"angles_z{zone}.parquet")
    if local_path is not None and local_path.exists():
        angles = pd.read_parquet(local_path)
        print(f"loaded viewing-angle index locally: {local_path}")
    elif bucket is not None:
        angles = gcs.read_parquet(bucket, f"{PREFIX}/index/angles_z{zone}.parquet")
    else:
        angles = None
    assert angles is not None, f"no viewing-angle index for zone {zone} — run " \
        "scripts/s2_export.py --build-angles"
    incidence = {row.granule: (row.incidence_azimuth, row.incidence_zenith)
                 for row in angles.itertuples()}
    fallback = (float(angles.incidence_azimuth.mean()),
                float(angles.incidence_zenith.mean()))
    print(f"{len(incidence):,} granule viewing angles loaded "
          f"(fallback az/zen {fallback[0]:.0f}/{fallback[1]:.1f} deg)")
    return incidence, fallback


def missing_labels(bucket: "Bucket", sample: pd.DataFrame,
                   config: TrainingConfig) -> list[tuple[str, int]]:
    """(patch name, year) pairs of the sample whose label tile is not in the
    bucket. Label creation belongs to the separate ``ob_export`` archive
    workflow; this is validation only and never changes remote state."""
    def have(name: str) -> set[str]:
        prefix = f"{PREFIX}/labels/z{config.zone}/{name}/"
        return {blob.name.rsplit("/", 1)[-1].removesuffix(".tif")
                for blob in bucket.list_blobs(prefix=prefix)}

    with ThreadPoolExecutor(24) as pool:
        present = dict(zip(sample["name"], pool.map(have, sample["name"])))
    return [(name, year) for name, years in present.items()
            for year in config.years if str(year) not in years]
