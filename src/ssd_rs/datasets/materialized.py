"""Versioned local datasets built from frozen imagery manifests.

The GeoTIFF archive stays canonical. Every ``(patch, label year)`` record
contains the original compressed frame and label TIFF bytes plus precomputed
observation metadata. Hugging Face ``Image(decode=False)`` gives the files a
standard portable Arrow representation without routing multispectral uint16
imagery through PIL or recompressing pixels.

This module deliberately contains no PyTorch dataset or model transforms.
Those live in ``ssd_rs.training.materialized_data``.
"""
from __future__ import annotations

import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import numpy as np
from datasets import Dataset, Features, Image, Sequence, Value, load_from_disk

from . import arrow
from .schema import METADATA_COLUMNS, META_CHANNELS

FORMAT = "ssd-rs-training-arrow"
SCHEMA_VERSION = 3
ARROW_SAFE_SHARD_BYTES = 1_000_000_000


_SIZE_UNITS = {"B": 1, "KB": 1000, "MB": 1000**2, "GB": 1000**3,
               "KIB": 1024, "MIB": 1024**2, "GIB": 1024**3}


def nearest_frame_indices(metadata: list[list[float]], maximum: int) -> list[int]:
    """Chronological indices of the observations closest to the label date."""
    count = len(metadata)
    if maximum < 1 or count <= maximum:
        return list(range(count))
    relative_time = np.asarray(metadata, dtype=np.float32)[:, 0]
    selected = np.argsort(np.abs(relative_time), kind="stable")[:maximum]
    return sorted(int(index) for index in selected)


def _file_size_bytes(value: str | int) -> int:
    """Parse a Hugging Face-style shard size such as ``"2GB"`` into bytes."""
    if isinstance(value, int):
        return value
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*", value)
    unit = (match.group(2) or "B").upper() if match else None
    if unit not in _SIZE_UNITS:
        raise ValueError(f"invalid max shard size: {value!r}")
    return int(float(match.group(1)) * _SIZE_UNITS[unit])


def spatiotemporal_split_plan(sample: pd.DataFrame, years: Iterable[int], *,
                              temporal_validation_years: Iterable[int]) -> pd.DataFrame:
    """Make disjoint spatial and temporal validation records.

    ``sample.split == 'val'`` denotes locations held out for *every* year.
    At the remaining locations, the requested temporal years are held out.
    Thus no spatial-validation location leaks into training, while every
    location has at least one validation record.
    """
    required = {"name", "split"}
    missing = required - set(sample.columns)
    if missing:
        raise ValueError(f"sample is missing split columns: {sorted(missing)}")
    if not set(sample.split).issubset({"train", "val"}):
        raise ValueError("sample split values must be 'train' or 'val'")
    years = tuple(dict.fromkeys(int(year) for year in years))
    temporal = {int(year) for year in temporal_validation_years}
    if not years:
        raise ValueError("at least one dataset year is required")
    if not temporal or not temporal.issubset(years):
        raise ValueError("temporal validation years must be a non-empty subset")

    records = []
    for row in sample.itertuples():
        for year in years:
            if row.split == "val":
                split, axis = "val", "spatial"
            elif year in temporal:
                split, axis = "val", "temporal"
            else:
                split, axis = "train", "none"
            records.append({"name": row.name, "year": year, "split": split,
                            "validation_axis": axis})
    return pd.DataFrame.from_records(records)


def _features():
    return Features({
        "name": Value("string"),
        "year": Value("int32"),
        "split": Value("string"),
        "validation_axis": Value("string"),
        "minx": Value("int32"),
        "miny": Value("int32"),
        "source_run": Value("string"),
        "frame_count": Value("int8"),
        "frame_blobs": Sequence(Value("string")),
        "label_blob": Value("string"),
        # Original zstd-compressed uint16 GeoTIFF files. decode=False is
        # essential: PIL does not represent these 15-band inputs.
        "frames": Sequence(Image(decode=False)),
        "label": Image(decode=False),
        # Exact 9-vectors created from archive geometry and timestamps:
        # relative time; incidence azimuth sin/cos + zenith; solar azimuth
        # sin/cos + zenith; latitude and longitude, both normalized.
        "metadata": Sequence(
            Sequence(Value("float32"), length=META_CHANNELS)
        ),
    })


def _record(stack_dataset, row, year: int, source_run: str,
            split: str, validation_axis: str) -> dict:
    stack = stack_dataset.frames[(row.name, year)]
    label_path = stack_dataset.labels[(row.name, year)]
    metadata = stack_dataset._metadata(row, year, stack)
    return {
        "name": row.name,
        "year": int(year),
        "split": split,
        "validation_axis": validation_axis,
        "minx": int(row.minx),
        "miny": int(row.miny),
        "source_run": source_run,
        "frame_count": len(stack),
        "frame_blobs": [str(path.relative_to(stack_dataset.config.cache_dir))
                        for _, path in stack],
        "label_blob": str(label_path.relative_to(stack_dataset.config.cache_dir)),
        # Keep paths in the generator cache. Hugging Face ``save_to_disk``
        # embeds the local files, making the completed dataset self-contained.
        "frames": [path for _, path in stack],
        "label": label_path,
        "metadata": metadata.tolist(),
    }


def build_local_dataset(stack_dataset, output_dir: Path, *,
                        dataset_name: str, source_run: str,
                        max_shard_size: str = "1GB", workers: int = 1,
                        save_workers: int | None = None,
                        working_dir: Path | None = None,
                        input_manifest_mode: str = "frozen-source-run",
                        record_splits: pd.DataFrame | None = None,
                        split_policy: dict | None = None,
                        coverage: dict | None = None) -> dict:
    """Embed locally staged compressed TIFFs and write Arrow shards atomically.

    ``stack_dataset`` is a :class:`~ssd_rs.training.data.StackDataset`: this
    module only reads its ``items``, ``frames``, ``labels``, ``config`` and
    ``_metadata``, and never imports torch to do so.

    ``working_dir`` holds Hugging Face's intermediate Arrow cache. On an HPC
    this should be node-local ``/scratch`` so BeeGFS receives only the final,
    deliberately large shards. Source metadata is prepared with a bounded
    thread pool. ``save_to_disk`` then embeds the already-compressed files;
    their pixels are never decoded or recompressed.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if save_workers is not None and save_workers < 1:
        raise ValueError("save_workers must be at least 1")
    started = time.monotonic()
    expected_items = {(row.name, int(year)) for row, year in stack_dataset.items}
    if record_splits is None:
        split_lookup = {
            (row.name, int(year)): (
                str(row.split), "spatial" if str(row.split) == "val" else "none")
            for row, year in stack_dataset.items
        }
    else:
        required = {"name", "year", "split", "validation_axis"}
        missing = required - set(record_splits.columns)
        if missing:
            raise ValueError(f"record split plan is missing columns: {sorted(missing)}")
        if record_splits.duplicated(["name", "year"]).any():
            raise ValueError("record split plan has duplicate patch/year rows")
        split_lookup = {
            (row.name, int(row.year)): (str(row.split), str(row.validation_axis))
            for row in record_splits.itertuples()
        }
        if set(split_lookup) != expected_items:
            raise ValueError("record split plan does not exactly cover dataset items")

    source_payload_bytes = 0

    def examples():
        nonlocal source_payload_bytes
        items = list(stack_dataset.items)

        def encode(item):
            row, year = item
            split, validation_axis = split_lookup[(row.name, int(year))]
            record = _record(
                stack_dataset, row, year, source_run, split, validation_axis
            )
            payload_bytes = (
                sum(path.stat().st_size for path in record["frames"])
                + record["label"].stat().st_size
            )
            return record, payload_bytes

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, (record, payload_bytes) in enumerate(
                    pool.map(encode, items), 1):
                source_payload_bytes += payload_bytes
                if index == 1 or index % 100 == 0 or index == len(items):
                    elapsed = time.monotonic() - started
                    print(f"prepared {index}/{len(items)} records "
                          f"({index / max(elapsed, 1):.2f} records/s)", flush=True)
                yield record

    with arrow.staged_build(output_dir, dataset_name, working_dir) as (
            temporary, hf_cache):
        dataset = Dataset.from_generator(
            examples, features=_features(), cache_dir=str(hf_cache),
            keep_in_memory=False,
        )
        effective_shard_bytes = min(_file_size_bytes(max_shard_size),
                                    ARROW_SAFE_SHARD_BYTES)
        # The generator initially stores only paths, so Dataset.nbytes cannot
        # predict how large the embedded TIFF payload will become. Explicitly
        # derive the shard count from the source files and remain well below
        # Arrow's signed 32-bit binary/list offset limit.
        num_shards = min(len(dataset), max(
            1, math.ceil(source_payload_bytes / effective_shard_bytes)))
        effective_save_workers = min(
            workers if save_workers is None else save_workers, num_shards)
        save_options = {"num_shards": num_shards}
        if effective_save_workers > 1:
            save_options["num_proc"] = effective_save_workers
        dataset.save_to_disk(str(temporary / "arrow"), **save_options)
        index = arrow.write_index(dataset, temporary, [
            "name", "year", "split", "validation_axis", "minx", "miny",
            "source_run", "frame_count", "frame_blobs", "label_blob"])
        shard_count, arrow_bytes = arrow.shard_sizes(temporary)
        return arrow.finalize(temporary, output_dir, {
            "format": FORMAT,
            "schema_version": SCHEMA_VERSION,
            "dataset_name": dataset_name,
            "source_run": source_run,
            "input_manifest_mode": input_manifest_mode,
            "split_policy": split_policy,
            "coverage": coverage,
            "split_counts": {
                f"{split_name}/{axis}": int(count)
                for (split_name, axis), count in
                index.groupby(["split", "validation_axis"]).size().items()
            },
            "records": len(dataset),
            "arrow_shards": shard_count,
            "arrow_bytes": arrow_bytes,
            "max_shard_size": max_shard_size,
            "effective_max_shard_bytes": effective_shard_bytes,
            "source_payload_bytes": source_payload_bytes,
            "build_workers": workers,
            "save_workers": effective_save_workers,
            "build_seconds": time.monotonic() - started,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "storage": "Hugging Face Image(decode=False) with original GeoTIFF bytes",
            "source_tiffs_decoded_during_build": False,
            "metadata_columns": list(METADATA_COLUMNS),
            "source_selection": {
                key: (list(value) if isinstance(value, tuple) else value)
                for key in (
                    "zone", "years", "min_frames", "t_frames", "half_window_days")
                if (value := getattr(stack_dataset.config, key, None)) is not None
            },
        })


def load_local_dataset(path: Path):
    """Load local Arrow shards and validate the project-level manifest."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("format") != FORMAT or \
            manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported materialized dataset at {path}")
    return load_from_disk(str(path / "arrow")), manifest


def selected_rows(path: Path, *, names: Iterable[str] | None = None,
                  years: Iterable[int] | None = None) -> pd.DataFrame:
    """Select patch/year records locally without reading tensor payloads."""
    index = pd.read_parquet(Path(path) / "index.parquet")
    if names is not None:
        index = index[index.name.isin(set(names))]
    if years is not None:
        index = index[index.year.isin({int(year) for year in years})]
    return index.reset_index(drop=True)
