"""PyTorch adapter for portable v3 Arrow datasets.

The durable schema lives in :mod:`ssd_rs.datasets.materialized`.  This module
contains the model-facing choices: TIFF decoding, spectral/label scaling,
temporal truncation, and symmetric padding to the configured stack depth.
"""
from __future__ import annotations

import io
import json
import random
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..datasets import hot, hot540, materialized
from ..datasets.schema import META_CHANNELS
from . import crops, data
from .config import TrainingConfig


def paired_year_index_pairs(
    index: pd.DataFrame,
    years: Sequence[int],
) -> list[tuple[int, int]]:
    """Return adjacent-year dataset positions for complete location pairs.

    Positions follow ``years`` order. Locations missing either year are
    excluded; duplicate location/year records fail closed because their
    pairing would be ambiguous.
    """
    years = tuple(map(int, years))
    if len(years) != 2 or years[0] == years[1]:
        raise ValueError("paired years must contain two distinct values")
    required = {"name", "year"}
    missing = required - set(index.columns)
    if missing:
        raise ValueError(f"paired index is missing columns: {sorted(missing)}")
    relevant_positions = np.flatnonzero(index["year"].isin(years).to_numpy())
    relevant = index.iloc[relevant_positions].copy()
    if relevant.duplicated(["name", "year"]).any():
        raise ValueError("paired index contains duplicate location/year records")
    lookup = {
        (str(row["name"]), int(row["year"])): int(position)
        for position, (_, row) in zip(relevant_positions, relevant.iterrows())
    }
    names_by_year = [
        set(relevant.loc[relevant["year"].eq(year), "name"].astype(str))
        for year in years
    ]
    complete = sorted(set.intersection(*names_by_year))
    return [
        (lookup[(name, years[0])], lookup[(name, years[1])])
        for name in complete
    ]


class PairedYearBatchSampler:
    """Shuffle complete location pairs while preserving adjacent year order."""

    def __init__(
        self,
        index: pd.DataFrame,
        *,
        years: Sequence[int],
        batch_size: int,
    ):
        if batch_size < 2 or batch_size % 2:
            raise ValueError("paired batch size must be positive and even")
        self.pairs = paired_year_index_pairs(index, years)
        if not self.pairs:
            raise ValueError("training index contains no complete year pairs")
        self.pairs_per_batch = batch_size // 2
        self.locations = len(self.pairs)

    def __iter__(self) -> Iterator[list[int]]:
        order = list(range(len(self.pairs)))
        random.shuffle(order)
        complete = (
            len(order) // self.pairs_per_batch * self.pairs_per_batch)
        for start in range(0, complete, self.pairs_per_batch):
            batch: list[int] = []
            for pair_index in order[start:start + self.pairs_per_batch]:
                batch.extend(self.pairs[pair_index])
            yield batch

    def __len__(self) -> int:
        return len(self.pairs) // self.pairs_per_batch


class MaterializedStackDataset(Dataset):
    """Read v3 embedded TIFF records with the same tensor contract as StackDataset."""

    def __init__(
        self,
        path: Path,
        config: TrainingConfig,
        *,
        split: str,
        train: bool,
        validation_axis: str | None = None,
        limit: int | None = None,
        nearest_frames: int | None = None,
        deterministic_crop_grid: int = 0,
        crop_size: int | None = None,
        crop_bank: Path | None = None,
        crop_bank_allows_subset: bool = False,
        years: Sequence[int] | None = None,
    ):
        if not split:
            raise ValueError("split must be non-empty")
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        if nearest_frames is not None and nearest_frames < 1:
            raise ValueError("nearest_frames must be positive")
        if deterministic_crop_grid < 0:
            raise ValueError("deterministic_crop_grid must be non-negative")
        if deterministic_crop_grid and crop_size is None:
            raise ValueError(
                "crop_size is required with deterministic_crop_grid")
        if crop_bank is not None and crop_size is None:
            raise ValueError("crop_size is required with crop_bank")
        if crop_bank is not None and deterministic_crop_grid:
            raise ValueError(
                "crop_bank and deterministic_crop_grid are mutually exclusive")
        if crop_bank is not None and (split != "train" or validation_axis is not None):
            raise ValueError("crop_bank is restricted to the training split")
        if crop_bank is not None and limit is not None:
            raise ValueError("crop_bank requires the complete training split")
        raw_manifest = json.loads((Path(path) / "manifest.json").read_text())
        if raw_manifest.get("format") == hot.FORMAT:
            arrow, manifest = hot.load_local_dataset(path)
        elif raw_manifest.get("format") == hot540.FORMAT:
            arrow, manifest = hot540.load_local_dataset(path)
        else:
            arrow, manifest = materialized.load_local_dataset(path)
        self.image_pixels = int(manifest.get("image_pixels", 120))
        self.label_pixels = int(manifest.get("label_pixels", 300))
        if self.image_pixels < 1 or self.label_pixels < 1:
            raise ValueError("dataset manifest contains invalid spatial dimensions")
        index = pd.read_parquet(Path(path) / "index.parquet")
        selected = index["split"].eq(split)
        if validation_axis is not None:
            selected &= index["validation_axis"].eq(validation_axis)
        if years is not None:
            selected &= index["year"].isin(tuple(map(int, years)))
        positions = np.flatnonzero(selected.to_numpy())
        if limit is not None:
            positions = positions[:limit]
        if not len(positions):
            qualifier = f"/{validation_axis}" if validation_axis else ""
            raise ValueError(f"dataset contains no {split}{qualifier} records")

        self.path = Path(path)
        self.config = config
        self.train = train
        self.crop_size = crop_size
        self.nearest_frames = nearest_frames
        self.manifest = manifest
        self.crop_offsets = None
        self.crop_window_sizes = None
        self.sample_weights = None
        self.crop_bank_summary = None
        if crop_bank is not None:
            crop_bank = Path(crop_bank)
            if not crop_bank.is_file():
                raise FileNotFoundError(crop_bank)
            bank = pd.read_parquet(crop_bank)
            required = {
                "name", "year", "crop_row", "crop_col", "stratum",
                "sample_weight",
            }
            missing = required - set(bank.columns)
            if missing:
                raise ValueError(
                    f"crop bank is missing columns: {sorted(missing)}")
            if bank.duplicated(
                    ["name", "year", "crop_row", "crop_col"]).any():
                raise ValueError("crop bank has duplicate record/offset rows")
            source = index.iloc[positions].copy()
            source["_arrow_position"] = positions
            merged = bank.merge(
                source, on=["name", "year"], how="left",
                validate="many_to_one", suffixes=("_bank", ""))
            if merged["_arrow_position"].isna().any():
                raise ValueError(
                    "crop bank contains records outside the training split")
            bank_keys = set(zip(bank.name, bank.year))
            source_keys = set(zip(source.name, source.year))
            if not crop_bank_allows_subset and bank_keys != source_keys:
                raise ValueError(
                    "crop bank must cover every training record")
            if not bank_keys:
                raise ValueError("crop bank contains no training records")
            offsets = merged[["crop_row", "crop_col"]].to_numpy(dtype=np.int64)
            window_sizes = (
                merged["crop_window_size"].to_numpy(dtype=np.int64)
                if "crop_window_size" in merged
                else np.full(len(merged), int(crop_size), dtype=np.int64)
            )
            if (window_sizes < int(crop_size)).any():
                raise ValueError("crop bank windows must be at least the crop size")
            if (offsets < 0).any() or (
                    offsets + window_sizes[:, None] > self.label_pixels).any():
                raise ValueError("crop bank contains out-of-bounds offsets")
            weights = merged["sample_weight"].to_numpy(dtype=np.float64)
            if not np.isfinite(weights).all() or (weights <= 0).any():
                raise ValueError(
                    "crop bank sample weights must be finite and positive")
            arrow_positions = merged["_arrow_position"].astype(int).to_list()
            self.index = merged.reset_index(drop=True)
            self.arrow = arrow.select(arrow_positions)
            self.crop_offsets = [tuple(map(int, offset)) for offset in offsets]
            self.crop_window_sizes = window_sizes.tolist()
            self.sample_weights = weights
            self.crop_bank_summary = {
                "path": str(crop_bank),
                "rows": len(merged),
                "records": len(bank_keys),
                "allows_subset": bool(crop_bank_allows_subset),
                "randomized_windows": int(
                    (window_sizes > int(crop_size)).sum()),
                "stratum_counts": {
                    str(key): int(value)
                    for key, value in merged.stratum.value_counts().items()
                },
                "weight_mass": {
                    str(key): float(value)
                    for key, value in
                    merged.groupby("stratum").sample_weight.sum().items()
                },
            }
        else:
            self.index = index.iloc[positions].reset_index(drop=True)
            self.arrow = arrow.select(positions.tolist())
        if deterministic_crop_grid:
            self.crop_offsets = [
                crops.deterministic_grid_offset(
                    f"{row['name']}/{int(row['year'])}",
                    size=self.label_pixels,
                    crop=int(crop_size),
                    grid_size=deterministic_crop_grid,
                    seed=config.seed,
                )
                for _, row in self.index.iterrows()
            ]

    def __len__(self) -> int:
        return len(self.arrow)

    @staticmethod
    def _decode(image: dict) -> np.ndarray:
        payload = image.get("bytes")
        if payload is None:
            raise ValueError(
                "v3 datasets must embed TIFF bytes; path-only Image values are not portable")
        return data._tiff_array_and_tags(io.BytesIO(payload))[0]

    def __getitem__(self, index: int):
        record = self.arrow[int(index)]
        frames = record["frames"]
        metadata = np.asarray(record["metadata"], dtype=np.float32)
        if len(frames) != int(record["frame_count"]) or metadata.shape != (
                len(frames), META_CHANNELS):
            raise ValueError(f"invalid frame/metadata lengths in record {index}")

        start, stop = 0, len(frames)
        if self.nearest_frames is not None:
            selected = materialized.nearest_frame_indices(
                metadata, self.nearest_frames)
            frames = [frames[position] for position in selected]
            metadata = metadata[selected]
        elif self.train and len(frames) > 4:
            start = random.randint(0, len(frames) // 4)
            stop -= random.randint(0, len(frames) // 4)
            frames = frames[start:stop]
            metadata = metadata[start:stop]
        if len(frames) > self.config.t_frames:
            raise ValueError(
                f"record has {len(frames)} frames but t_frames={self.config.t_frames}")

        x = torch.zeros(
            self.config.t_frames, 13, self.image_pixels, self.image_pixels
        )
        m = torch.zeros(self.config.t_frames, META_CHANNELS)
        valid = torch.zeros(self.config.t_frames, dtype=torch.bool)
        pad = (self.config.t_frames - len(frames)) // 2
        for offset, image in enumerate(frames):
            bands = self._decode(image)
            x[pad + offset] = torch.from_numpy(
                bands[:13].astype(np.float32) * 1e-4)
        m[pad:pad + len(frames)] = torch.from_numpy(metadata.copy())
        valid[pad:pad + len(frames)] = True

        label = self._decode(record["label"]).astype(np.float32)
        if self.manifest["format"] in {hot.FORMAT, hot540.FORMAT}:
            if label.shape[0] != 4:
                raise ValueError("dated HOT targets must have four bands")
            y = torch.from_numpy(np.stack([
                label[0] / 10000.0,
                label[1] / 10000.0,
                label[2] / 100.0,
                label[3] / 10000.0,
            ]))
        else:
            y = torch.from_numpy(np.stack([
                label[2] / 10000.0,
                label[0] / 10000.0,
                label[1] / 100.0,
            ]))
        sample = (x, m, y, valid)
        if self.crop_offsets is not None:
            row, col = self.crop_offsets[int(index)]
            window_size = (
                self.crop_window_sizes[int(index)]
                if self.crop_window_sizes is not None
                else int(self.crop_size)
            )
            slack = int(window_size) - int(self.crop_size)
            if slack > 0:
                row += random.randint(0, slack)
                col += random.randint(0, slack)
            return (*sample, torch.tensor(
                (row, col), dtype=torch.int64))
        return sample
