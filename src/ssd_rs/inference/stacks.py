"""Model input stacks for one (block, year) from manifest-frozen frames.

Rebuilds exactly what :class:`ssd_rs.training.data.StackDataset` fed the
model, at block-window size instead of patch size
(docs/inference_methodology.md §5.3):

- frames arrive chronologically from the frozen manifest (selection already
  applied the normative ``select_stack_frames`` + half-window rule at plan
  time — see :mod:`~ssd_rs.inference.manifest`);
- the evaluation-path stacking rules apply: no random truncation, centred
  padding at both ends, an explicit frame-validity mask;
- metadata channels reuse the training implementations (solar position,
  circular incidence mean, the same normalizations) with the window centre
  as the coordinate reference (§9.1 — the sub-patch offset this introduces
  is bounded by the §11 model-output comparison);
- reflectance is harmonized DN x 1e-4 as float32, matching the training
  read path; normalization by checkpoint statistics happens on the GPU in
  :mod:`~ssd_rs.inference.engine`, exactly like the training Assembler.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..config import BANDS
# The normative metadata implementation — import, don't paraphrase (§5.3).
from ..training.data import frame_metadata
from ..training.config import META_CHANNELS
from .config import InferenceConfig
from .grid import Block, Bounds
from .reader import GranuleSource, RawReader

if TYPE_CHECKING:
    from pyproj import Transformer


@dataclass
class BlockStack:
    """One assembled model input: the CPU product handed to the GPU queue."""

    block: Block
    year: int
    x: np.ndarray            # (T, 13, h, w) float32 reflectance @ 10 m
    metadata: np.ndarray     # (T, META_CHANNELS) float32
    frame_valid: np.ndarray  # (T,) bool — centred genuine-frame mask
    datatakes: list[str]     # dt_keys, chronological (provenance/QA)

    @property
    def frames(self) -> int:
        return int(self.frame_valid.sum())


def _window_centre_lonlat(block: Block, transformer: "Transformer") -> tuple[float, float]:
    left, bottom, right, top = block.window_bounds
    return transformer.transform((left + right) / 2, (bottom + top) / 2)


def lonlat_transformer(zone: int) -> "Transformer":
    import pyproj

    return pyproj.Transformer.from_crs(32600 + zone, 4326, always_xy=True)


def assemble_block_stack(
    block: Block,
    year: int,
    frames: pd.DataFrame,
    sources: dict[str, GranuleSource],
    granule_angles: dict[str, tuple[float, float] | None],
    reader: RawReader,
    config: InferenceConfig,
    incidence_fallback: tuple[float, float],
    decode_bounds: Bounds | None = None,
    consumers_per_granule: dict[str, int] | None = None,
) -> BlockStack:
    """Build the (T, 13, h, w) stack, metadata vectors and validity mask.

    ``frames`` holds this (block, year)'s manifest rows — chronological
    ``position``, ``dt_key``, ``timestamp`` and comma-joined ``ee_granules``.
    ``consumers_per_granule`` drives last-consumer cache eviction (§6).
    """
    if frames.empty:
        raise ValueError(f"no frames for block {block.name} year {year}")
    ordered = frames.sort_values("position")
    if list(ordered.position) != list(range(len(ordered))):
        raise ValueError(f"non-contiguous frame positions for {block.name}/{year}")
    if len(ordered) > config.t_frames:
        raise ValueError(f"{len(ordered)} frames exceed t_frames={config.t_frames}")

    anchor = pd.Timestamp(config.anchor_dates[year])
    transformer = lonlat_transformer(block.zone)
    lon, lat = _window_centre_lonlat(block, transformer)

    side = block.window_pixels
    x = np.zeros((config.t_frames, 13, side, side), dtype=np.float32)
    metadata = np.zeros((config.t_frames, META_CHANNELS), dtype=np.float32)
    frame_valid = np.zeros(config.t_frames, dtype=bool)
    pad = (config.t_frames - len(ordered)) // 2  # centred padding (eval path)

    datatakes = []
    for offset, row in enumerate(ordered.itertuples()):
        granule_ids = row.ee_granules.split(",")
        missing = [g for g in granule_ids if g not in sources]
        if missing:
            raise KeyError(f"manifest frame {row.dt_key} references granules "
                           f"absent from the object manifest: {missing}")
        frame_sources = [sources[g] for g in granule_ids]
        dn = reader.datatake_window(
            frame_sources, block.window_bounds,
            decode_bounds=decode_bounds,
            remaining_by_granule=consumers_per_granule)
        slot = pad + offset
        x[slot] = dn.astype(np.float32) * 1e-4
        angles = [granule_angles.get(g) for g in granule_ids]
        angles = [a for a in angles if a is not None]
        metadata[slot] = frame_metadata(
            pd.Timestamp(row.timestamp), anchor, angles,
            incidence_fallback, lon, lat)
        frame_valid[slot] = True
        datatakes.append(row.dt_key)
        if consumers_per_granule is not None and decode_bounds is not None:
            # this stack is one consumer of each referenced granule window
            for granule_id in granule_ids:
                for band in BANDS:
                    reader.consume_granule_window(
                        sources[granule_id], band, decode_bounds)

    return BlockStack(block=block, year=year, x=x, metadata=metadata,
                      frame_valid=frame_valid, datatakes=datatakes)


def frames_for(frames_table: pd.DataFrame, block_name: str,
               year: int) -> pd.DataFrame:
    selected = frames_table[(frames_table.block == block_name)
                            & (frames_table.year == year)]
    return selected.sort_values("position")
