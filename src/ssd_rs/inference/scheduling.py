"""Deterministic shard bundles for Slurm inference arrays.

One inference worker must own an entire shard because the shard has one mutable
state parquet. Bundles may contain several whole shards so model/container
startup is amortized without introducing shared writers.
"""
from __future__ import annotations

import math

import pandas as pd


def bundle_shards(block_table: pd.DataFrame,
                  target_blocks: int) -> list[list[str]]:
    """Balance whole shards into approximately ``target_blocks`` per bundle.

    Largest-processing-time-first assignment keeps boundary shards from
    producing a long tail. Ties and final bundle order are deterministic.
    """
    if target_blocks < 1:
        raise ValueError("target_blocks must be at least 1")
    missing = {"block", "shard"} - set(block_table.columns)
    if missing:
        raise ValueError(f"block table lacks columns: {sorted(missing)}")
    if block_table.empty:
        raise ValueError("block table is empty")
    if block_table.block.duplicated().any():
        raise ValueError("block table contains duplicate blocks")

    counts = block_table.groupby("shard").size().to_dict()
    bundle_count = max(1, math.ceil(len(block_table) / target_blocks))
    bundles: list[tuple[list[str], int]] = [([], 0) for _ in range(bundle_count)]
    for shard, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        index = min(range(bundle_count), key=lambda value: (bundles[value][1], value))
        names, load = bundles[index]
        names.append(str(shard))
        bundles[index] = (names, load + int(count))

    result = [sorted(names) for names, _ in bundles if names]
    return sorted(result, key=lambda names: names[0])
