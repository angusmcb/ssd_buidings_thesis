"""CPU-first native-window staging for inference shards.

The staging artifact contains the exact manifest-frozen, native-resolution
``uint16`` windows that :class:`~ssd_rs.inference.reader.RawReader` would have
decoded from public Sentinel-2 JP2 objects.  It deliberately does *not* contain
harmonized, replicated, normalized, or otherwise resampled model tensors.

One CPU job writes a deterministic tar plus a JSON ready record to shared
scratch.  A later GPU job verifies the tar checksum, extracts it to node-local
scratch, and uses :class:`StagedReader` without any spectral network reads.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..config import BANDS
from .config import InferenceConfig, shard_state_blob
from .engine import build_sources
from .grid import Block, Bounds, shard_of
from .manifest import load_run, load_shard_manifests, planned_shards
from .products import ProductMetadata
from .reader import GranuleSource, RawReader

if TYPE_CHECKING:
    from google.cloud.storage import Bucket

STAGE_FORMAT_VERSION = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def window_id(source: GranuleSource, band: str, bounds: Bounds) -> str:
    """Stable, filename-safe identity for one staged native window."""
    object_name, generation = source.band_objects[band]
    record = {
        "band": band,
        "bounds": list(bounds),
        "ee_granule": source.ee_granule,
        "generation": int(generation),
        "object_name": object_name,
    }
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    info.mode = 0o644
    return info


def _create_tar(source: Path, destination: Path) -> None:
    with tarfile.open(destination, "w", format=tarfile.PAX_FORMAT) as archive:
        archive.add(source / "metadata.json", arcname="metadata.json",
                    filter=_tar_filter)
        for path in sorted((source / "windows").glob("*.npy")):
            archive.add(path, arcname=f"windows/{path.name}",
                        filter=_tar_filter)


def _safe_extract(archive: tarfile.TarFile, destination: Path) -> None:
    root = destination.resolve()
    for member in archive.getmembers():
        target = (destination / member.name).resolve()
        if target != root and root not in target.parents:
            raise ValueError(f"unsafe stage member: {member.name!r}")
        if not member.isfile():
            raise ValueError(f"stage member is not a regular file: {member.name!r}")
    archive.extractall(destination, filter="data")


def stage_shard(bucket: "Bucket", run_name: str, shard_name: str,
                stage_root: Path, work_root: Path, workers: int) -> dict:
    """Decode and atomically publish one native-window shard pack."""
    if workers < 1:
        raise ValueError("workers must be at least one")
    config, _ = load_run(bucket, run_name, work_root / "manifest-cache")
    block_table = planned_shards(bucket, config)
    rows = block_table[block_table.shard == shard_name]
    if rows.empty:
        raise KeyError(f"shard {shard_name!r} is not in run {run_name!r}")
    blocks = [Block(int(row.zone), int(row.minx), int(row.miny),
                    config.core_m, config.halo_m)
              for row in rows.itertuples()]
    shard = shard_of(blocks[0], config)
    if shard.name != shard_name:
        raise ValueError(f"derived shard {shard.name!r} != {shard_name!r}")

    tables = load_shard_manifests(bucket, config, shard_name)
    sources = build_sources(tables["granules"], tables["objects"])
    used_granules = sorted({granule
                            for joined in tables["frames"].ee_granules
                            for granule in joined.split(",")})
    missing = [granule for granule in used_granules if granule not in sources]
    if missing:
        raise KeyError(f"frame manifest references missing granules: {missing}")

    stage_root.mkdir(parents=True, exist_ok=True)
    ready_path = stage_root / f"{shard_name}.json"
    tar_path = stage_root / f"{shard_name}.tar"
    if ready_path.exists() and tar_path.exists():
        ready = json.loads(ready_path.read_text())
        if ready.get("sha256") == _sha256(tar_path):
            print(f"stage {shard_name}: verified existing pack, skipping")
            return ready
        raise ValueError(f"existing stage pack fails checksum: {tar_path}")

    workspace = work_root / shard_name
    if workspace.exists():
        shutil.rmtree(workspace)
    windows_dir = workspace / "windows"
    windows_dir.mkdir(parents=True)

    stage_config = InferenceConfig(**{
        **asdict(config),
        "cache_dir": work_root / "reader-cache",
        "producer_workers": workers,
    })
    reader = RawReader(stage_config)
    bounds = shard.screen_bounds
    jobs = [(sources[granule], band)
            for granule in used_granules for band in BANDS]
    started = time.monotonic()

    def decode(job: tuple[GranuleSource, str]) -> dict:
        source, band = job
        array = reader.read_band_window(source, band, bounds)
        identifier = window_id(source, band, bounds)
        path = windows_dir / f"{identifier}.npy"
        temporary = path.with_suffix(".npy.part")
        with temporary.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
        temporary.replace(path)
        object_name, generation = source.band_objects[band]
        return {
            "id": identifier,
            "ee_granule": source.ee_granule,
            "band": band,
            "object_name": object_name,
            "generation": int(generation),
            "shape": list(array.shape),
            "bytes": int(array.nbytes),
        }

    records = []
    print(f"staging {len(jobs)} native windows for {shard_name} "
          f"with {workers} workers", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for completed, record in enumerate(pool.map(decode, jobs), 1):
            records.append(record)
            if completed % 100 == 0 or completed == len(jobs):
                print(f"  staged {completed}/{len(jobs)}", flush=True)

    products = {}
    for granule in used_granules:
        source = sources[granule]
        metadata = reader.product_metadata(source)
        products[source.product_id] = {
            "quantification": metadata.quantification,
            "radio_offsets": metadata.radio_offsets,
            "nodata_dn": metadata.nodata_dn,
            "processing_baseline": metadata.processing_baseline,
        }

    metadata = {
        "format_version": STAGE_FORMAT_VERSION,
        "run_name": run_name,
        "shard": shard_name,
        "bounds": list(bounds),
        "windows": sorted(records, key=lambda row: (row["ee_granule"], row["band"])),
        "products": products,
    }
    (workspace / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True))

    local_tar = work_root / f"{shard_name}.tar"
    local_tar.unlink(missing_ok=True)
    _create_tar(workspace, local_tar)
    digest = _sha256(local_tar)
    temporary_tar = stage_root / f".{shard_name}.{os.getpid()}.tar.part"
    shutil.copyfile(local_tar, temporary_tar)
    temporary_tar.replace(tar_path)
    ready = {
        "format_version": STAGE_FORMAT_VERSION,
        "run_name": run_name,
        "shard": shard_name,
        "sha256": digest,
        "tar_bytes": tar_path.stat().st_size,
        "native_array_bytes": sum(row["bytes"] for row in records),
        "windows": len(records),
        "workers": workers,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    temporary_ready = stage_root / f".{shard_name}.{os.getpid()}.json.part"
    temporary_ready.write_text(json.dumps(ready, indent=2, sort_keys=True))
    temporary_ready.replace(ready_path)  # ready marker is published last
    shutil.rmtree(workspace)
    local_tar.unlink(missing_ok=True)
    print(json.dumps(ready, sort_keys=True), flush=True)
    return ready


def extract_stage(tar_path: Path, ready_path: Path, destination: Path) -> dict:
    """Verify and safely extract one stage pack to node-local storage."""
    ready = json.loads(ready_path.read_text())
    actual = _sha256(tar_path)
    if actual != ready.get("sha256"):
        raise ValueError(f"stage checksum mismatch: {actual} != {ready.get('sha256')}")
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    with tarfile.open(tar_path, "r") as archive:
        _safe_extract(archive, destination)
    metadata = json.loads((destination / "metadata.json").read_text())
    for field in ("format_version", "run_name", "shard"):
        if metadata.get(field) != ready.get(field):
            raise ValueError(f"stage {field} mismatch")
    expected = {f"{row['id']}.npy" for row in metadata["windows"]}
    actual_names = {path.name for path in (destination / "windows").glob("*.npy")}
    if actual_names != expected:
        raise ValueError("stage window inventory mismatch")
    return ready


def verify_local_outputs(bucket: "Bucket", run_name: str, shard_name: str,
                         output_root: Path) -> dict:
    """Compare staged-run local products with the durable reference hashes."""
    from .. import gcs
    from .outputs import block_output_path

    config, _ = load_run(bucket, run_name, output_root / "manifest-cache")
    config.output_dir = output_root
    state = gcs.read_parquet(bucket, shard_state_blob(run_name, shard_name))
    if state is None:
        raise FileNotFoundError(f"missing durable state for {shard_name}")
    written = state[state.status == "written"]
    mismatches = []
    total_bytes = 0
    for row in written.itertuples():
        for product in ("presence", "count"):
            path = block_output_path(
                config, config.zone, int(row.year), row.block, product)
            expected = getattr(row, f"{product}_sha256")
            if not path.exists():
                mismatches.append(f"missing:{path}")
                continue
            total_bytes += path.stat().st_size
            actual = _sha256(path)
            if actual != expected:
                mismatches.append(f"sha256:{path}:{actual}!={expected}")
    result = {
        "run_name": run_name,
        "shard": shard_name,
        "written_stacks": len(written),
        "verified_products": len(written) * 2 - len(mismatches),
        "output_bytes": total_bytes,
        "mismatches": len(mismatches),
    }
    print(json.dumps(result, sort_keys=True), flush=True)
    if mismatches:
        raise ValueError("local staged outputs differ: " + "; ".join(mismatches[:5]))
    return result


class StagedReader(RawReader):
    """RawReader-compatible access to an extracted native-window pack."""

    def __init__(self, config: InferenceConfig, stage_dir: Path):
        super().__init__(config)
        self.stage_dir = stage_dir
        self.stage_metadata = json.loads((stage_dir / "metadata.json").read_text())
        if self.stage_metadata.get("format_version") != STAGE_FORMAT_VERSION:
            raise ValueError("unsupported stage format")
        self.stage_bounds = tuple(self.stage_metadata["bounds"])
        self._staged_products = {
            product_id: ProductMetadata(**record)
            for product_id, record in self.stage_metadata["products"].items()
        }

    def product_metadata(self, source: GranuleSource) -> ProductMetadata:
        try:
            return self._staged_products[source.product_id]
        except KeyError as error:
            raise KeyError(f"product {source.product_id!r} is absent from stage") from error

    def decoded_granule_window(self, source: GranuleSource, band: str,
                               bounds: Bounds,
                               remaining: int | None = None) -> np.ndarray:
        if tuple(bounds) != self.stage_bounds:
            raise ValueError(f"requested staged bounds {bounds} != {self.stage_bounds}")
        key = ("staged", source.ee_granule, band, tuple(bounds))

        def load() -> tuple[np.ndarray, int]:
            path = self.stage_dir / "windows" / f"{window_id(source, band, bounds)}.npy"
            if not path.exists():
                raise FileNotFoundError(f"missing staged window: {path.name}")
            # The inference cache can retain thousands of windows until their
            # last consumer completes.  A memmap keeps one descriptor open per
            # retained window and exhausts the usual Slurm soft limit (1024)
            # well before a dense shard is processed.  Each staged window is
            # small enough to load eagerly; the existing byte-bounded cache
            # still controls aggregate resident memory.
            return np.load(path, allow_pickle=False), 0

        try:
            return self.cache.get_or_create(key, load, remaining=remaining)
        finally:
            self.cache.unpin(key)

    def consume_granule_window(self, source: GranuleSource, band: str,
                               bounds: Bounds) -> None:
        self.cache.consume(("staged", source.ee_granule, band, tuple(bounds)))
