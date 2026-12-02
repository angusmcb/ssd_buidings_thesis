"""The streaming inference worker (docs/inference_methodology.md §2, §6).

Asynchronous CPU producers assemble block stacks from manifest-frozen raw
objects and feed a bounded queue; the GPU consumer normalizes with the
CHECKPOINT's band statistics (never recomputed from inference geography,
§5.3), upsamples the whole halo window to 4 m exactly like the training
Assembler, runs the model once per (block, year), hard-crops the core and
writes a Cloud-Optimized GeoTIFF (§9).

Work is owned per shard: one worker per shard writes that shard's state
parquet, so concurrent workers on disjoint shards never overwrite shared
state (§7). Terminal statuses (``written``/``empty``) are trusted on resume;
errors retry on the next run. Deleting the local cache changes nothing —
outputs are reproduced from the manifests alone (§11 operational tests).
"""
from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .. import gcs
from ..config import BANDS
from ..training.config import META_CHANNELS
from ..training.model import OBTStudent
from .config import InferenceConfig, shard_state_blob
from .grid import Block, Shard, shard_of
from .manifest import load_run, load_shard_manifests, resolve_checkpoint
from .outputs import upload_block, write_block_products
from .reader import GranuleSource, RawReader
from .stacks import BlockStack, assemble_block_stack, frames_for

if TYPE_CHECKING:
    from google.cloud.storage import Bucket

TERMINAL_STATUSES = {"written", "empty"}
OUTPUT_UPSAMPLE = 2.5  # 10 m imagery -> 4 m outputs, as in training
# HRNet downsamples the stem-output feature map to 1/8 across its four
# stages; with the standard (non-stride1) stem the stem itself adds 1/4, so
# the model input side must be divisible by 32 (8 for a stride1 stem) or the
# branch-fusion up/down-sampling disagrees by a pixel. Training always fed a
# 128-crop, so this never surfaced there; block windows are arbitrary, so the
# input is padded up to this multiple and the output cropped back. The pad
# lands beyond the halo, so it never affects a written core pixel (§9.1).
SIZE_MULTIPLE = 32


class InferenceModel:
    """A trained OBT student rebuilt exactly from its checkpoint."""

    def __init__(self, model: OBTStudent, band_mean: torch.Tensor,
                 band_std: torch.Tensor, count_cell_area_factor: float,
                 device: torch.device, checkpoint_config: dict):
        self.model = model
        self.device = device
        self.band_mean = band_mean.to(device)[None, None, :, None, None]
        self.band_std = band_std.to(device)[None, None, :, None, None]
        self.count_cell_area_factor = count_cell_area_factor
        self.checkpoint_config = checkpoint_config

    @classmethod
    def from_checkpoint(cls, path: Path,
                        device: torch.device | None = None) -> "InferenceModel":
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(path, map_location="cpu", weights_only=False)
        saved = state["config"]
        if saved.get("meta_channels") != META_CHANNELS \
                or not saved.get("masked_temporal"):
            raise ValueError(
                "checkpoint input contract does not match this code "
                f"(meta_channels={saved.get('meta_channels')}, "
                f"masked_temporal={saved.get('masked_temporal')})")
        # T is not stored explicitly; every fusion module's depth-wise conv
        # kernel spans exactly the frame axis.
        t_frames = state["model_state"]["fuse.0.dw.weight"].shape[-1]
        model = OBTStudent(
            T=t_frames, backbone=saved["backbone"], stride1=saved["stride1"],
            fusion=saved["fusion"], pretrained=False,
            count_target_scale=saved["count_target_scale"],
            geometry_auxiliary_heads=saved.get(
                "geometry_auxiliary_heads", False),
            high_resolution_decoder=saved.get(
                "high_resolution_decoder", False),
        )
        model.load_state_dict(state["model_state"])
        model.eval().to(device)
        print(f"loaded checkpoint {path} (T={t_frames}, "
              f"fusion={saved['fusion']}, stride1={saved['stride1']}, "
              f"optimizer step {state.get('optimizer_step', '?')})")
        return cls(
            model,
            torch.tensor(saved["band_mean"], dtype=torch.float32),
            torch.tensor(saved["band_std"], dtype=torch.float32).clamp_min(1e-6),
            float(saved["count_cell_area_factor"]),
            device, dict(saved),
        )

    @property
    def t_frames(self) -> int:
        return self.model.T

    def predict_window(self, stack: BlockStack) -> dict[str, np.ndarray]:
        """Predict the WHOLE 4 m window; the caller crops the core (§9.1)."""
        device = self.device
        with torch.no_grad():
            x = torch.from_numpy(stack.x)[None].to(device, non_blocking=True)
            valid = torch.from_numpy(stack.frame_valid)[None].to(device)
            metadata = torch.from_numpy(stack.metadata)[None].to(device)
            # Same order as the training Assembler: normalize at native 10 m,
            # zero padded frames, THEN bilinear-upsample to the 4 m grid.
            x = (x - self.band_mean) / self.band_std
            x = torch.where(valid[:, :, None, None, None], x, torch.zeros_like(x))
            frames, native = x.shape[1], x.shape[-1]
            output_side = int(round(native * OUTPUT_UPSAMPLE))
            x = F.interpolate(
                x.reshape(frames, 13, native, native), size=(output_side, output_side),
                mode="bilinear", align_corners=False,
            ).reshape(1, frames, 13, output_side, output_side)
            planes = metadata[:, :, :, None, None].expand(
                1, frames, META_CHANNELS, output_side, output_side)
            model_input = torch.cat([x, planes], 2)
            # Pad the input side up to SIZE_MULTIPLE (reflection, so the padded
            # rows/cols carry plausible context rather than a hard zero edge),
            # run, then crop the output back to the true window.
            pad = (-output_side) % SIZE_MULTIPLE
            if pad:
                channels = model_input.shape[2]
                model_input = F.pad(
                    model_input.reshape(frames, channels, output_side, output_side),
                    (0, pad, 0, pad), mode="reflect",
                ).reshape(1, frames, channels, output_side + pad, output_side + pad)
            with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                out = self.model(model_input, valid)
            window = slice(0, output_side)
            return {
                "presence": torch.sigmoid(
                    out["presence"].float())[0, 0, window, window].cpu().numpy(),
                "count": (out["count"].float()[0, 0, window, window]
                          * self.count_cell_area_factor).cpu().numpy(),
                "height": out["height"].float()[0, 0, window, window].cpu().numpy(),
            }


def verified_model(bucket: "Bucket", config: InferenceConfig, manifest: dict,
                   device: torch.device | None = None) -> InferenceModel:
    """Load the run's checkpoint, verifying the manifest's sha256 (§7).

    Downloads exactly the URI run.json pinned at planning time — never
    re-resolving the best/final preference order, which may have moved to a
    newer checkpoint since."""
    import dataclasses

    pinned = dataclasses.replace(config, checkpoint_run=None,
                                 checkpoint_uri=manifest["checkpoint"]["uri"])
    resolved = resolve_checkpoint(bucket, pinned)
    frozen = manifest["checkpoint"]["sha256"]
    if resolved["sha256"] != frozen:
        raise ValueError(
            f"checkpoint checksum mismatch: run.json pins {frozen}, "
            f"downloaded {resolved['sha256']} — the pinned object has been "
            "rewritten (or the local copy is corrupt; delete "
            f"{resolved['local_path']} to re-download). Refusing to run")
    return InferenceModel.from_checkpoint(Path(resolved["local_path"]), device)


# ------------------------------------------------------------- shard worker

@dataclass
class WorkItem:
    block: Block
    year: int


def build_sources(granules: pd.DataFrame,
                  objects: pd.DataFrame) -> dict[str, GranuleSource]:
    """GranuleSource per EE granule id from the shard's frozen tables."""
    sources = {}
    grouped = dict(iter(objects.groupby("ee_granule")))
    for row in granules.itertuples():
        rows = grouped.get(row.ee_granule)
        if rows is None:
            raise KeyError(f"granule {row.ee_granule} has no resolved objects")
        bands = {r.band: (r.object_name, int(r.generation))
                 for r in rows.itertuples() if r.kind == "band"}
        product_metadata = [(r.object_name, int(r.generation))
                            for r in rows.itertuples()
                            if r.kind == "product_metadata"]
        if len(bands) != 13 or len(product_metadata) != 1:
            raise ValueError(f"granule {row.ee_granule}: incomplete object "
                             f"manifest ({len(bands)} bands)")
        sources[row.ee_granule] = GranuleSource(
            ee_granule=row.ee_granule, product_id=row.product_id,
            granule_id=row.granule_id, band_objects=bands,
            product_metadata_object=product_metadata[0])
    return sources


def granule_angle_table(granules: pd.DataFrame) -> dict[str, tuple[float, float] | None]:
    angles: dict[str, tuple[float, float] | None] = {}
    for row in granules.itertuples():
        if pd.isna(row.incidence_azimuth) or pd.isna(row.incidence_zenith):
            angles[row.ee_granule] = None  # training-time fallback applies
        else:
            angles[row.ee_granule] = (float(row.incidence_azimuth),
                                      float(row.incidence_zenith))
    return angles


def _load_state(bucket: "Bucket", config: InferenceConfig,
                shard_name: str) -> dict[tuple[str, int], dict]:
    table = gcs.read_parquet(bucket, shard_state_blob(config.run_name, shard_name))
    if table is None:
        return {}
    table = table[table.status.isin(TERMINAL_STATUSES)]  # errors retry
    return {(row.block, int(row.year)): row._asdict()
            for row in table.itertuples(index=False)}


def _save_state(bucket: "Bucket", config: InferenceConfig, shard_name: str,
                state: dict[tuple[str, int], dict]) -> None:
    if state:
        gcs.write_parquet(bucket, pd.DataFrame(list(state.values())),
                          shard_state_blob(config.run_name, shard_name))


def run_shard(bucket: "Bucket", config: InferenceConfig, manifest: dict,
              shard: Shard, blocks: list[Block],
              model: InferenceModel, *, stage_dir: Path | None = None,
              persist_state: bool = True) -> dict:
    """Predict every (block, year) of one shard, resumably."""
    tables = load_shard_manifests(bucket, config, shard.name)
    frames_table, granules = tables["frames"], tables["granules"]
    sources = build_sources(granules, tables["objects"])
    angles = granule_angle_table(granules)
    incidence_fallback = tuple(manifest["incidence_fallback"])
    if stage_dir is None:
        reader = RawReader(config)
    else:
        from .staging import StagedReader

        reader = StagedReader(config, stage_dir)
        if reader.stage_metadata.get("run_name") != config.run_name \
                or reader.stage_metadata.get("shard") != shard.name:
            raise ValueError("stage pack does not match the requested run/shard")
    state = _load_state(bucket, config, shard.name) if persist_state else {}

    work: list[WorkItem] = []
    for block in blocks:  # spatial order; years inner so acquisitions reuse (§6)
        for year in config.years:
            if (block.name, year) in state:
                continue
            work.append(WorkItem(block, year))
    print(f"shard {shard.name}: {len(work)} stacks to predict "
          f"({len(state)} already terminal)")
    if not work:
        return {"shard": shard.name, "done": 0, "skipped": len(state)}

    # Remaining-consumer counts drive last-consumer cache eviction (§6).
    consumers: dict[str, int] = {}
    pending_frames: dict[tuple[str, int], pd.DataFrame] = {}
    for item in work:
        frame_rows = frames_for(frames_table, item.block.name, item.year)
        pending_frames[(item.block.name, item.year)] = frame_rows
        for joined in frame_rows.ee_granules:
            for granule_id in joined.split(","):
                consumers[granule_id] = consumers.get(granule_id, 0) + 1

    stack_queue: "queue.Queue" = queue.Queue(maxsize=config.queue_depth)
    work_iterator = iter(work)
    iterator_lock = threading.Lock()
    decode_bounds = shard.screen_bounds

    if config.fetch_mode == "window" and stage_dir is None:
        prefetch_jobs = [
            (sources[granule_id], band)
            for granule_id in sorted(consumers)
            for band in BANDS
        ]
        print(
            f"prefetching {len(prefetch_jobs)} unique granule-band windows "
            f"with {config.producer_workers} workers",
            flush=True,
        )

        def prefetch(job) -> None:
            source, band = job
            reader.decoded_granule_window(
                source, band, decode_bounds,
                remaining=consumers[source.ee_granule],
            )

        with ThreadPoolExecutor(config.producer_workers) as pool:
            for completed, _ in enumerate(pool.map(prefetch, prefetch_jobs), 1):
                if completed % 100 == 0 or completed == len(prefetch_jobs):
                    print(
                        f"  prefetched {completed}/{len(prefetch_jobs)} | "
                        f"cache {reader.cache.total_bytes / 2**30:.1f} GiB",
                        flush=True,
                    )

    def produce() -> None:
        while True:
            with iterator_lock:
                item = next(work_iterator, None)
            if item is None:
                stack_queue.put(None)
                return
            frame_rows = pending_frames[(item.block.name, item.year)]
            if frame_rows.empty:
                stack_queue.put((item, "empty", None))
                continue
            try:
                stack = assemble_block_stack(
                    item.block, item.year, frame_rows, sources, angles,
                    reader, config, incidence_fallback,
                    decode_bounds=decode_bounds,
                    consumers_per_granule=consumers)
                stack_queue.put((item, "ok", stack))
            except Exception as error:  # keep the shard going; errors retry
                stack_queue.put((item, f"error:{type(error).__name__}", error))

    producers = [threading.Thread(target=produce, daemon=True)
                 for _ in range(config.producer_workers)]
    for thread in producers:
        thread.start()

    summary = {"shard": shard.name, "written": 0, "empty": 0, "errors": 0}
    finished_producers = 0
    processed = 0
    last_flush = time.monotonic()
    output_tags = {
        "RUN": config.run_name,
        "CHECKPOINT_SHA256": manifest["checkpoint"]["sha256"],
        "COUNT_CELL_AREA_FACTOR": str(model.count_cell_area_factor),
    }
    while finished_producers < len(producers):
        entry = stack_queue.get()
        if entry is None:
            finished_producers += 1
            continue
        item, status, payload = entry
        started = time.monotonic()
        record = {"block": item.block.name, "year": item.year,
                  "status": status, "frames": 0,
                  "presence_blob": "", "count_blob": "",
                  "presence_sha256": "", "count_sha256": "", "seconds": 0.0,
                  "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "error": ""}
        if status == "ok":
            stack: BlockStack = payload
            try:
                outputs = model.predict_window(stack)
                core = item.block.core_slice
                products = write_block_products(
                    config, item.block, item.year,
                    outputs["presence"][core], outputs["count"][core],
                    stack.frames, output_tags)
                record.update(status="written", frames=stack.frames,
                              presence_sha256=products["presence"][1],
                              count_sha256=products["count"][1])
                if config.upload_outputs:
                    for product, (path, _) in products.items():
                        record[f"{product}_blob"] = upload_block(
                            bucket, config, path, item.block.zone,
                            item.year, item.block.name, product)
                summary["written"] += 1
            except Exception as error:
                record.update(status=f"error:{type(error).__name__}",
                              error=str(error)[:500])
                summary["errors"] += 1
        elif status == "empty":
            # no accepted frames for this (block, year); §9.2's QA story is
            # the state row — there is no imagery to predict from
            record["status"] = "empty"
            summary["empty"] += 1
        else:
            record["error"] = str(payload)[:500]
            summary["errors"] += 1
        if record["status"].startswith("error:"):
            print(
                f"ERROR {item.block.name}/{item.year} {record['status']}: "
                f"{record['error']}",
                flush=True,
            )
        record["seconds"] = round(time.monotonic() - started, 2)
        if record["status"] in TERMINAL_STATUSES:
            state[(item.block.name, item.year)] = record
        processed += 1
        if processed % 5 == 0 or time.monotonic() - last_flush > 300:
            if persist_state:
                _save_state(bucket, config, shard.name, state)
            last_flush = time.monotonic()
            print(f"  {processed}/{len(work)} | {summary} | "
                  f"cache {reader.cache.total_bytes / 2**30:.1f} GiB", flush=True)
    if persist_state:
        _save_state(bucket, config, shard.name, state)
    print(f"shard {shard.name} done: {summary}")
    return summary


def run_worker(bucket: "Bucket", run_name: str,
               shard_names: list[str] | None = None,
               cache_dir: Path | None = None,
               device: torch.device | None = None,
               output_dir: Path | None = None,
               upload_outputs: bool | None = None,
               stage_root: Path | None = None,
               persist_state: bool = True,
               producer_workers: int | None = None) -> list[dict]:
    """Process shards of a planned run (all, or an explicit assignment so
    several workers can split a run without sharing mutable state).
    ``output_dir``/``upload_outputs`` are per-worker execution details, not
    part of the frozen run identity."""
    from .manifest import planned_shards

    config, manifest = load_run(bucket, run_name, cache_dir)
    if producer_workers is not None:
        if producer_workers < 1:
            raise ValueError("producer_workers must be at least one")
        config.producer_workers = producer_workers
    if output_dir is not None:
        config.output_dir = output_dir
    if upload_outputs is not None:
        config.upload_outputs = upload_outputs
    block_table = planned_shards(bucket, config)
    by_shard = dict(iter(block_table.groupby("shard")))
    if shard_names is None:
        shard_names = sorted(by_shard)
    missing = [name for name in shard_names if name not in by_shard]
    if missing:
        raise KeyError(f"shards not in run {run_name!r}: {missing}")

    model = verified_model(bucket, config, manifest, device)
    if model.t_frames != config.t_frames:
        raise ValueError(f"checkpoint stack depth {model.t_frames} != "
                         f"planned t_frames {config.t_frames}")
    summaries = []
    for shard_name in shard_names:
        rows = by_shard[shard_name]
        blocks = [Block(int(row.zone), int(row.minx), int(row.miny),
                        config.core_m, config.halo_m)
                  for row in rows.itertuples()]
        blocks.sort(key=lambda b: (-b.miny, b.minx))
        shard = shard_of(blocks[0], config)
        stage_dir = stage_root / shard_name if stage_root is not None else None
        summaries.append(run_shard(
            bucket, config, manifest, shard, blocks, model,
            stage_dir=stage_dir, persist_state=persist_state))
    return summaries
