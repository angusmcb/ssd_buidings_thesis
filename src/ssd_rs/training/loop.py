"""Training loop: GPU-side sample assembly, evaluation, checkpoint/resume.

Checkpoints keep the notebook reload cell's format (``model_state`` +
``config``) and add optimizer/scaler/RNG state plus the step counter, so a
run can continue after a VM preemption or restart. Resume restores model,
optimizer, configuration, and frozen inputs, but deliberately starts a fresh
DataLoader shuffle; it is fault-tolerant rather than bitwise trajectory-exact.
"""
from __future__ import annotations

import json
import math
import platform
import random
import shutil
import socket
import subprocess
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import MODELS_PREFIX
from . import crops
from .config import META_CHANNELS, Tier, TrainingConfig
from .geometry import (auxiliary_boundary_loss, auxiliary_distance_loss,
                       binary_boundary, boundary_confusion,
                       boundary_dice_loss, boundary_distance_loss,
                       boundary_head_confusion,
                       signed_boundary_distance_target,
                       valid_neighbourhood)
from .model import loss_fn
from .materialized_data import PairedYearBatchSampler
from .raster_loss import (presence_gradient_loss,
                          presence_laplacian_pyramid_loss)

if TYPE_CHECKING:
    from google.cloud.storage import Bucket


RUN_MANIFEST_VERSION = 1


def run_dir(cache_dir: Path, run_name: str) -> Path:
    return cache_dir / "runs" / run_name


def run_manifest_path(cache_dir: Path, run_name: str) -> Path:
    return run_dir(cache_dir, run_name) / "run.json"


def run_manifest_blob(run_name: str) -> str:
    return f"{MODELS_PREFIX}/{run_name}/run.json"


def metrics_blob(run_name: str) -> str:
    return f"{MODELS_PREFIX}/{run_name}/metrics.jsonl"


def train_log_blob(run_name: str) -> str:
    return f"{MODELS_PREFIX}/{run_name}/train_log.jsonl"


def rolling_checkpoint_blob(run_name: str) -> str:
    return f"{MODELS_PREFIX}/{run_name}/checkpoint.pt"


def snapshot_checkpoint_blob(run_name: str, step: int) -> str:
    return f"{MODELS_PREFIX}/{run_name}/checkpoints/step_{step:07d}.pt"


def best_checkpoint_blob(run_name: str) -> str:
    return f"{MODELS_PREFIX}/{run_name}/best.pt"


def best_checkpoint_metadata_blob(run_name: str) -> str:
    return f"{MODELS_PREFIX}/{run_name}/best.json"


def best_metric_record(records: list[dict]) -> dict | None:
    """Highest-validation-IoU record, with later steps breaking exact ties."""
    eligible = [record for record in records
                if isinstance(record.get("bestIoU"), (int, float))
                and np.isfinite(record["bestIoU"])]
    if not eligible:
        return None
    return max(eligible, key=lambda record: (record["bestIoU"], record["step"]))


def config_record(config: TrainingConfig) -> dict:
    """Serialize every portable training setting, excluding local storage."""
    record = asdict(config)
    # Local / environment-specific storage settings are not portable and are
    # re-supplied per machine (cache_dir/artifacts_dir are also Path objects).
    for local_only in ("cache_dir", "artifacts_dir", "upload_artifacts"):
        record.pop(local_only, None)
    record["years"] = list(config.years)
    return record


def artifacts_base(config: TrainingConfig) -> Path:
    """Base directory the run-path helpers hang ``runs/<run_name>/`` off.
    ``config.artifacts_dir`` when set (e.g. a backed-up ``$HOME`` on an HPC),
    otherwise the durable artifacts root. Historical manifests may still be
    loaded by explicitly supplying their former cache root."""
    return config.artifacts_dir if config.artifacts_dir is not None else config.cache_dir


def environment_record() -> dict:
    """Where and with what a run was trained — stdout-only until now, but the
    archived run report needs it after the VM is gone."""
    record = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        record["gpu"] = properties.name
        record["gpu_memory_gb"] = round(properties.total_memory / 2**30, 1)
    try:  # absent when installed from git without a working tree (Colab pip)
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            record["git_commit"] = result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return record


def save_run_manifest(bucket: "Bucket", config: TrainingConfig, tier: Tier,
                      cache_dir: Path, run_name: str, upload: bool = True) -> Path:
    """Write the resolved run configuration (and the training environment,
    for provenance) locally and, when ``upload``, to Cloud Storage."""
    path = run_manifest_path(cache_dir, run_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": RUN_MANIFEST_VERSION,
        "training_config": config_record(config),
        "tier": asdict(tier),
        "environment": environment_record(),
    }
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if upload and bucket is not None:
        bucket.blob(run_manifest_blob(run_name)).upload_from_filename(path)
        print("saved run manifest:", run_manifest_blob(run_name))
    else:
        print("saved run manifest (local):", path)
    return path


def load_run_manifest(bucket: "Bucket | None", cache_dir: Path,
                      run_name: str) -> dict | None:
    """Load a run configuration, downloading it when resuming on a new VM."""
    path = run_manifest_path(cache_dir, run_name)
    if not path.exists() and bucket is None:
        return None
    if not path.exists():
        blob = bucket.blob(run_manifest_blob(run_name))
        if not blob.exists():
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(path)
        print("downloaded run manifest:", run_manifest_blob(run_name))
    manifest = json.loads(path.read_text())
    if manifest.get("format_version") != RUN_MANIFEST_VERSION:
        raise ValueError(f"unsupported run manifest at {path}")
    return manifest


def manifest_config(manifest: dict, cache_dir: Path) -> TrainingConfig:
    """Rebuild a portable config for the current VM's cache path."""
    values = dict(manifest["training_config"])
    values["eval_thresholds"] = tuple(values["eval_thresholds"])
    values["years"] = tuple(values["years"])
    if "paired_training_years" in values:
        values["paired_training_years"] = tuple(values["paired_training_years"])
    values["cache_dir"] = cache_dir
    return TrainingConfig(**values)


def manifest_tier(manifest: dict) -> Tier:
    values = dict(manifest["tier"])
    # Early interleaved-fusion manifests recorded this no-longer-used
    # checkpointing control.  It never changed model structure or tensor
    # values, so ignoring it is safe when reconstructing the current Tier.
    values.pop("encoder_chunk", None)
    return Tier(**values)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device() -> tuple[torch.device, float]:
    """The training device and its memory in GiB (0 for CPU)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_gb = (torch.cuda.get_device_properties(0).total_memory / 2**30
              if device.type == "cuda" else 0.0)
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else ""
    print(f"device: {device} {name} {gpu_gb:.0f} GB")
    return device, gpu_gb


def validate_run_settings(config: TrainingConfig, tier: Tier) -> None:
    if config.eval_mode not in {"center", "sliding", "fixed-max-presence"}:
        raise ValueError(
            "eval_mode must be 'center', 'sliding' or 'fixed-max-presence'")
    if config.crop_sampling not in {
            "uniform", "label-aware", "fixed-max-presence",
            "deterministic-grid", "balanced-crop-bank"}:
        raise ValueError(
            "crop_sampling must be 'uniform', 'label-aware', "
            "'fixed-max-presence', 'deterministic-grid' or "
            "'balanced-crop-bank'")
    if config.positive_crop_prob < 0 or config.edge_crop_prob < 0 \
            or config.positive_crop_prob + config.edge_crop_prob > 1:
        raise ValueError("positive_crop_prob + edge_crop_prob must be in [0, 1]")
    if not 0 < config.crop_presence_threshold < 1:
        raise ValueError("crop_presence_threshold must be strictly between 0 and 1")
    if config.paired_count_loss_weight < 0:
        raise ValueError("paired_count_loss_weight must be non-negative")
    if config.paired_count_delta_scale <= 0:
        raise ValueError("paired_count_delta_scale must be positive")
    if len(config.paired_training_years) != 2 \
            or config.paired_training_years[0] == config.paired_training_years[1]:
        raise ValueError("paired_training_years must contain two distinct years")
    if config.paired_count_loss_weight and tier.batch % 2:
        raise ValueError("paired count training requires an even physical batch")
    thresholds = (*config.eval_thresholds, config.eval_threshold)
    if any(not 0 < threshold < 1 for threshold in thresholds):
        raise ValueError("evaluation thresholds must be strictly between 0 and 1")
    if not 1 <= tier.crop <= 300:
        raise ValueError("tier crop must be between 1 and 300 pixels")
    if config.eval_stride < 0 or config.eval_stride > tier.crop:
        raise ValueError("eval_stride must be 0 or no greater than the tier crop")
    geometry_weights = (
        config.presence_gradient_loss_weight,
        config.presence_laplacian_loss_weight,
        config.boundary_loss_weight,
        config.boundary_distance_loss_weight,
        config.boundary_head_loss_weight,
        config.distance_head_loss_weight,
    )
    if any(weight < 0 for weight in geometry_weights):
        raise ValueError("structural/geometry loss weights must be non-negative")
    if not 0 < config.boundary_presence_threshold < 1:
        raise ValueError(
            "boundary_presence_threshold must be strictly between 0 and 1")
    if config.boundary_radius < 1:
        raise ValueError("boundary_radius must be at least 1")
    if config.boundary_tolerance < 0:
        raise ValueError("boundary_tolerance must be non-negative")
    if config.boundary_distance_radius < 1:
        raise ValueError("boundary_distance_radius must be at least 1")
    if (config.boundary_head_loss_weight or config.distance_head_loss_weight) \
            and not config.geometry_auxiliary_heads:
        raise ValueError(
            "auxiliary geometry loss weights require geometry_auxiliary_heads")
    if config.geometry_head_lr_multiplier <= 0:
        raise ValueError("geometry_head_lr_multiplier must be positive")
    if config.high_resolution_decoder_lr_multiplier <= 0:
        raise ValueError(
            "high_resolution_decoder_lr_multiplier must be positive")


class Assembler:
    """Assemble imagery and an explicit per-frame validity mask on the GPU."""

    def __init__(self, device: torch.device, band_mean: torch.Tensor,
                 band_std: torch.Tensor, crop: int):
        self.device = device
        self.mean = band_mean.to(device)[None, None, :, None, None]
        self.std = band_std.to(device)[None, None, :, None, None]
        self.crop = crop

    def prepare(self, xb, mb, valid_frame):
        """Normalize and upsample once; spatial windows can then be reused."""
        xb = xb.to(self.device, non_blocking=True)
        mb = mb.to(self.device, non_blocking=True)
        valid_frame = valid_frame.to(self.device, non_blocking=True, dtype=torch.bool)
        B, T = xb.shape[:2]
        if valid_frame.shape != (B, T):
            raise ValueError(f"frame-validity mask has {valid_frame.shape}, expected {(B, T)}")
        if not valid_frame.any(1).all():
            raise ValueError("every sample must contain at least one valid frame")
        if xb.ndim != 5 or xb.shape[2] != 13 or xb.shape[-2] != xb.shape[-1]:
            raise ValueError(
                "imagery batches must have shape (B, T, 13, H, H)"
            )
        image_pixels = int(xb.shape[-1])
        # Both supported archives use 10 m imagery and 4 m labels. Keeping the
        # ratio exact makes 120 -> 300 and 54 -> 135 without a stored resample.
        if image_pixels * 10 % 4:
            raise ValueError("imagery side is incompatible with the 4 m label grid")
        label_pixels = image_pixels * 10 // 4
        if self.crop > label_pixels:
            raise ValueError(
                f"crop {self.crop} exceeds dataset label side {label_pixels}"
            )
        xb = (xb - self.mean) / self.std
        xb = torch.where(valid_frame[:, :, None, None, None], xb, torch.zeros_like(xb))
        x = F.interpolate(
            xb.reshape(B * T, 13, image_pixels, image_pixels),
            size=(label_pixels, label_pixels),
            mode="bilinear", align_corners=False,
        ).reshape(B, T, 13, label_pixels, label_pixels)
        return x, mb, valid_frame

    def crop_prepared(self, prepared, offsets: list[tuple[int, int]]):
        x, mb, valid_frame = prepared
        B, T = x.shape[:2]
        x = crops.crop_batch(x, offsets, self.crop)
        m = mb[:, :, :, None, None].expand(B, T, META_CHANNELS,
                                           self.crop, self.crop)
        return torch.cat([x, m], 2), valid_frame

    def __call__(self, xb, mb, valid_frame, train: bool,
                 offsets: list[tuple[int, int]] | None = None):
        prepared = self.prepare(xb, mb, valid_frame)
        batch = xb.shape[0]
        if offsets is None:
            limit = prepared[0].shape[-1] - self.crop
            offset = ((random.randint(0, limit), random.randint(0, limit))
                      if train else (limit // 2, limit // 2))
            offsets = [offset] * batch
        x, valid_frame = self.crop_prepared(prepared, offsets)
        return x, valid_frame, offsets


def make_loaders(train_dataset, val_dataset, tier: Tier,
                 config: TrainingConfig) -> tuple[DataLoader, DataLoader]:
    workers = config.loader_workers
    if config.loader_prefetch < 1:
        raise ValueError("loader_prefetch must be at least 1")
    # One batch-32 stack is roughly 0.75 GiB before multiprocessing/pinning
    # overhead.  The old 4-per-worker queue can therefore exhaust a 16 GiB
    # VM, especially when validation starts alongside persistent train
    # workers.  Preserve the deeper queue for small batches but bound the
    # large-batch case.  ``loader_prefetch`` remains a user-facing upper bound.
    max_prefetch = 1 if tier.batch >= 16 else 4
    train_prefetch = min(config.loader_prefetch, max_prefetch)
    val_workers = max(workers // 2, 0)
    val_prefetch = min(config.loader_prefetch, 1) if val_workers else None
    sample_weights = getattr(train_dataset, "sample_weights", None)
    sampler = None
    if sample_weights is not None:
        generator = torch.Generator()
        generator.manual_seed(config.seed)
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_dataset),
            replacement=True,
            generator=generator,
        )
        print(
            f"balanced crop-bank sampler: {len(train_dataset):,} weighted "
            "draws per loader cycle with replacement")
    if config.paired_count_loss_weight:
        if sampler is not None:
            raise ValueError(
                "paired count training cannot be combined with weighted sampling")
        paired_sampler = PairedYearBatchSampler(
            train_dataset.index,
            years=config.paired_training_years,
            batch_size=tier.batch,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=paired_sampler,
            num_workers=workers,
            pin_memory=True,
            persistent_workers=workers > 0,
            prefetch_factor=train_prefetch if workers else None,
        )
        print(
            f"paired-year sampler: {paired_sampler.locations:,} locations | "
            f"years {config.paired_training_years} | "
            f"{paired_sampler.pairs_per_batch} pairs/batch")
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=tier.batch, shuffle=sampler is None,
            sampler=sampler, num_workers=workers,
            pin_memory=True, drop_last=True, persistent_workers=workers > 0,
            prefetch_factor=train_prefetch if workers else None,
        )
    val_loader = DataLoader(val_dataset, batch_size=tier.batch,
                            num_workers=val_workers, pin_memory=True,
                            prefetch_factor=val_prefetch)
    return train_loader, val_loader


class EvaluationAccumulator:
    """Streaming pixel and tile metrics without retaining validation maps."""

    def __init__(self, config: TrainingConfig):
        thresholds = {*config.eval_thresholds, config.eval_threshold}
        if not thresholds or any(not 0 < value < 1 for value in thresholds):
            raise ValueError("evaluation thresholds must be strictly between 0 and 1")
        self.thresholds = sorted(float(value) for value in thresholds)
        self.label_threshold = float(config.eval_threshold)
        self.confusion = {
            threshold: {"intersection": 0.0, "union": 0.0,
                        "predicted": 0.0, "actual": 0.0}
            for threshold in self.thresholds
        }
        self.soft_intersection = 0.0
        self.soft_union = 0.0
        self.presence_bce_sum = 0.0
        self.presence_absolute_error = 0.0
        self.presence_squared_error = 0.0
        self.presence_pixels = 0
        self.presence_strata = {
            name: {"absolute_error": 0.0, "squared_error": 0.0, "pixels": 0}
            for name in ("foreground", "boundary", "background")
        }
        self.soft_dice_loss_sum = 0.0
        self.presence_gradient_loss_sum = 0.0
        self.presence_laplacian_loss_sum = 0.0
        self.boundary_loss_sum = 0.0
        self.boundary_distance_loss_sum = 0.0
        self.boundary_counts = {
            "predicted": 0.0, "reference": 0.0,
            "predicted_match": 0.0, "reference_match": 0.0,
        }
        self.aux_boundary_bce_sum = 0.0
        self.aux_boundary_dice_sum = 0.0
        self.aux_boundary_loss_sum = 0.0
        self.aux_distance_loss_sum = 0.0
        self.aux_boundary_samples = 0
        self.aux_boundary_counts = {
            "predicted": 0.0, "reference": 0.0,
            "predicted_match": 0.0, "reference_match": 0.0,
        }
        self.aux_distance_absolute_error = 0.0
        self.aux_distance_pixels = 0
        self.presence_samples = 0
        self.pred_max = 0.0
        self.predicted_counts: list[float] = []
        self.actual_counts: list[float] = []
        self.factor = float(config.count_cell_area_factor)
        self.soft_dice_loss_weight = float(config.soft_dice_loss_weight)
        self.brier_loss_weight = float(config.brier_loss_weight)
        self.presence_gradient_loss_weight = float(
            config.presence_gradient_loss_weight)
        self.presence_laplacian_loss_weight = float(
            config.presence_laplacian_loss_weight)
        self.boundary_loss_weight = float(config.boundary_loss_weight)
        self.boundary_distance_loss_weight = float(
            config.boundary_distance_loss_weight)
        self.boundary_head_loss_weight = float(
            config.boundary_head_loss_weight)
        self.distance_head_loss_weight = float(
            config.distance_head_loss_weight)
        self.boundary_presence_threshold = float(
            config.boundary_presence_threshold)
        self.boundary_radius = int(config.boundary_radius)
        self.boundary_tolerance = int(config.boundary_tolerance)
        self.boundary_distance_radius = int(config.boundary_distance_radius)

    def update(self, probability: torch.Tensor, label_presence: torch.Tensor,
               predicted_count: torch.Tensor, label_count: torch.Tensor,
               supervision_mask: torch.Tensor | None = None,
               boundary_probability: torch.Tensor | None = None,
               predicted_distance: torch.Tensor | None = None) -> None:
        probability = probability.float()
        label_presence = label_presence.float()
        if supervision_mask is None:
            supervision_mask = torch.ones_like(label_presence)
        supervision_mask = supervision_mask.float().clamp(0, 1)
        supervised = supervision_mask > 0.5
        target = (label_presence > self.label_threshold) & supervised
        actual = target.sum().item()
        for threshold, values in self.confusion.items():
            predicted = (probability > threshold) & supervised
            intersection = (predicted & target).sum().item()
            values["intersection"] += intersection
            values["union"] += (predicted | target).sum().item()
            values["predicted"] += predicted.sum().item()
            values["actual"] += actual
        self.soft_intersection += (
            torch.min(probability, label_presence) * supervision_mask
        ).sum().item()
        self.soft_union += (
            torch.max(probability, label_presence) * supervision_mask
        ).sum().item()
        # Validation equivalents of the differentiable presence objectives.
        # These retain the fractional Open Buildings raster instead of
        # thresholding it, so a later checkpoint can improve raster fidelity
        # even when its hard-mask IoU moves in the opposite direction.
        safe_probability = probability.clamp(1e-7, 1 - 1e-7)
        self.presence_bce_sum += (
            F.binary_cross_entropy(
                safe_probability, label_presence, reduction="none")
            * supervision_mask
        ).sum().item()
        raw_difference = probability - label_presence
        difference = raw_difference * supervision_mask
        absolute_error = raw_difference.abs()
        squared_error = raw_difference.square()
        self.presence_absolute_error += difference.abs().sum().item()
        self.presence_squared_error += difference.square().sum().item()
        self.presence_pixels += int(supervised.sum().item())
        # Global MAE/Brier are dominated by the archive's many clear
        # background pixels. Report the building support and the fractional
        # transition band separately so a conservative near-zero predictor
        # cannot look superior merely through class imbalance.
        foreground = supervised & (label_presence > self.label_threshold)
        background = supervised & (label_presence < 0.05)
        boundary = supervised & ~(foreground | background)
        for name, mask in (
            ("foreground", foreground),
            ("boundary", boundary),
            ("background", background),
        ):
            values = self.presence_strata[name]
            values["absolute_error"] += absolute_error[mask].sum().item()
            values["squared_error"] += squared_error[mask].sum().item()
            values["pixels"] += int(mask.sum().item())
        dimensions = (1, 2, 3)
        masked_probability = probability * supervision_mask
        masked_label = label_presence * supervision_mask
        dice_numerator = 2 * (
            masked_probability * masked_label).sum(dimensions) + 1.0
        dice_denominator = (masked_probability.sum(dimensions)
                            + masked_label.sum(dimensions) + 1.0)
        self.soft_dice_loss_sum += (1 - dice_numerator / dice_denominator).sum().item()
        gradient_loss = presence_gradient_loss(
            probability, label_presence, supervision_mask)
        laplacian_loss = presence_laplacian_pyramid_loss(
            probability, label_presence, supervision_mask)
        self.presence_gradient_loss_sum += (
            gradient_loss.item() * label_presence.shape[0])
        self.presence_laplacian_loss_sum += (
            laplacian_loss.item() * label_presence.shape[0])
        boundary_loss = boundary_dice_loss(
            probability, label_presence, supervision_mask,
            threshold=self.boundary_presence_threshold,
            radius=self.boundary_radius,
        )
        distance_loss = boundary_distance_loss(
            probability, label_presence, supervision_mask,
            threshold=self.boundary_presence_threshold,
            boundary_radius=self.boundary_radius,
            max_distance=self.boundary_distance_radius,
        )
        self.boundary_loss_sum += boundary_loss.item() * label_presence.shape[0]
        self.boundary_distance_loss_sum += (
            distance_loss.item() * label_presence.shape[0])
        boundary_counts = boundary_confusion(
            probability, label_presence, supervision_mask,
            threshold=self.boundary_presence_threshold,
            radius=self.boundary_radius,
            tolerance=self.boundary_tolerance,
        )
        for name, value in boundary_counts.items():
            self.boundary_counts[name] += value
        if boundary_probability is not None:
            reference_boundary = binary_boundary(
                label_presence,
                threshold=self.boundary_presence_threshold,
                radius=self.boundary_radius,
            ).float()
            boundary_valid = valid_neighbourhood(
                supervision_mask, self.boundary_radius)
            safe_boundary = boundary_probability.float().clamp(1e-7, 1 - 1e-7)
            batch_boundary_bce = (
                F.binary_cross_entropy(
                    safe_boundary, reference_boundary, reduction="none")
                * boundary_valid
            ).sum().item() / boundary_valid.sum().clamp(1).item()
            self.aux_boundary_bce_sum += (
                batch_boundary_bce * label_presence.shape[0])
            dimensions = (1, 2, 3)
            numerator = 2 * (
                safe_boundary * reference_boundary * boundary_valid
            ).sum(dimensions) + 1.0
            denominator = (
                (safe_boundary * boundary_valid).sum(dimensions)
                + (reference_boundary * boundary_valid).sum(dimensions)
                + 1.0
            )
            self.aux_boundary_dice_sum += (
                1 - numerator / denominator).sum().item()
            aux_boundary_loss, _, _ = auxiliary_boundary_loss(
                torch.logit(safe_boundary), label_presence, supervision_mask,
                threshold=self.boundary_presence_threshold,
                radius=self.boundary_radius,
            )
            self.aux_boundary_loss_sum += (
                aux_boundary_loss.item() * label_presence.shape[0])
            self.aux_boundary_samples += label_presence.shape[0]
            aux_counts = boundary_head_confusion(
                safe_boundary, label_presence, supervision_mask,
                target_threshold=self.boundary_presence_threshold,
                radius=self.boundary_radius,
                tolerance=self.boundary_tolerance,
            )
            for name, value in aux_counts.items():
                self.aux_boundary_counts[name] += value
        if predicted_distance is not None:
            reference_distance, distance_band = signed_boundary_distance_target(
                label_presence,
                threshold=self.boundary_presence_threshold,
                boundary_radius=self.boundary_radius,
                max_distance=self.boundary_distance_radius,
            )
            distance_valid = (
                valid_neighbourhood(
                    supervision_mask,
                    self.boundary_radius + self.boundary_distance_radius)
                * distance_band.float()
            )
            self.aux_distance_absolute_error += (
                (predicted_distance.float() - reference_distance).abs()
                * distance_valid
            ).sum().item()
            self.aux_distance_pixels += int(distance_valid.sum().item())
            aux_distance_loss = auxiliary_distance_loss(
                predicted_distance, label_presence, supervision_mask,
                threshold=self.boundary_presence_threshold,
                boundary_radius=self.boundary_radius,
                max_distance=self.boundary_distance_radius,
            )
            self.aux_distance_loss_sum += (
                aux_distance_loss.item() * label_presence.shape[0])
        self.presence_samples += label_presence.shape[0]
        if supervised.any():
            self.pred_max = max(self.pred_max, probability[supervised].max().item())
        self.predicted_counts.extend(
            ((predicted_count * supervision_mask).sum((1, 2, 3))
             * self.factor).cpu().tolist())
        self.actual_counts.extend(
            ((label_count * supervision_mask).sum((1, 2, 3))
             * self.factor).cpu().tolist())

    def metrics(self, *, mode: str, side_pixels: int) -> dict:
        curve = []
        for threshold, values in self.confusion.items():
            intersection = values["intersection"]
            point = {
                "threshold": threshold,
                "IoU": intersection / max(values["union"], 1),
                "precision": intersection / max(values["predicted"], 1),
                "recall": intersection / max(values["actual"], 1),
            }
            curve.append(point)
        primary = min(curve, key=lambda point: abs(
            point["threshold"] - self.label_threshold))
        best = max(curve, key=lambda point: (point["IoU"], -point["threshold"]))

        predicted = np.asarray(self.predicted_counts, dtype=np.float64)
        actual = np.asarray(self.actual_counts, dtype=np.float64)
        if not len(actual):
            raise ValueError("cannot summarize an empty validation set")
        error = predicted - actual
        median = float(np.median(actual))
        variance = float(((actual - actual.mean()) ** 2).sum())
        r2 = (1 - float((error**2).sum()) / variance
              if variance > 0 else None)
        bins = (
            ("empty", actual <= 1e-6),
            ("sparse_0_5", (actual > 1e-6) & (actual <= 5)),
            ("medium_5_20", (actual > 5) & (actual <= 20)),
            ("dense_20_plus", actual > 20),
        )
        count_bins = {}
        for name, mask in bins:
            if not mask.any():
                count_bins[name] = {"n": 0, "MAE": None, "bias": None}
                continue
            count_bins[name] = {
                "n": int(mask.sum()),
                "MAE": float(np.abs(error[mask]).mean()),
                "bias": float(error[mask].mean()),
                "zero_MAE": float(np.abs(actual[mask]).mean()),
                "median_MAE": float(np.abs(median - actual[mask]).mean()),
            }
        stratified_presence = {}
        for name, values in self.presence_strata.items():
            pixels = max(values["pixels"], 1)
            title = name.capitalize()
            stratified_presence[f"presence{title}MAE"] = (
                values["absolute_error"] / pixels)
            stratified_presence[f"presence{title}Brier"] = (
                values["squared_error"] / pixels)
        val_bce = self.presence_bce_sum / max(self.presence_pixels, 1)
        val_soft_dice = self.soft_dice_loss_sum / max(self.presence_samples, 1)
        val_brier = self.presence_squared_error / max(self.presence_pixels, 1)
        val_gradient = (
            self.presence_gradient_loss_sum / max(self.presence_samples, 1))
        val_laplacian = (
            self.presence_laplacian_loss_sum / max(self.presence_samples, 1))
        val_boundary = self.boundary_loss_sum / max(self.presence_samples, 1)
        val_distance = (
            self.boundary_distance_loss_sum / max(self.presence_samples, 1))
        boundary_precision = (
            self.boundary_counts["predicted_match"]
            / max(self.boundary_counts["predicted"], 1))
        boundary_recall = (
            self.boundary_counts["reference_match"]
            / max(self.boundary_counts["reference"], 1))
        boundary_f1 = (
            2 * boundary_precision * boundary_recall
            / max(boundary_precision + boundary_recall, 1e-12))
        aux_boundary_precision = (
            self.aux_boundary_counts["predicted_match"]
            / max(self.aux_boundary_counts["predicted"], 1))
        aux_boundary_recall = (
            self.aux_boundary_counts["reference_match"]
            / max(self.aux_boundary_counts["reference"], 1))
        aux_boundary_f1 = (
            2 * aux_boundary_precision * aux_boundary_recall
            / max(aux_boundary_precision + aux_boundary_recall, 1e-12))
        auxiliary_geometry = {}
        if self.aux_boundary_samples:
            auxiliary_geometry = {
                "auxBoundaryBCE": (
                    self.aux_boundary_bce_sum / self.aux_boundary_samples),
                "auxBoundaryDiceLoss": (
                    self.aux_boundary_dice_sum / self.aux_boundary_samples),
                "auxBoundaryPrecision": aux_boundary_precision,
                "auxBoundaryRecall": aux_boundary_recall,
                "auxBoundaryF1": aux_boundary_f1,
                "valAuxBoundaryLoss": (
                    self.aux_boundary_loss_sum / self.aux_boundary_samples),
                "valAuxDistanceLoss": (
                    self.aux_distance_loss_sum / self.aux_boundary_samples),
                "auxDistanceMAE": (
                    self.aux_distance_absolute_error
                    / max(self.aux_distance_pixels, 1)),
            }
        return {
            f"IoU@{self.label_threshold:g}": primary["IoU"],
            "softIoU": self.soft_intersection / max(self.soft_union, 1),
            "valBCE": val_bce,
            "valSoftDiceLoss": val_soft_dice,
            "valPresenceGradientLoss": val_gradient,
            "valPresenceLaplacianLoss": val_laplacian,
            # Historical canonical diagnostic, intentionally independent of
            # the run's configured Dice/Brier/geometry weights.
            "valPresenceLoss": val_bce + val_soft_dice,
            "valBoundaryDiceLoss": val_boundary,
            "valBoundaryDistanceLoss": val_distance,
            "valConfiguredPresenceLoss": (
                val_bce
                + self.soft_dice_loss_weight * val_soft_dice
                + self.brier_loss_weight * val_brier
                + self.presence_gradient_loss_weight * val_gradient
                + self.presence_laplacian_loss_weight * val_laplacian
                + self.boundary_loss_weight * val_boundary
                + self.boundary_distance_loss_weight * val_distance
                + self.boundary_head_loss_weight
                * auxiliary_geometry.get("valAuxBoundaryLoss", 0.0)
                + self.distance_head_loss_weight
                * auxiliary_geometry.get("valAuxDistanceLoss", 0.0)
            ),
            "presenceMAE": self.presence_absolute_error / max(self.presence_pixels, 1),
            "presenceBrier": val_brier,
            "boundaryPrecision": boundary_precision,
            "boundaryRecall": boundary_recall,
            "boundaryF1": boundary_f1,
            **auxiliary_geometry,
            **stratified_presence,
            "prec": primary["precision"],
            "rec": primary["recall"],
            "bestIoU": best["IoU"],
            "bestThreshold": best["threshold"],
            "bestPrec": best["precision"],
            "bestRec": best["recall"],
            "cntMAE": float(np.abs(error).mean()),
            "cntBias": float(error.mean()),
            "cntRMSE": float(np.sqrt((error**2).mean())),
            "cntR2": r2,
            "cntZeroMAE": float(np.abs(actual).mean()),
            "cntMedianMAE": float(np.abs(median - actual).mean()),
            "pred_max": self.pred_max,
            "threshold_curve": curve,
            "count_bins": count_bins,
            "presence_strata": {
                name: {"pixels": values["pixels"]}
                for name, values in self.presence_strata.items()
            },
            "evaluation": {"mode": mode, "side_pixels": side_pixels,
                           "label_threshold": self.label_threshold,
                           "samples": len(actual)},
        }


def _sliding_predictions(model, assembler: Assembler, xb, mb, valid,
                         config: TrainingConfig):
    """Blend overlapping model windows into one complete label tile."""
    prepared = assembler.prepare(xb, mb, valid)
    batch = xb.shape[0]
    device = assembler.device
    side = prepared[0].shape[-1]
    probability_sum = torch.zeros(batch, 1, side, side, device=device)
    count_sum = torch.zeros_like(probability_sum)
    boundary_sum = None
    distance_sum = None
    weight = torch.zeros_like(probability_sum)
    offsets = crops.sliding_offsets(side, assembler.crop,
                                    config.eval_stride or assembler.crop)
    for row, col in offsets:
        repeated = [(row, col)] * batch
        x, frame_valid = assembler.crop_prepared(prepared, repeated)
        with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
            out = model(x, frame_valid)
        probability_sum[..., row:row + assembler.crop,
                        col:col + assembler.crop] += torch.sigmoid(
                            out["presence"].float())
        count_sum[..., row:row + assembler.crop,
                  col:col + assembler.crop] += out["count"].float()
        if "boundary" in out:
            if boundary_sum is None:
                boundary_sum = torch.zeros_like(probability_sum)
                distance_sum = torch.zeros_like(probability_sum)
            boundary_sum[..., row:row + assembler.crop,
                         col:col + assembler.crop] += torch.sigmoid(
                             out["boundary"].float())
            distance_sum[..., row:row + assembler.crop,
                         col:col + assembler.crop] += out["distance"].float()
        weight[..., row:row + assembler.crop,
               col:col + assembler.crop] += 1
    return (
        probability_sum / weight,
        count_sum / weight,
        boundary_sum / weight if boundary_sum is not None else None,
        distance_sum / weight if distance_sum is not None else None,
    )


def evaluate(model, val_loader, assembler: Assembler,
             config: TrainingConfig) -> dict:
    if config.eval_mode not in {"center", "sliding", "fixed-max-presence"}:
        raise ValueError(
            "eval_mode must be 'center', 'sliding' or 'fixed-max-presence'")
    model.eval()
    accumulator = EvaluationAccumulator(config)
    device = assembler.device
    with torch.no_grad():
        for xb, mb, yb, valid in val_loader:
            if config.eval_mode == "sliding":
                (probability, predicted_count, boundary_probability,
                 predicted_distance) = _sliding_predictions(
                    model, assembler, xb, mb, valid, config)
                y = yb.to(device, non_blocking=True)
                side_pixels = int(yb.shape[-1])
            else:
                if config.eval_mode == "fixed-max-presence":
                    offsets = crops.max_presence_offsets(yb, assembler.crop)
                else:
                    offset = (int(yb.shape[-1]) - assembler.crop) // 2
                    offsets = [(offset, offset)] * xb.shape[0]
                x, frame_valid, offsets = assembler(
                    xb, mb, valid, train=False, offsets=offsets)
                y = crops.crop_batch(yb.to(device, non_blocking=True),
                                     offsets, assembler.crop)
                with torch.amp.autocast(device.type,
                                        enabled=device.type == "cuda"):
                    out = model(x, frame_valid)
                probability = torch.sigmoid(out["presence"].float())
                predicted_count = out["count"].float()
                boundary_probability = (
                    torch.sigmoid(out["boundary"].float())
                    if "boundary" in out else None)
                predicted_distance = out.get("distance")
                side_pixels = assembler.crop
            accumulator.update(
                probability, y[:, 0:1], predicted_count, y[:, 1:2],
                y[:, 3:4] if y.shape[1] >= 4 else None,
                boundary_probability, predicted_distance)
    model.train()
    return accumulator.metrics(mode=config.eval_mode, side_pixels=side_pixels)


def checkpoint_state(model, optimizer, scaler, opt_step: int,
                     config: TrainingConfig, tier: Tier,
                     band_mean: torch.Tensor, band_std: torch.Tensor,
                     training_seconds: float = 0.0) -> dict:
    """``model_state`` + ``config`` match what the notebook's reload cell
    expects; the rest makes the run resumable."""
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "optimizer_step": opt_step,
        "training_seconds": training_seconds,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        "config": {
            "count_target_scale": config.count_target_scale,
            "count_cell_area_factor": config.count_cell_area_factor,
            "band_mean": band_mean.tolist(),
            "band_std": band_std.tolist(),
            "crop": tier.crop,
            "stride1": tier.stride1,
            "fusion": tier.fusion,
            "masked_temporal": True,
            "meta_channels": META_CHANNELS,
            "backbone": config.backbone,
            "geometry_auxiliary_heads": config.geometry_auxiliary_heads,
            "high_resolution_decoder": config.high_resolution_decoder,
        },
    }


def restore_checkpoint(path: Path, model, optimizer, scaler,
                       tier: Tier, config: TrainingConfig) \
        -> tuple[int, torch.Tensor, torch.Tensor, float]:
    """Load a rolling checkpoint back into model/optimizer/scaler/RNG and
    return its optimizer step and saved normalization. Refuses a checkpoint whose
    architecture-defining settings disagree with the current run."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    saved = state["config"]
    current = {"crop": tier.crop, "stride1": tier.stride1, "fusion": tier.fusion,
               "backbone": config.backbone,
               "geometry_auxiliary_heads": config.geometry_auxiliary_heads,
               "high_resolution_decoder": config.high_resolution_decoder,
               "count_target_scale": config.count_target_scale,
               "count_cell_area_factor": config.count_cell_area_factor,
               "masked_temporal": True, "meta_channels": META_CHANNELS}
    mismatched = {key: (saved.get(key), value) for key, value in current.items()
                  if saved.get(key) != value}
    if mismatched:
        raise ValueError(f"checkpoint/run config mismatch (saved, current): {mismatched}")
    model.load_state_dict(state["model_state"])
    optimizer.load_state_dict(state["optimizer_state"])
    scaler.load_state_dict(state["scaler_state"])
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and len(rng["cuda"]) > 0:
        torch.cuda.set_rng_state_all(rng["cuda"][:torch.cuda.device_count()])
    print(f"resumed from {path} at optimizer step {state['optimizer_step']}")
    return (
        state["optimizer_step"],
        torch.tensor(saved["band_mean"], dtype=torch.float32),
        torch.tensor(saved["band_std"], dtype=torch.float32),
        float(state.get("training_seconds", 0.0)),
    )


def download_initialization_checkpoint(bucket: "Bucket | None", cache_dir: Path,
                                       run_name: str,
                                       step: int | None = None) -> Path:
    """Fetch a source run checkpoint for weight initialisation: the immutable
    snapshot at ``step``, or the metric-selected ``best.pt``."""
    if step is not None:
        path = (run_dir(cache_dir, run_name) / "checkpoints"
                / f"step_{step:07d}.pt")
        blob_name = snapshot_checkpoint_blob(run_name, step)
    else:
        path = run_dir(cache_dir, run_name) / "best.pt"
        blob_name = best_checkpoint_blob(run_name)
    if path.exists():
        return path
    if bucket is None:
        raise FileNotFoundError(
            f"offline cache-only run: initialization checkpoint is absent at {path}")
    blob = bucket.blob(blob_name)
    if not blob.exists():
        raise FileNotFoundError(
            f"no checkpoint found for init run {run_name!r}: {blob_name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    blob.download_to_filename(path)
    print("downloaded initialization checkpoint:", blob_name)
    return path


def load_initial_weights(path: Path, model, tier: Tier,
                         config: TrainingConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Transfer compatible model weights into a new run.

    This deliberately does *not* restore Adam, RNG, step count, or sampler
    state: the target run has a new frozen sample and a fresh optimisation
    schedule.  Keeping the source normalization makes the learnt spectral
    representation see exactly the scale on which it was trained.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    saved = state["config"]
    current = {"fusion": tier.fusion,
               "backbone": config.backbone,
               "count_target_scale": config.count_target_scale,
               "count_cell_area_factor": config.count_cell_area_factor,
               "masked_temporal": True, "meta_channels": META_CHANNELS}
    mismatched = {key: (saved.get(key), value) for key, value in current.items()
                  if saved.get(key) != value}
    if mismatched:
        raise ValueError(f"initialization checkpoint/model mismatch: {mismatched}")
    if saved["stride1"] != tier.stride1:
        # Changing only the two HRNet stem strides changes feature-map
        # resolution, not parameter shapes. It is therefore valid for a new
        # fine-tuning run (but intentionally remains forbidden by
        # restore_checkpoint, which is same-run resume).
        print(f"initializing across HRNet stem stride change: "
              f"stride1 {saved['stride1']} -> {tier.stride1}")
    allowed_prefixes = []
    if config.geometry_auxiliary_heads \
            and not saved.get("geometry_auxiliary_heads", False):
        allowed_prefixes.extend((
            "geometry_refine.",
            "heads.boundary.",
            "heads.distance.",
            "heads.presence_geometry.",
        ))
    if config.high_resolution_decoder \
            and not saved.get("high_resolution_decoder", False):
        allowed_prefixes.append("high_resolution_presence_decoder.")
    if allowed_prefixes:
        incompatible = model.load_state_dict(state["model_state"], strict=False)
        disallowed = [
            name for name in incompatible.missing_keys
            if not name.startswith(tuple(allowed_prefixes))
        ]
        if incompatible.unexpected_keys or disallowed:
            raise ValueError(
                "unexpected checkpoint incompatibility while adding model "
                f"branches: missing={disallowed}, "
                f"unexpected={incompatible.unexpected_keys}")
        print(
            "initialized new model branch while preserving all source "
            f"weights ({len(incompatible.missing_keys)} new tensors)")
    else:
        model.load_state_dict(state["model_state"])
    print(f"initialized model weights from {path} "
          f"(source optimizer step {state.get('optimizer_step', '?')}; fresh Adam)")
    return (torch.tensor(saved["band_mean"], dtype=torch.float32),
            torch.tensor(saved["band_std"], dtype=torch.float32))


def learning_rate_at_step(config: TrainingConfig, completed_steps: int) -> float:
    """Learning rate for the next update, derived only from its step."""
    if config.learning_rate_schedule == "constant":
        return float(config.learning_rate)
    if config.learning_rate_schedule != "cosine":
        raise ValueError(
            f"unknown learning_rate_schedule: {config.learning_rate_schedule!r}")
    if config.min_learning_rate < 0:
        raise ValueError("min_learning_rate must be non-negative")
    if config.min_learning_rate > config.learning_rate:
        raise ValueError("min_learning_rate cannot exceed learning_rate")
    if config.learning_rate_schedule_start_step < 0:
        raise ValueError("learning_rate_schedule_start_step must be non-negative")
    if config.learning_rate_schedule_start_step >= config.opt_steps:
        raise ValueError(
            "learning_rate_schedule_start_step must be below opt_steps")
    denominator = max(
        config.opt_steps - config.learning_rate_schedule_start_step - 1, 1)
    progress = min(max(
        (completed_steps - config.learning_rate_schedule_start_step)
        / denominator,
        0.0,
    ), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(
        config.min_learning_rate
        + (config.learning_rate - config.min_learning_rate) * cosine
    )


def train(model, train_dataset, val_dataset, config: TrainingConfig, tier: Tier,
          band_mean: torch.Tensor, band_std: torch.Tensor,
          bucket: "Bucket | None" = None, run_name: str = "obt_student_test",
          resume: bool = False, device: torch.device | None = None,
          upload: bool = True,
          max_session_seconds: float | None = None) -> list[dict]:
    """The notebook's training loop plus checkpoint/resume: rolling checkpoint
    (local, and mirrored to the bucket when ``upload``) and a metrics JSONL
    line at every evaluation, a final checkpoint on completion. Returns the
    metrics history. With ``upload=False`` everything stays under the local
    run directory (``config.artifacts_dir``) — nothing is written to GCS."""
    if config.report_every < 1:
        raise ValueError("report_every must be at least 1")
    if config.checkpoint_every < 0:
        raise ValueError("checkpoint_every must be non-negative")
    if max_session_seconds is not None and max_session_seconds <= 0:
        raise ValueError("max_session_seconds must be positive")
    learning_rate_at_step(config, 0)
    # Local-only mode: rebind bucket to None so every `if bucket is not None`
    # upload/resume-download path below is skipped and the run directory under
    # config.artifacts_dir is the sole store.
    if not upload:
        bucket = None
    validate_run_settings(config, tier)
    if device is None:
        device, _ = pick_device()
    print(
        f"tier: {'paper-faithful' if tier.stride1 else 'small-GPU'} | "
        f"crop {tier.crop} | batch {tier.batch}x{tier.accum} | "
        f"stride1={tier.stride1} | fusion={tier.fusion}"
    )
    # The encoder sees a variable number of valid frames after padded frames
    # are removed.  cuDNN's benchmark mode treats each resulting effective
    # batch size as a new convolution shape and exhaustively times candidate
    # kernels.  On an L4 that can spend minutes CPU-bound before an update;
    # fixed-shape benchmarking is therefore actively harmful here.
    torch.backends.cudnn.benchmark = False
    model = model.to(device)
    multiplier_groups = []
    if config.geometry_auxiliary_heads \
            and config.geometry_head_lr_multiplier != 1:
        multiplier_groups.append((
            "geometry",
            config.geometry_head_lr_multiplier,
            (
                model.geometry_refine,
                model.heads["boundary"],
                model.heads["distance"],
                model.heads["presence_geometry"],
            ),
        ))
    if config.high_resolution_decoder \
            and config.high_resolution_decoder_lr_multiplier != 1:
        multiplier_groups.append((
            "high-resolution decoder",
            config.high_resolution_decoder_lr_multiplier,
            (model.high_resolution_presence_decoder,),
        ))
    if multiplier_groups:
        grouped_ids = set()
        optimizer_groups = []
        for group_name, multiplier, modules in multiplier_groups:
            parameters = [
                parameter
                for module in modules
                for parameter in module.parameters()
            ]
            parameter_ids = {id(parameter) for parameter in parameters}
            if grouped_ids & parameter_ids:
                raise ValueError("learning-rate multiplier parameter groups overlap")
            grouped_ids |= parameter_ids
            optimizer_groups.append({
                "params": parameters,
                "lr_multiplier": multiplier,
            })
            print(f"{group_name} learning-rate multiplier:", multiplier)
        base_parameters = [
            parameter for parameter in model.parameters()
            if id(parameter) not in grouped_ids
        ]
        optimizer = torch.optim.Adam([
            {"params": base_parameters, "lr_multiplier": 1.0},
            *optimizer_groups,
        ], lr=config.learning_rate)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    train_loader, val_loader = make_loaders(train_dataset, val_dataset, tier, config)

    local_run_dir = run_dir(artifacts_base(config), run_name)
    local_run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = local_run_dir / "checkpoint.pt"
    checkpoint_blob = rolling_checkpoint_blob(run_name)
    checkpoint_history_dir = local_run_dir / "checkpoints"
    metrics_path = local_run_dir / "metrics.jsonl"
    train_log_path = local_run_dir / "train_log.jsonl"
    best_checkpoint_path = local_run_dir / "best.pt"
    best_metadata_path = local_run_dir / "best.json"
    log_files = ((metrics_path, metrics_blob(run_name)),
                 (train_log_path, train_log_blob(run_name)))

    opt_step = 0
    prior_training_seconds = 0.0
    if resume:
        if not checkpoint_path.exists() and bucket is not None \
                and bucket.blob(checkpoint_blob).exists():
            bucket.blob(checkpoint_blob).download_to_filename(checkpoint_path)
            print("downloaded rolling checkpoint:", checkpoint_blob)
        if checkpoint_path.exists():
            opt_step, band_mean, band_std, prior_training_seconds = restore_checkpoint(
                checkpoint_path, model, optimizer, scaler, tier, config)
            print("using normalization saved with the checkpoint")
        else:
            print("resume requested but no checkpoint found — starting fresh")
        for log_path, log_blob in log_files:
            if not log_path.exists() and bucket is not None \
                    and bucket.blob(log_blob).exists():
                bucket.blob(log_blob).download_to_filename(log_path)
                print("downloaded:", log_blob)
    current_learning_rate = learning_rate_at_step(config, opt_step)
    for group in optimizer.param_groups:
        group["lr"] = (
            current_learning_rate * group.get("lr_multiplier", 1.0))
    print(
        f"learning rate: {config.learning_rate_schedule} | "
        f"next {current_learning_rate:.3g} | floor "
        f"{config.min_learning_rate:.3g}"
    )

    assembler = Assembler(device, band_mean, band_std, tier.crop)

    def sync_metrics() -> None:
        if bucket is None:
            return
        for log_path, log_blob in log_files:
            if log_path.exists():
                bucket.blob(log_blob).upload_from_filename(log_path)

    def elapsed_training_seconds() -> float:
        return prior_training_seconds + time.monotonic() - started

    last_saved_step = -1

    def save_checkpoint(final: bool = False, best_record: dict | None = None) -> None:
        nonlocal last_saved_step
        state = checkpoint_state(model, optimizer, scaler, opt_step,
                                 config, tier, band_mean, band_std,
                                 elapsed_training_seconds())
        # Keep an immutable history as well as the rolling resume checkpoint.
        # The latter is deliberately stable for preemption recovery; the former
        # lets us inspect validation predictions at earlier optimizer steps.
        checkpoint_history_dir.mkdir(parents=True, exist_ok=True)
        snapshot_name = f"step_{opt_step:07d}.pt"
        snapshot_path = checkpoint_history_dir / snapshot_name
        snapshot_blob = snapshot_checkpoint_blob(run_name, opt_step)
        torch.save(state, snapshot_path)
        shutil.copyfile(snapshot_path, checkpoint_path)
        print("checkpoint saved:",
              snapshot_blob if bucket is not None else str(snapshot_path))
        if best_record is not None:
            shutil.copyfile(snapshot_path, best_checkpoint_path)
            metadata = {
                "metric": "bestIoU",
                "value": best_record["bestIoU"],
                "step": opt_step,
                "bestThreshold": best_record.get("bestThreshold"),
            }
            best_metadata_path.write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n")
            print(f"new best checkpoint: step {opt_step} "
                  f"(bestIoU {best_record['bestIoU']:.3f})")
        if bucket is not None:
            sync_metrics()
            bucket.blob(checkpoint_blob).upload_from_filename(checkpoint_path)
            bucket.blob(snapshot_blob).upload_from_filename(snapshot_path)
            if best_record is not None:
                bucket.blob(best_checkpoint_blob(run_name)).upload_from_filename(
                    best_checkpoint_path)
                bucket.blob(best_checkpoint_metadata_blob(run_name)).upload_from_filename(
                    best_metadata_path)
            if final:
                final_blob = f"{MODELS_PREFIX}/{run_name}/final.pt"
                bucket.blob(final_blob).upload_from_filename(snapshot_path)
                print("checkpoint uploaded:", final_blob)
        last_saved_step = opt_step

    history: list[dict] = []
    prior_records: list[dict] = []
    if metrics_path.exists():
        prior_records = [json.loads(line) for line in metrics_path.read_text().splitlines()
                         if line.strip()]
    previous_best = best_metric_record(prior_records)
    best_score = previous_best["bestIoU"] if previous_best is not None else -float("inf")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    started = last_report = time.monotonic()
    updates_since_report = 0
    running = Counter()
    print("starting: first batch includes DataLoader warm-up...")
    while opt_step < config.opt_steps:
        for batch in train_loader:
            if len(batch) == 5:
                xb, mb, yb, valid, provided_offsets = batch
                offsets = [
                    (int(row), int(col))
                    for row, col in provided_offsets.tolist()
                ]
                if config.crop_sampling not in {
                        "deterministic-grid", "balanced-crop-bank"}:
                    raise ValueError(
                        "dataset-provided offsets require deterministic-grid "
                        "or balanced-crop-bank sampling")
            else:
                xb, mb, yb, valid = batch
                if config.crop_sampling in {
                        "deterministic-grid", "balanced-crop-bank"}:
                    raise ValueError(
                        f"{config.crop_sampling} crop sampling requires "
                        "dataset-provided offsets")
                if config.paired_count_loss_weight:
                    offsets = crops.select_paired_training_offsets(
                        yb, tier.crop,
                        policy=config.crop_sampling,
                        positive_probability=config.positive_crop_prob,
                        edge_probability=config.edge_crop_prob,
                        presence_threshold=config.crop_presence_threshold,
                    )
                else:
                    offsets = crops.select_training_offsets(
                        yb, tier.crop,
                        policy=config.crop_sampling,
                        positive_probability=config.positive_crop_prob,
                        edge_probability=config.edge_crop_prob,
                        presence_threshold=config.crop_presence_threshold,
                    )
            x, valid, offsets = assembler(
                xb, mb, valid, train=True, offsets=offsets)
            y = crops.crop_batch(yb.to(device, non_blocking=True),
                                 offsets, tier.crop)
            with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                out = model(x, valid)
                loss, parts = loss_fn(out, y, config)
            if not np.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss at micro-step {micro_step}: {parts}")
            scaler.scale(loss / tier.accum).backward()
            running.update(parts)
            micro_step += 1
            if micro_step % tier.accum:
                continue

            current_learning_rate = learning_rate_at_step(config, opt_step)
            for group in optimizer.param_groups:
                group["lr"] = (
                    current_learning_rate * group.get("lr_multiplier", 1.0))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            updates_since_report += 1
            if micro_step == tier.accum:  # first completed update of this process
                print(
                    f"update {opt_step} ok ({time.monotonic() - started:.0f}s incl. warm-up) | "
                    f"{ {k: round(v, 4) for k, v in parts.items()} }"
                )
            if updates_since_report >= config.report_every or opt_step >= config.opt_steps:
                elapsed_report_s = time.monotonic() - last_report
                summary = {k: round(v / (updates_since_report * tier.accum), 4)
                           for k, v in running.items()}
                rate = updates_since_report / elapsed_report_s
                last_report = time.monotonic()
                print(f"update {opt_step}/{config.opt_steps} | {summary} | "
                      f"{updates_since_report} updates in {elapsed_report_s:.1f}s "
                      f"({rate:.3f} updates/s)", flush=True)
                # Persist what the console shows: the run report plots these
                # train-loss curves after the VM is gone. Uploaded with every
                # checkpoint via sync_metrics.
                train_record = {"step": opt_step, "time": time.time(),
                                "training_seconds": elapsed_training_seconds(),
                                "updates_per_second": round(rate, 4),
                                "learning_rate": current_learning_rate,
                                **summary}
                with train_log_path.open("a") as handle:
                    handle.write(json.dumps(train_record) + "\n")
                running.clear()
                updates_since_report = 0
            if opt_step % config.eval_every == 0 or opt_step >= config.opt_steps:
                metrics = evaluate(model, val_loader, assembler, config)
                elapsed_s = elapsed_training_seconds()
                printable = {key: value for key, value in metrics.items()
                             if isinstance(value, (int, float))}
                print("  == val " + "  ".join(
                    f"{key} {value:.3f}" for key, value in printable.items())
                      + f"  train {elapsed_s / 3600:.2f} h ==", flush=True)
                record = {"step": opt_step, "time": time.time(),
                          "training_seconds": elapsed_s, **metrics}
                history.append(record)
                with metrics_path.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                is_best = metrics["bestIoU"] > best_score
                if is_best:
                    best_score = metrics["bestIoU"]
                save_checkpoint(best_record=record if is_best else None)
            checkpoint_every = config.checkpoint_every or config.eval_every
            if (opt_step % checkpoint_every == 0
                    and opt_step < config.opt_steps
                    and last_saved_step != opt_step):
                save_checkpoint()
            if (max_session_seconds is not None
                    and time.monotonic() - started >= max_session_seconds
                    and opt_step < config.opt_steps):
                if last_saved_step != opt_step:
                    save_checkpoint()
                print(
                    f"session limit reached at step {opt_step}; "
                    "resume this run from checkpoint.pt",
                    flush=True,
                )
                return history
            if opt_step >= config.opt_steps:
                break

    save_checkpoint(final=True)
    print(f"done: {opt_step} optimizer steps in {elapsed_training_seconds() / 3600:.2f} h; "
          f"metrics: {metrics_path}")
    return history
