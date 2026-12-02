"""Training-run configuration and GPU-tier selection.

:class:`TrainingConfig` separates the methodology constants of
"High-Resolution Building and Road Detection from Sentinel-2"
(arXiv:2310.11622) from the scale knobs that grow the test run into the real
one; every deviation from the paper is documented in
``docs/design_decisions.md`` §6. Pure Python, no torch import, so it is cheap
to import anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..config import BANDS, COUNT_CELL_AREA_FACTOR
from ..datasets.schema import META_CHANNELS
from ..paths import artifacts_root, cache_dir

# Per-frame metadata vector: relative time; sin/cos incidence azimuth and
# incidence zenith (joined from the angles index); sin/cos solar azimuth and
# solar zenith (computed); lat, lon.  sin/cos has no 0°/360° discontinuity.
# The paper's HR-view channels are removed — labels are OBT rasters, so there
# is no teacher-image geometry to encode. The portable column contract lives
# in ``ssd_rs.datasets.schema`` and is re-exported here for existing callers.
IN_CHANNELS = len(BANDS) + META_CHANNELS  # 13 spectral + 9 metadata = 22
DEFAULT_EFFECTIVE_BATCH = 32
DEFAULT_EVAL_THRESHOLDS = tuple(round(value / 20, 2) for value in range(1, 20))


def default_cache_dir() -> Path:
    """Colab keeps /content across cell re-runs (wiped only on a full runtime
    restart); everywhere else use a folder next to the working directory."""
    return Path("/content/cache") if Path("/content").exists() else cache_dir()


def default_artifacts_dir() -> Path:
    """Keep unique run state outside the disposable cache by default."""
    return Path("/content") if Path("/content").exists() else artifacts_root()


@dataclass
class TrainingConfig:
    # ---- sample (scale knobs; the real run raises n_patches toward all
    #      7,901 and adds all label years 2016-2023)
    zone: int = 36
    years: tuple[int, ...] = (2019, 2022)  # label epochs to train on
    n_patches: int = 240                   # patches to sample (train + val)
    min_frames: int = 24                   # frames required in the window per epoch
    sample_seed: int = 0                   # independent of `seed`: same sample across runs

    # ---- stacks (paper methodology)
    t_frames: int = 32                     # stack depth (paper: 32)
    half_window_days: int = 540            # max |frame - label date| in days
    crop: int = 256                        # training crop @ 4 m (paper: 512; tiles are 300)

    # ---- train/val split (whole spatial blocks go to one side; no leakage)
    val_block_km: int = 12
    val_frac: float = 0.2

    # ---- optimisation (paper: Adam, constant LR, effective batch 256, 500k steps)
    learning_rate: float = 3e-4
    # ``constant`` preserves historical behavior. ``cosine`` decays from
    # learning_rate to min_learning_rate over opt_steps and is derived from
    # optimizer_step, so it resumes exactly without separate scheduler state.
    learning_rate_schedule: str = "constant"
    min_learning_rate: float = 0.0
    learning_rate_schedule_start_step: int = 0
    opt_steps: int = 1500                  # Adam updates, not accumulated micro-batches
    eval_every: int = 250                  # Adam updates; validation cadence
    checkpoint_every: int = 0              # 0 = eval_every; may be cheaper than validation
    report_every: int = 5                  # concise training-progress cadence, in Adam updates
    presence_loss_weight: float = 1.0
    # Presence supervision separates shape overlap from probability fidelity.
    # These weights make that trade-off explicit and persist it in run.json.
    soft_dice_loss_weight: float = 1.0
    brier_loss_weight: float = 0.0
    # Direct reconstruction of the fractional raster's spatial derivatives.
    # Unlike auxiliary boundary heads, these losses act on the delivered
    # presence probability and require no checkpoint-incompatible parameters.
    presence_gradient_loss_weight: float = 0.0
    presence_laplacian_loss_weight: float = 0.0
    # Geometry supervision is derived deterministically from the native
    # fractional Open Buildings presence raster. Both terms operate on the
    # existing presence output, preserving checkpoint/inference compatibility.
    boundary_loss_weight: float = 0.0
    boundary_distance_loss_weight: float = 0.0
    boundary_presence_threshold: float = 0.3
    boundary_radius: int = 1
    boundary_tolerance: int = 2
    boundary_distance_radius: int = 4
    # Optional high-resolution geometry branch. Its presence residual is
    # zero-initialized, so an older checkpoint starts with identical presence
    # predictions while the new boundary/distance representation learns.
    geometry_auxiliary_heads: bool = False
    boundary_head_loss_weight: float = 0.0
    distance_head_loss_weight: float = 0.0
    geometry_head_lr_multiplier: float = 1.0
    # Optional pixel-aligned presence refinement. It bypasses the decoder's
    # interpolation-heavy multi-scale mixture and combines its output with
    # HRNet's native highest-resolution temporal feature stream. The final
    # residual is zero-initialized for exact historical-checkpoint transfer.
    high_resolution_decoder: bool = False
    high_resolution_decoder_lr_multiplier: float = 1.0
    count_loss_weight: float = 1.0
    height_loss_weight: float = 0.1
    pos_weight: float | None = None        # soft labels: start unweighted
    # The count map stores mean native 0.5 m centroid density in each 4 m
    # output cell.  Its values stay small for stable pixel supervision; sums
    # become building totals only after multiplication by this area factor.
    count_target_scale: float = 100.0
    count_cell_area_factor: float = COUNT_CELL_AREA_FACTOR
    count_tile_loss_weight: float = 0.25
    # Optional mission-specific paired-year objective. When enabled, training
    # batches contain adjacent records from the same location in
    # ``paired_training_years`` order and both years use identical crop
    # offsets. The Huber loss operates on count deltas measured in
    # ``paired_count_delta_scale``-building units.
    paired_count_loss_weight: float = 0.0
    paired_count_delta_scale: float = 100.0
    paired_training_years: tuple[int, int] = (2019, 2022)
    normalize_bands: bool = True           # train-only per-band reflectance statistics
    eval_threshold: float = 0.3            # headline prediction/label threshold
    # Sweep the prediction threshold while holding the soft-label threshold
    # fixed at ``eval_threshold``.  This exposes calibration separately from
    # representation quality instead of treating 0.3 as automatically best.
    eval_thresholds: tuple[float, ...] = DEFAULT_EVAL_THRESHOLDS
    # ``center`` is the inexpensive historical metric. ``sliding`` covers the
    # complete 300x300 label tile with overlapping model-sized windows.
    # ``fixed-max-presence`` is a label-selected memorization diagnostic only.
    eval_mode: str = "sliding"
    eval_stride: int = 0                   # 0 = model crop width (edge-aligned)

    # Crop selection deliberately retains uniform negatives while spending
    # more updates on rare building pixels and building/background edges.
    # ``deterministic-grid`` consumes stable, label-independent offsets emitted
    # by the materialized dataset. ``fixed-max-presence`` remains diagnostic.
    crop_sampling: str = "label-aware"
    positive_crop_prob: float = 0.3
    edge_crop_prob: float = 0.2
    crop_presence_threshold: float = 0.05

    # ---- model
    backbone: str = "hrnet_w18"            # scaling: "hrnet_w48"
    # Start the timm backbone from ImageNet weights unless an initialization
    # ablation explicitly requests random weights.  This is recorded in each
    # run manifest so comparisons do not silently mix initialization schemes.
    pretrained_backbone: bool = True

    # ---- run
    seed: int = 0
    loader_workers: int = 4
    # A worker holds this many complete batches ahead of the consumer.  Large
    # frame stacks make a physical batch hundreds of MiB in host RAM, so the
    # loader applies an additional safety cap for batches >= 16.
    loader_prefetch: int = 4
    # Decode the immutable, frozen TIFF stacks once into local .npy arrays.
    # This trades local disk for less CPU/GDAL work during GPU training.
    decoded_cache: bool = False
    cache_dir: Path = field(default_factory=default_cache_dir)
    # Where run artifacts (sample/frames/manifest, checkpoints, metrics) are
    # written.  None -> ``cache_dir/runs`` (the historical location).  On an
    # HPC set this to a backed-up path such as ``$HOME/ssd_rs-runs`` so runs do
    # not live only in unbacked scratch.  ``upload_artifacts`` controls whether
    # they are ALSO mirrored to the GCS bucket: True on gcloud (the durable
    # store), False on an HPC that keeps runs locally and syncs on demand with
    # scripts/gcs_sync.py.
    artifacts_dir: Path | None = field(default_factory=default_artifacts_dir)
    upload_artifacts: bool = True


@dataclass
class Tier:
    """GPU-dependent execution shape. The stride-1 stem (paper) at crop 256
    x 32 frames stores >100 GB of encoder activations if run naively — even an
    A100-40GB needs gradient checkpointing plus a small per-step batch (the
    effective batch is preserved via accumulation)."""

    crop: int
    batch: int
    accum: int          # effective batch = batch * accum
    fusion: str         # "interleaved" (preferred) | "late" (low-memory fallback)
    stride1: bool       # stem stride surgery (paper) — A100-class only


def select_tier(gpu_memory_gb: float, config: TrainingConfig) -> Tier:
    """The notebook's GPU tiers. A100-80: interleaved fusion at full crop.
    A100-40: interleaved at a reduced crop (fusion couples the frames, so
    memory is checkpointed per STAGE, which peaks higher than per-frame-chunk
    checkpointing did). L4/24 GB: the empirically tested throughput tier uses
    a standard stem, crop 128, interleaved fusion and physical batch 32; it
    occupied the available memory safely and accumulation did not improve
    throughput. Sub-20 GB GPUs and CPU retain the conservative late-fusion
    fallback.

    The L4 boundary is deliberately 20 GiB rather than a marketing model
    name: CUDA reports an L4 as roughly 22.5 GiB. This also keeps 16 GiB T4s
    out of a configuration that has not been memory-qualified there.

    If interleaved OOMs on your A100 allocation, the fallback that keeps the
    stride-1 stem is ``fusion="late"``."""
    if gpu_memory_gb >= 70:
        return Tier(crop=config.crop, batch=1, accum=DEFAULT_EFFECTIVE_BATCH,
                    fusion="interleaved", stride1=True)
    if gpu_memory_gb >= 30:
        return Tier(crop=192, batch=1, accum=DEFAULT_EFFECTIVE_BATCH,
                    fusion="interleaved", stride1=True)
    if gpu_memory_gb >= 20:
        return Tier(crop=128, batch=DEFAULT_EFFECTIVE_BATCH, accum=1,
                    fusion="interleaved", stride1=False)
    return Tier(crop=128, batch=2, accum=DEFAULT_EFFECTIVE_BATCH // 2,
                fusion="late", stride1=False)
