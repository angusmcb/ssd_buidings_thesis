"""Inference-run configuration and artifact paths.

Pure Python (no ee/torch/rasterio imports) so it is cheap to import anywhere.
The frame-acceptance thresholds are imported from the frozen archive constants
rather than redeclared: inference must select frames by the same rule training
data was selected by (docs/inference_methodology.md §4).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..config import (
    CS_CLEAR,
    INFERENCE_PREFIX,
    MAX_CLOUD_FRAC,
    MIN_COVERAGE,
    PATCH_M,
    SCALE,
)
from ..paths import cache_dir

# The 60 m lattice every read window must sit on (§5.2): ESA anchors every
# MGRS tile of a zone on the zone's absolute 60 m grid, and 10/20/60 m bands
# only align on multiples of it.
LATTICE_M = 60

MANIFEST_FORMAT_VERSION = 1

OUTPUT_SCALE = 4  # m/px — the label/prediction grid

# Published per-block products (§9.2). A GeoTIFF is single-dtype, so each
# product is its own single-band image at its natural type, sized for the
# scaling to national/multi-year and the public-release pipeline:
#   presence — building probability as 0..100 percent, uint8 (nodata 255;
#              0 is a valid "no building" value);
#   count    — per-cell building-count contribution (density x
#              count_cell_area_factor), float32, so the raster sum is the
#              building total.  Sub-epsilon values are zeroed (see
#              InferenceConfig.count_zero_epsilon), which is what makes the
#              file small; float32 (not float16) because float16 GeoTIFFs are
#              not portable across GDAL/QGIS versions.
# Height and the genuine-frame count are dropped from the published product;
# the frame count is retained as a per-image tag.
OUTPUT_PRODUCTS = ("presence", "count")
PRESENCE_SCALE = 100
PRESENCE_NODATA = 255


def inference_prefix(run_name: str) -> str:
    return f"{INFERENCE_PREFIX}/{run_name}"


def run_manifest_blob(run_name: str) -> str:
    return f"{inference_prefix(run_name)}/run.json"


def shard_manifest_prefix(run_name: str, shard_name: str) -> str:
    return f"{inference_prefix(run_name)}/manifests/{shard_name}"


def shard_state_blob(run_name: str, shard_name: str) -> str:
    return f"{inference_prefix(run_name)}/state/{shard_name}.parquet"


def block_output_blob(run_name: str, zone: int, year: int, block_name: str,
                      product: str) -> str:
    return (f"{inference_prefix(run_name)}/z{zone}/y{year}/{product}"
            f"/{block_name}.tif")


def default_cache_dir() -> Path:
    return cache_dir()


@dataclass
class InferenceConfig:
    """One national-inference version. Everything here is frozen into
    ``run.json`` before any GPU work so a rerun cannot silently drift (§7)."""

    run_name: str = "infer_test"
    zone: int = 36
    years: tuple[int, ...] = (2019, 2022)     # target years (anchor = 30 June)

    # ---- source checkpoint (resolved to URI + checksum in run.json)
    checkpoint_run: str | None = None         # training run name -> its final.pt
    checkpoint_uri: str | None = None         # explicit gs:// checkpoint object

    # ---- temporal selection (must match training; §5.3). The normative
    # selection implementation is ssd_rs.training.data.select_stack_frames —
    # these only parameterize it. Changing them (e.g. a future backwards-only
    # mode) is a separately versioned pipeline, not a tweak.
    t_frames: int = 32
    half_window_days: int = 540

    # ---- frame acceptance (frozen archive rule, §4)
    cs_clear: float = CS_CLEAR
    max_cloud_frac: float = MAX_CLOUD_FRAC
    min_coverage: float = MIN_COVERAGE

    # ---- output blocks (§9.1). The unit of GPU work is a square core of
    # whole 1200 m patches plus a halo margin; only the core is written.
    # halo_m must be a multiple of 60 so every read window stays
    # lattice-aligned; 240 m is the §9.1 starting point, validated by the
    # margin gate before national use. Block size beyond the margin is a
    # throughput/memory knob: a 3x3 core is a 1020 px 4 m window through a
    # stride-1 encoder over 32 frames (A100-class); drop to 2x2 or 1x1 on
    # smaller GPUs — halo overhead rises from ~30 % to ~100 % of core area.
    block_core_patches: int = 3               # core = 3x3 patches = 3600 m
    halo_m: int = 240

    # ---- shards (§6): the unit of worker assignment, manifest storage and
    # Cloud Score+ screening. A shard is a square group of blocks; its
    # screening request must stay under the 48 MB computePixels response cap.
    shard_blocks: int = 4                     # shard = 4x4 blocks

    # ---- raw-input pipeline (§6)
    fetch_mode: str = "object"                # "object" (download JP2s) | "window"
    cache_bytes: int = 32 * 2**30             # bounded local cache budget
    producer_workers: int = 4                 # CPU stack-assembly threads
    queue_depth: int = 4                      # prepared stacks ahead of the GPU
    # Treatment of valid-but-dark pixels whose harmonized DN would be negative
    # (raw DN < 1000 after Processing Baseline 04.00) — a §5.1 known unknown,
    # pinned down empirically by verify.compare_archive_pairs. Recorded in
    # run.json so the choice is part of the run's identity.
    dark_dn_policy: str = "clamp0"            # "clamp0" | "clamp1"

    # ---- published output (§9.2). Count cells below this contribution are
    # written as exactly 0. Empty land otherwise carries the softplus tail's
    # tiny-but-nonzero density (never exactly 0), which neither compresses nor
    # helps a national total; zeroing it shrinks files by ~5-85x and removes
    # the §8 rural false-positive accumulation. 1e-4 building/cell is far
    # below any genuine partial-building density, so a real fragment reading
    # below it is a model-recall problem, not a storage one. Frozen in
    # run.json and applied identically every year, so the tiny induced
    # undercount is a consistent bias that cancels under year-differencing.
    count_zero_epsilon: float = 1e-4

    # ---- storage
    cache_dir: Path = field(default_factory=default_cache_dir)
    output_dir: Path | None = None            # local output root (None -> bucket only)
    upload_outputs: bool = True

    def __post_init__(self) -> None:
        if self.block_core_patches < 1:
            raise ValueError("block_core_patches must be at least 1")
        if self.halo_m < 0 or self.halo_m % LATTICE_M:
            raise ValueError(f"halo_m must be a non-negative multiple of {LATTICE_M} m")
        if self.shard_blocks < 1:
            raise ValueError("shard_blocks must be at least 1")
        if self.fetch_mode not in {"object", "window"}:
            raise ValueError("fetch_mode must be 'object' or 'window'")
        if self.dark_dn_policy not in {"clamp0", "clamp1"}:
            raise ValueError("dark_dn_policy must be 'clamp0' or 'clamp1'")
        if self.count_zero_epsilon < 0:
            raise ValueError("count_zero_epsilon must be non-negative")
        if self.t_frames < 1:
            raise ValueError("t_frames must be at least 1")
        if not self.years:
            raise ValueError("at least one target year is required")
        if self.checkpoint_run is not None and self.checkpoint_uri is not None:
            # planning requires exactly one; verification tools may use neither
            raise ValueError("set at most one of checkpoint_run / checkpoint_uri")

    @property
    def core_m(self) -> int:
        return self.block_core_patches * PATCH_M

    @property
    def window_m(self) -> int:
        return self.core_m + 2 * self.halo_m

    @property
    def shard_m(self) -> int:
        return self.shard_blocks * self.core_m

    @property
    def window_pixels_10m(self) -> int:
        return self.window_m // SCALE

    @property
    def anchor_dates(self) -> dict[int, str]:
        """Training's label-epoch anchor (§5.3): 30 June of the target year."""
        return {year: f"{year}-06-30" for year in self.years}
