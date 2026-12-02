"""Output blocks on the frozen patch grid (docs/inference_methodology.md §9.1).

The unit of GPU work is a square **core** of whole 1200 m patches plus a
**halo** margin of surrounding imagery. Cores exactly partition each zone's
output grid — every 4 m cell is predicted and counted exactly once — while
windows (core + halo) give the model the context it never had at patch edges
during training. Shards group blocks for manifest storage, Cloud Score+
screening and worker assignment (§6).

Everything here is integer metre arithmetic anchored on the frozen grid
(X0, Y0), so block corners inherit the archive's corner-naming convention and
every window sits on the zone's absolute 60 m lattice by construction — which
:func:`assert_lattice_aligned` still verifies, because a misaligned read
window must be a hard failure, never a resample (§5.2).
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import PATCH_M, SCALE, X0, Y0
from .config import LATTICE_M, OUTPUT_SCALE, InferenceConfig

Bounds = tuple[int, int, int, int]  # (minx, miny, maxx, maxy) in zone metres


def assert_lattice_aligned(bounds: Bounds, what: str = "window") -> None:
    """Hard failure when any edge leaves the zone's 60 m lattice (§5.2)."""
    misaligned = [value for value in bounds if value % LATTICE_M]
    if misaligned:
        raise ValueError(
            f"{what} bounds {bounds} leave the {LATTICE_M} m lattice: "
            f"{misaligned} — refusing to read (never resample)")


@dataclass(frozen=True)
class Block:
    """One output unit: a core that is written and a window that is read."""

    zone: int
    minx: int          # core lower-left corner, frozen-grid aligned
    miny: int
    core_m: int
    halo_m: int

    def __post_init__(self) -> None:
        if (self.minx - X0) % self.core_m or (Y0 - self.miny) % self.core_m:
            raise ValueError(
                f"core corner ({self.minx}, {self.miny}) is not on the "
                f"{self.core_m} m block partition anchored at ({X0}, {Y0})")
        assert_lattice_aligned(self.window_bounds, "block window")

    @property
    def name(self) -> str:
        """Lower-left corner naming, like the archive's patches."""
        return f"{self.zone}N_{self.minx}_{self.miny}_{self.core_m}"

    @property
    def core_bounds(self) -> Bounds:
        return (self.minx, self.miny, self.minx + self.core_m, self.miny + self.core_m)

    @property
    def window_bounds(self) -> Bounds:
        return (self.minx - self.halo_m, self.miny - self.halo_m,
                self.minx + self.core_m + self.halo_m,
                self.miny + self.core_m + self.halo_m)

    @property
    def window_pixels(self) -> int:
        """Window side length at the native 10 m imagery scale."""
        return (self.core_m + 2 * self.halo_m) // SCALE

    @property
    def output_pixels(self) -> int:
        """Window side length at the 4 m output scale."""
        return (self.core_m + 2 * self.halo_m) // OUTPUT_SCALE

    @property
    def core_slice(self) -> tuple[slice, slice]:
        """The core's (row, col) slice within the 4 m window — the hard crop
        that is written; the halo is discarded (§9.1)."""
        margin = self.halo_m // OUTPUT_SCALE
        side = self.core_m // OUTPUT_SCALE
        return (slice(margin, margin + side), slice(margin, margin + side))

    def core_transform(self) -> tuple[float, float, float, float, float, float]:
        """Affine of the written core at the 4 m output scale, in
        rasterio/EE coefficient order (a, b, c, d, e, f) like
        :func:`ssd_rs.config.grid_transform`."""
        return (float(OUTPUT_SCALE), 0.0, float(self.minx),
                0.0, float(-OUTPUT_SCALE), float(self.miny + self.core_m))

    def patch_names(self) -> list[str]:
        """The whole 1200 m archive patches this core is made of."""
        patches_per_side = self.core_m // PATCH_M
        return [
            f"{self.zone}N_{self.minx + i * PATCH_M}_{self.miny + j * PATCH_M}_{PATCH_M}"
            for j in range(patches_per_side) for i in range(patches_per_side)
        ]


@dataclass(frozen=True)
class Shard:
    """A square group of blocks: one manifest, one state file, one worker."""

    zone: int
    minx: int
    miny: int
    shard_m: int
    core_m: int
    halo_m: int

    @property
    def name(self) -> str:
        return f"{self.zone}N_{self.minx}_{self.miny}_{self.shard_m}"

    @property
    def bounds(self) -> Bounds:
        return (self.minx, self.miny, self.minx + self.shard_m, self.miny + self.shard_m)

    @property
    def screen_bounds(self) -> Bounds:
        """Shard bounds grown by the halo: covers every member block window,
        so one Cloud Score+ request screens the whole shard (§4.3, §6)."""
        return (self.minx - self.halo_m, self.miny - self.halo_m,
                self.minx + self.shard_m + self.halo_m,
                self.miny + self.shard_m + self.halo_m)

    @property
    def screen_pixels(self) -> int:
        return (self.shard_m + 2 * self.halo_m) // SCALE

    def blocks(self) -> list[Block]:
        per_side = self.shard_m // self.core_m
        return [
            Block(self.zone, self.minx + i * self.core_m,
                  self.miny + j * self.core_m, self.core_m, self.halo_m)
            for j in range(per_side) for i in range(per_side)
        ]

    def block_screen_slice(self, block: Block) -> tuple[slice, slice]:
        """A block window's (row, col) slice inside this shard's screen array
        (10 m pixels, row 0 = the screen window's top edge)."""
        left, bottom, right, top = block.window_bounds
        screen_left, _, _, screen_top = self.screen_bounds
        col = (left - screen_left) // SCALE
        row = (screen_top - top) // SCALE
        side = block.window_pixels
        return (slice(row, row + side), slice(col, col + side))


def block_containing(zone: int, x: float, y: float,
                     config: InferenceConfig) -> Block:
    core = config.core_m
    minx = X0 + ((int(x) - X0) // core) * core
    miny = Y0 - ((Y0 - int(y)) // core + 1) * core
    return Block(zone, minx, miny, core, config.halo_m)


def blocks_for_bounds(zone: int, bounds: Bounds,
                      config: InferenceConfig) -> list[Block]:
    """Every block whose CORE intersects ``bounds`` (window overlap alone does
    not create work: halos are read, only cores are written)."""
    minx, miny, maxx, maxy = bounds
    core = config.core_m
    first_i = (int(minx) - X0) // core
    last_i = -((X0 - int(maxx)) // core) - 1        # ceil((maxx - X0)/core) - 1
    first_j = (Y0 - int(maxy)) // core
    last_j = -((int(miny) - Y0) // core) - 1
    blocks = []
    for j in range(first_j, last_j + 1):
        for i in range(first_i, last_i + 1):
            blocks.append(Block(zone, X0 + i * core, Y0 - (j + 1) * core,
                                core, config.halo_m))
    return blocks


def blocks_for_geometry(zone: int, geometry, config: InferenceConfig) -> list[Block]:
    """Blocks whose core intersects a shapely geometry in zone UTM metres —
    the national land-grid path (§8): pass the intended South Sudan boundary
    projected to the zone, and record its source in the run manifest."""
    from shapely.geometry import box

    minx, miny, maxx, maxy = geometry.bounds
    candidates = blocks_for_bounds(zone, (int(minx), int(miny),
                                          int(maxx) + 1, int(maxy) + 1), config)
    return [block for block in candidates
            if geometry.intersects(box(*block.core_bounds))]


def shard_of(block: Block, config: InferenceConfig) -> Shard:
    shard_m = config.shard_m
    minx = X0 + ((block.minx - X0) // shard_m) * shard_m
    miny = Y0 - ((Y0 - block.miny - 1) // shard_m + 1) * shard_m
    return Shard(block.zone, minx, miny, shard_m, config.core_m, config.halo_m)


def group_by_shard(blocks: list[Block],
                   config: InferenceConfig) -> dict[Shard, list[Block]]:
    """Stable shard -> member blocks mapping (row-major within each shard)."""
    grouped: dict[Shard, list[Block]] = {}
    for block in blocks:
        grouped.setdefault(shard_of(block, config), []).append(block)
    for members in grouped.values():
        members.sort(key=lambda b: (-b.miny, b.minx))
    return grouped


def parse_block_name(name: str, config: InferenceConfig) -> Block:
    zone_part, minx, miny, size = name.split("_")
    if not zone_part.endswith("N"):
        raise ValueError(f"unexpected block name {name!r}")
    if int(size) != config.core_m:
        raise ValueError(f"block {name!r} has core {size} m; "
                         f"this run uses {config.core_m} m")
    return Block(int(zone_part[:-1]), int(minx), int(miny),
                 config.core_m, config.halo_m)
