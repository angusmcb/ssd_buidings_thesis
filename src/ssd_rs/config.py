"""Frozen constants shared across the Sentinel-2 / Open Buildings pipeline.

Pure Python — no `ee`/`geemap`/GCS imports — so it is cheap to import
anywhere (export scripts, training notebooks, a VM worker). The grid anchors
here are FROZEN: every archive frame and label tile is aligned to them, so
changing X0/Y0/PATCH_M would desynchronise the whole dataset.
"""
from __future__ import annotations

# ---- GCP targets
EE_PROJECT = "earthengine-experiment"
BUCKET = "humanitarian_buildings"
# Archive root within the bucket: imagery (z{zone}/), labels/, index/, state/.
# v2 re-encoded v1's deflate tiles as zstd single-strip (see
# tiff_creation_options); v1 is frozen and kept only as a fallback copy.
PREFIX = "s2cp/v2"
V1_PREFIX = "s2cp/v1"                  # frozen deflate-era archive (read-only)
# Dated HOT campaigns use targeted 540 m exports. Keep these source pixels and
# their state/index files physically separate from the national OBT-selected
# archive: the selection rule, grid and completeness claims are different.
# HOT v1 never entered use, so v2 is the only supported HOT dataset contract.
HOT_PREFIX = "hot/v2"
HOT_S2_PREFIX = f"{HOT_PREFIX}/s2"
HOT_SIDE_M = 540
HOT_S2_PIXELS = 54
HOT_LABEL_PIXELS = 135
HOT_LATTICE_M = 60
# Run artifacts live OUTSIDE the versioned archive: re-encoding or extending
# the imagery must never orphan checkpoints or inference outputs.
MODELS_PREFIX = "models"               # training runs: models/{run_name}/...
INFERENCE_PREFIX = "inference"         # inference runs and cached boundary
# Versioned derived training datasets. The TIFF archive remains canonical.
DATASETS_PREFIX = "datasets"

# ---- frozen patch grid (never change once the archive has files)
SCALE = 10                            # m/px for the imagery archive
PATCH_PX = 120
PATCH_M = SCALE * PATCH_PX            # 1200 m tiles; multiple of 60 -> S2 lattice
X0 = 0
Y0 = 1195 * PATCH_M                   # 1,434,000 m; multiple of 60, north of SSD

# ---- Sentinel-2 bands stored per frame (13 spectral + QA60 + Cloud Score+)
BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9",
         "B10", "B11", "B12"]
ALL_BANDS = BANDS + ["QA60", "cs_cdf"]

# ---- Open Buildings label grid, on the SAME frozen anchors as the imagery
# (4 m = OB effective resolution, so 300 px per 1200 m tile = 2.5x the 120 px
# imagery). Stored uint16: fraction x10000, height x100 (cm), presence x10000.
LABEL_SCALE = 4
LABEL_PX = PATCH_M // LABEL_SCALE      # 300
# Open Buildings Temporal is native 0.5 m. ``building_fractional_count`` is
# a centroid-density raster whose native-pixel sum estimates building count.
# A 4 m label pixel therefore represents the *mean* density of 8 x 8 native
# cells; multiply an integrated 4 m map by this factor to obtain buildings.
LABEL_NATIVE_SCALE = 0.5
COUNT_CELL_AREA_FACTOR = int((LABEL_SCALE / LABEL_NATIVE_SCALE) ** 2)  # 64
LABEL_BANDS = ["building_fractional_count", "building_height", "building_presence"]
LABEL_MULT = {"building_fractional_count": 10000.0,
              "building_height": 100.0,
              "building_presence": 10000.0}

# ---- area of interest / tile selection
ZONES = (36,)                        # South Sudan spans UTM 35N/36N; 36 first
SSD_BBOX = (24.10, 3.40, 36.00, 12.30)   # lon/lat, generous
BORDER_BUFFER_M = 10_000             # keep border-straddling settlements
MIN_DENSITY = 0.5                    # buildings/ha (OB max over years) per tile

# ---- frame acceptance (the paper's "no opaque cloud pixel" rule, via CS+)
MAX_SCENE_CLOUD = 90                 # scene-level prefilter for the granule index
CS_CLEAR = 0.60                      # cs_cdf >= this counts as clear
MAX_CLOUD_FRAC = 0.0                 # reject a frame on ANY cloudy patch pixel
MIN_COVERAGE = 1.0                   # required valid (B2>0) fraction

# ---- default archive span
START = "2016-01-01"
END = "2026-01-01"


def tiff_creation_options(height: int) -> dict:
    """Rasterio/GDAL creation options for every archive GeoTIFF (v2 format).

    zstd with a horizontal-differencing predictor decodes ~2x faster than
    deflate under GDAL and ~3.5x under tifffile. ``blockysize=height`` writes
    ONE strip per tile — GDAL's default ~8 KB strips put 60 tiny compressed
    segments in a 120 px tile, and per-segment overhead dominated decode time
    (this single-strip layout is the bulk of the speedup, not the codec).

    Level 9 keeps the live exporter network-bound. On the archive VM it encoded
    a representative frame in 32 ms versus 518 ms at level 19, while level 19
    saved only 5 % (138 KB versus 145 KB). Decode speed and pixels are
    independent of the encoder level. Offline archival transcodes may still
    use level 19 when write throughput is irrelevant.
    """
    return {"compress": "zstd", "zstd_level": 9, "predictor": 2,
            "blockysize": height}


def zone_crs(zone: int) -> str:
    return f"EPSG:326{zone}"


def grid_transform() -> list[float]:
    """The frozen affine (GDAL order) at the patch-tile scale."""
    return [PATCH_M, 0, X0, 0, -PATCH_M, Y0]
