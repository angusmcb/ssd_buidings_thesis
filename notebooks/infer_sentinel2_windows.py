# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Infer building presence from downloaded Sentinel-2 windows
#
# Read the plans and native SQLite cache produced by
# `download_sentinel2_windows.ipynb`. Load the **latest published weights** from
# `angusmcb/student-sentinel2-l2a-4-hrnet-w18-1m`, use four captures in saved
# newest-first order, and predict each **1 km cell in one forward pass** from
# its 1.6 km cached read. A 1408 m model window retains at least 160 m of
# surrounding context. Imagery is expanded and resized only
# in memory. The 1 m prediction grid is not 1 m source imagery resolution.
#
# Output: one **uint8 probability COG per 100 km MGRS square / target date**,
# values **0–100**, **255 nodata**, **ZSTD** compression, plus a static STAC
# Collection linking the COGs and the exact per-cell capture selections.
# Short four-capture selections remain nodata. Incomplete or absent tile/date
# pairs are reported and skipped; already downloaded dates can run now.
# Only model weights are downloaded; imagery comes from the existing cache.
# No source substitution, thresholding, or uploading occurs.
#
# Run on a GPU compute kernel from this checkout. Start with one tile and
# inspect the pilot before executing the full inference cell. Completed
# MGRS tile/date COGs are reused; an interrupted tile/date is rerun in full.
# One notebook owns an output directory; inference reads a complete published
# snapshot for the selected date. Model weights and architecture come from the same Hub revision;
# no `ssd_rs` Python imports or container rebuild are needed.

# %%
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time

from huggingface_hub import HfApi, hf_hub_download
import imagecodecs
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt
import pandas as pd
import pystac
from pystac.extensions.projection import ProjectionExtension
from pystac.extensions.raster import RasterBand, RasterExtension
import rasterio
from rasterio.shutil import copy as raster_copy
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from rasterio.windows import Window as RasterWindow
from rio_cogeo.cogeo import cog_validate
from shapely.geometry import box, mapping
import torch
from torchvision.transforms.v2 import functional as TF
from tqdm.auto import tqdm
from IPython.display import display

PROJECT_ROOT = next((path for path in (Path.cwd(), *Path.cwd().parents, Path.home() / "ssd_rs")
                     if (path / "config/s2_tiles_of_interest.csv").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Open from the checkout, or set PROJECT_ROOT to its HPC path")

# %% [markdown]
# ## Checkpoint, dates, tiles and storage
#
# Paths match the download notebook's defaults. `MGRS_TILES` starts with one
# tile. For the national run, replace it with
# `sorted(pd.read_csv(PROJECT_ROOT / "config/s2_tiles_of_interest.csv")["s2_tile"].unique())`.
# The initial 19 October BF16 sweep found batch 1 fastest. With the final FP16
# path, batch 2 was only ~2% faster and batch 8 slower; batch 1 stays the default.
# One-batch prefetch improved the measured BF16 400-cell loop by about 8%. See `reports/sentinel2-inference-tuning-20261019/report.md` for the
# full-tile result and resource guidance. Retune batching for a different GPU.
# `PLAN_ROOT` is the directory containing date directories, not a date directory.
# Only completed tile/date COGs are retained between runs. Outputs
# default to HOME/exports on HPC, outside the disposable imagery cache. Check
# your output quota before expanding: each uint8 tile is **10 GB uncompressed**,
# plus overviews. Compression depends on the predictions. Local scratch needs
# room for the input database, a 10 GB tile and COG construction.
# The COG driver may also use temporary disk while constructing overviews.

# %%
MODEL_REPOSITORY = "angusmcb/student-sentinel2-l2a-4-hrnet-w18-1m"
TARGET_DATES = ["2026-06-30"]
MGRS_TILES = ["35NKJ"]
DEVICE = "cuda"
BATCH_SIZE = 1  # RTX 4090: batch 2 gained only ~2%; retain the simpler, lower-memory default.

ON_HPC = bool(os.environ.get("SLURM_JOB_ID")) or (
    os.uname().sysname == "Linux" and (Path.home() / "scratch").is_dir()
)
BULK_ROOT = Path.home() / "scratch/ssd_rs" if ON_HPC else PROJECT_ROOT
CACHE_ROOT = Path(os.environ.get("SSD_RS_CACHE_DIR", BULK_ROOT / "cache")).expanduser()
PIXEL_CACHE = CACHE_ROOT / "sentinel2-window-native-v1"
PLAN_ROOT = Path(os.environ.get(
    "SSD_RS_INFERENCE_PLAN_DIR", Path.home() / "runs/sentinel2-window-downloads" if ON_HPC
    else PROJECT_ROOT / "data/inventories/sentinel2-window-downloads",
)).expanduser() / "newest4-365d-rounded1pct"
EXPORT_ROOT = (Path.home() if ON_HPC else PROJECT_ROOT) / "exports/sentinel2-student-presence"
STAGE_ROOT = Path(os.environ.get("SLURM_TMPDIR", os.environ.get("TMPDIR", tempfile.gettempdir())))
local_scratch = Path("/scratch") / os.environ.get("USER", "") / os.environ.get("SLURM_JOB_ID", "")
if ON_HPC and local_scratch.is_dir():
    STAGE_ROOT = local_scratch
STAGE_ROOT = STAGE_ROOT / "sentinel2-student-inference"
STAGE_ROOT.mkdir(parents=True, exist_ok=True)

print("Plans:", PLAN_ROOT, "\nPixels:", PIXEL_CACHE, "\nExports:", EXPORT_ROOT)

# %% [markdown]
# ## Download and load the latest model
#
# Resolve `main` once, then download `model.pt` and `modeling_sentinel2.py`
# at that exact commit. Execute the model definitions from your repository,
# with no dependency on the older package installed in the HPC image. This
# private repository uses your existing Hugging Face login (`hf auth login`).
# The Hub manages download caching. The resolved commit and weights checksum
# are retained in output metadata; each revision gets its own output directory
# so rerunning with newly published weights cannot reuse older predictions.
# Inference uses FP16 on CUDA and FP32 sigmoid, with fixed deterministic cuDNN
# algorithms. The 19 October comparison found FP16 faster and closer to an
# FP32 reference than BF16; see the tuning report for numerical differences. The saved validation threshold
# is only a display setting; COG values retain probabilities. No label-based
# translation is applied at inference.

# %%
model_revision = HfApi().model_info(MODEL_REPOSITORY, revision="main").sha
CHECKPOINT = Path(hf_hub_download(
    MODEL_REPOSITORY, "model.pt", revision=model_revision, cache_dir=CACHE_ROOT / "huggingface/hub",
))
with CHECKPOINT.open("rb") as stream:
    checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
model_source = Path(hf_hub_download(
    MODEL_REPOSITORY, "modeling_sentinel2.py", revision=model_revision, cache_dir=CACHE_ROOT / "huggingface/hub",
))
module_specification = importlib.util.spec_from_file_location("sentinel2_hub_model", model_source)
model_module = importlib.util.module_from_spec(module_specification)
module_specification.loader.exec_module(model_module)
checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
configuration = checkpoint["training_config"]
if (checkpoint["model"] != {"backbone": "hrnet_w18", "frames": 4, "in_channels": 12}
        or configuration["capture_indices"] != [0, 1, 2, 3] or configuration["output_scale"] != 4):
    raise ValueError("Expected a four-capture, 12-band L2A HRNet with a 1 m decoder")
model = model_module.TemporalHRNet(frames=4, bands=12, pretrained=False,
                                  temporal_fusion=configuration.get("temporal_fusion", "broadcast"))
model.load_state_dict(checkpoint["model_state"], strict=True)
model.eval().to(DEVICE)
model_information = dict(run_id=checkpoint["run_id"], step=checkpoint["step"],
                         threshold=checkpoint["validation"]["best_swept_threshold"])
del checkpoint
model_information.update(repository=MODEL_REPOSITORY, revision=model_revision,
                         filename="model.pt", checkpoint_sha256=checkpoint_sha256)
OUTPUT_ROOT = EXPORT_ROOT / model_revision / "whole1km-read1408-nearest-valid-fp16"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
print("Outputs:", OUTPUT_ROOT)
DISPLAY_THRESHOLD = model_information["threshold"]
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
display(model_information)

# %% [markdown]
# ## Read native observations and predict one 1 km cell
#
# Match the downloader's grid metadata exactly, including 60 m grid offsets.
# EE values are already harmonized: divide DN by 10,000 without another offset.
# Resize the entire 160-pixel / 1.6 km read to its exact 400-pixel / 4 m
# lattice, then take the northwest 352 × 352 pixels (1408 m) for one forward
# pass. Crop the 1 m output at rows/columns 160:1160 to retain the owned 1 km.
# Context is 160 m north/west and 248 m south/east. The rest of the cached
# read is unused context, not a differently scaled input.
#
# The two-cell GPU comparison was about 3.3× faster than 16 smaller predictions.
# Larger context changes some probabilities, especially at building edges; this
# is a new inference geometry, not byte-equivalent to the smaller-core method.
# Its outputs live under `whole1km-read1408-nearest-valid-fp16` to keep the methods
# and corrected masked-context reader separate from earlier predictions.

# %%
L2A_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
NATIVE_BANDS = {10: ("B02", "B03", "B04", "B08"),
                20: ("B05", "B06", "B07", "B8A", "B11", "B12"), 60: ("B01", "B09")}


def read_stack(connection, row):
    """Read exact products, expanding native grids and padding masked context in RAM."""
    observations = []
    expected_bounds = [int(row.minx) - 160, int(row.miny) - 440,
                       int(row.minx) + 1440, int(row.miny) + 1160]
    xs = expected_bounds[0] + (np.arange(160) + .5) * 10
    ys = expected_bounds[3] - (np.arange(160) + .5) * 10
    for rank in range(4):
        record = connection.execute(
            "SELECT metadata, payload FROM observations WHERE window_id=? AND product_id=?",
            (row.window_id, getattr(row, f"product_{rank}")),
        ).fetchone()
        if record is None:
            raise ValueError(f"Missing cached capture {row.window_id}, rank {rank}")
        metadata = json.loads(record[0])
        if metadata["read_bounds"] != expected_bounds or metadata["epsg"] != 32600 + int(row.tile[:2]):
            raise ValueError(f"Unexpected cache geometry: {row.window_id}")
        bands = {}
        with np.load(BytesIO(imagecodecs.zstd_decode(record[1])), allow_pickle=False) as native:
            for scale, names in NATIVE_BANDS.items():
                grid = metadata["grids"][str(scale)]
                columns = np.floor((xs - grid["left"]) / scale).astype(int)
                rows = np.floor((grid["top"] - ys) / scale).astype(int)
                values = native[f"scale_{scale}"][:, rows][:, :, columns]
                bands.update(zip(names, values))
            observation = np.stack([bands[name] for name in L2A_BANDS])
            if "halo_invalid" in native.files:
                invalid = np.unpackbits(native["halo_invalid"], count=160 * 160).reshape(160, 160).astype(bool)
                nearest = distance_transform_edt(invalid, return_distances=False, return_indices=True)
                observation[:, invalid] = observation[:, nearest[0][invalid], nearest[1][invalid]]
        observations.append(observation)
    return np.stack(observations)


def read_batch(database, rows):
    """Each prefetch task owns its read-only SQLite connection."""
    started = time.perf_counter()
    with closing(sqlite3.connect(Path(database).as_uri() + "?mode=ro", uri=True)) as connection:
        native = np.stack([read_stack(connection, row) for row in rows])
    return native, time.perf_counter() - started


def predict_batch(model, native):
    """Predict N independent 1 km cells; keep the four-capture and 4 m contracts."""
    device = next(model.parameters()).device
    count = len(native)
    with torch.inference_mode():
        values = torch.from_numpy(native).to(device, dtype=torch.float32) / 10_000
        values = TF.resize(values.flatten(0, 1), [400, 400]).reshape(count, 4, 12, 400, 400)[..., :352, :352]
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(values)
        logits = logits[:, 0, 160:1160, 160:1160].float()
        if logits.shape != (count, 1000, 1000) or not torch.isfinite(logits).all():
            raise ValueError("Invalid model logits; check inputs or floating-point overflow")
        return logits.sigmoid()


def predict_cell(model, native):
    """Single-cell view for the notebook pilot."""
    return predict_batch(model, native[None])[0].cpu().numpy()


def encode_probability(probabilities):
    """Round probabilities to integer percent; reserve 255 for missing values."""
    return np.where(np.isfinite(probabilities), np.rint(np.clip(probabilities, 0, 1) * 100), 255).astype("uint8")


def raster_profile(bounds, epsg):
    left, bottom, right, top = bounds
    return dict(driver="GTiff", width=int(right - left), height=int(top - bottom), count=1,
                dtype="uint8", crs=epsg, transform=from_origin(left, top, 1, 1), nodata=255,
                tiled=True, blockxsize=512, blockysize=512, compress="zstd", predictor=2,
                BIGTIFF="YES", SPARSE_OK="YES")


def publish_file(source, destination):
    """Expose only a closed, completely copied file on the destination filesystem."""
    destination = Path(destination)
    temporary = destination.with_name(destination.name + ".part")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def finish_cog(source, destination, tags):
    """Build portable COG tiles and averaged display overviews without reprojection."""
    with rasterio.open(source, "r+") as dataset:
        dataset.scales = (0.01,)
        dataset.offsets = (0.0,)
        dataset.set_band_description(1, "building_presence_probability")
        dataset.update_tags(**tags)
    local_cog = Path(source).with_name("presence.cog.tif")
    raster_copy(source, local_cog, driver="COG", compress="ZSTD", predictor="STANDARD",
                blocksize=512, BIGTIFF="YES", overview_resampling="AVERAGE", NUM_THREADS="2")
    valid, errors, warnings = cog_validate(str(local_cog), quiet=True)
    if not valid:
        raise ValueError(f"Invalid COG: {errors}")
    publish_file(local_cog, destination)
    local_cog.unlink()

# %% [markdown]
# ## Inspect plans and cache readiness
#
# Use the downloader's compact readiness report when available, otherwise scan
# its published database keys. Exact selected products are checked again after
# staging each database locally. Short selections are expected gaps. Missing or
# incomplete tile/date pairs are skipped; rerun this cell as downloads finish.
# The downloader stages changes locally and atomically replaces its published
# database, so an existing snapshot remains readable while another date downloads.
# A lock alone does not make an already downloaded date unavailable.

# %%
plans = {}
readiness = []
inventory_path = PLAN_ROOT / "cache_readiness.parquet"
inventory = pd.read_parquet(inventory_path) if inventory_path.exists() else pd.DataFrame()
for day in TARGET_DATES:
    for tile in MGRS_TILES:
        plan_path = PLAN_ROOT / day / f"{tile}.parquet"
        if not plan_path.exists():
            readiness.append(dict(target_date=day, tile=tile, status="missing plan",
                                  ready=0, short=None, pending=None))
            continue
        plan = pd.read_parquet(plan_path)
        if not (plan.tile.eq(tile).all() and plan.target_date.eq(day).all()
                and len(plan) == 10_000 and plan.window_id.is_unique
                and len(plan[["minx", "miny"]].drop_duplicates()) == 10_000
                and np.array_equal(np.sort(plan.minx.unique()), plan.minx.min() + np.arange(100) * 1000)
                and np.array_equal(np.sort(plan.miny.unique()), plan.miny.min() + np.arange(100) * 1000)):
            raise ValueError(f"Expected the complete 100 km tile plan: {tile}, {day}")
        database = PIXEL_CACHE / tile / f"{tile}.sqlite"
        complete = plan.selected_count.eq(4)
        if not database.exists():
            status = "downloading" if database.with_suffix(".lock").exists() else "not downloaded"
            readiness.append(dict(target_date=day, tile=tile, status=status, ready=0,
                                  short=int((~complete).sum()), pending=int(complete.sum())))
            continue
        summary = inventory.loc[inventory.tile.eq(tile) & inventory.target_date.eq(day)] if len(inventory) else inventory
        if (len(summary) == 1 and int(summary.iloc[0].pending_windows) == 0
                and int(summary.iloc[0].ready_windows) == int(complete.sum())
                and int(summary.iloc[0].short_selection) == int((~complete).sum())):
            # The downloader's compact report avoids scanning 106 shared databases.
            # Exact products are checked again on the staged local snapshot.
            ready = complete.copy()
        else:
            with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
                available = set(connection.execute("SELECT window_id, product_id FROM observations"))
            ready = complete.copy()
            for rank in range(4):
                ready &= np.array([key in available for key in zip(plan.window_id, plan[f"product_{rank}"])], dtype=bool)
        pending = int((complete & ~ready).sum())
        readiness.append(dict(target_date=day, tile=tile, status="ready" if pending == 0 else "incomplete",
                              ready=int(ready.sum()), short=int((~complete).sum()), pending=pending))
        if pending == 0:
            plans[day, tile] = plan
readiness = pd.DataFrame(readiness)
display(readiness)
if not plans:
    raise RuntimeError("No selected tile/date pair is fully downloaded yet; rerun readiness after downloads finish")
print(f"{len(plans)} ready tile/date pairs; {len(readiness) - len(plans)} skipped")

# %% [markdown]
# ## Pilot: one cached cell, timing and visual inspection
#
# This reads four local BLOBs, about 2.46 MB of expanded uint16 spectral data.
# No imagery network requests. The first pass includes GPU warmup and is not
# a whole-tile throughput estimate. Inspect additional cells by changing
# `pilot_row`, including neighbouring cells at selection boundaries. Different
# capture selections can still produce 1 km seams. The two-cell comparison is
# not a national accuracy or seam-validation study.

# %%
pilot_pair = next((key for key, plan in plans.items() if plan.selected_count.eq(4).any()), None)
if pilot_pair is None:
    raise RuntimeError("Ready plans contain only short selections; no four-capture cell is available for the pilot")
pilot_day, pilot_tile = pilot_pair
pilot_plan = plans[pilot_day, pilot_tile]
pilot_row = next(pilot_plan.loc[pilot_plan.selected_count.eq(4)].itertuples(index=False))
pilot_database = PIXEL_CACHE / pilot_tile / f"{pilot_tile}.sqlite"
with closing(sqlite3.connect(pilot_database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
    pilot_native = read_stack(connection, pilot_row)
started = time.perf_counter()
pilot_probability = predict_cell(model, pilot_native)
pilot_seconds = time.perf_counter() - started
print(f"{pilot_row.window_id}: {pilot_seconds:.2f} s including any GPU warmup")
display(pd.DataFrame([dict(rank=rank, product=getattr(pilot_row, f"product_{rank}"),
                           sensing=getattr(pilot_row, f"sensing_{rank}")) for rank in range(4)]))
figure, axes = plt.subplots(1, 3, figsize=(15, 5))
rgb = pilot_native[0, [3, 2, 1], 16:116, 16:116].transpose(1, 2, 0)
axes[0].imshow(np.clip(rgb / 3000, 0, 1)); axes[0].set_title("Newest capture, 1 km core")
axes[1].imshow(pilot_probability, vmin=0, vmax=1); axes[1].set_title("Presence probability")
axes[2].imshow(pilot_probability >= DISPLAY_THRESHOLD, vmin=0, vmax=1)
axes[2].set_title(f"Display only: threshold {DISPLAY_THRESHOLD:.3f}")
for axis in axes:
    axis.axis("off")
plt.show()

# %% [markdown]
# ## Infer tiles and write COGs
#
# Execute this cell after inspecting the pilot. Write each 1 km prediction
# straight into one temporary tile TIFF on node-local scratch, in geographic
# row order. After the entire tile/date finishes, convert that TIFF to a COG
# and publish it atomically. There are no 20 km output files, intermediate
# mosaic, or checkpoints inside a tile. An interrupted tile/date is rerun;
# completed tile/date COGs are checked against their selections and skipped.
#
# Each input tile database is staged once for all dates. Only the ready pairs
# above are processed; rerun readiness to add newly downloaded tiles. No
# full-tile array is allocated. Unwritten TIFF pixels retain nodata 255.
# `BATCH_SIZE` independent cells share each forward pass. One reader decodes the
# next batch while the GPU predicts; only one batch is prefetched. Quantize on
# the GPU before copying uint8 output to RAM. Per-tile timings separate staging,
# inference wall time, decoder work, exposed waiting, prediction, writes and COG
# publication. Decoder time overlaps GPU work, so these timings are not additive.
# Keep the output directory single-writer. These edits take effect on the next
# execution of this cell; they do not change a cell already running.

# %%
run_settings = dict(model=model_information, output_core_metres=1000, prediction_window_metres=1408,
                    halo_north_west_metres=160, halo_south_east_metres=248,
                    halo_padding="nearest_valid", inference_dtype="float16" if DEVICE.startswith("cuda") else "float32",
                    cudnn_deterministic=True,
                    output_resolution_metres=1, probability_scale=0.01, nodata=255,
                    compression="ZSTD", quality="rounded SCL bad percent <=1; 365-day lookback")
settings_path = OUTPUT_ROOT / "inference.json"
if settings_path.exists() and json.loads(settings_path.read_text()) != run_settings:
    raise ValueError("Output directory belongs to different inference settings")
settings_path.write_text(json.dumps(run_settings, indent=2) + "\n")

for tile in MGRS_TILES:
    ready_days = [day for day in TARGET_DATES if (day, tile) in plans]
    unfinished = []
    for day in ready_days:
        output_directory = OUTPUT_ROOT / day / tile
        if (output_directory / "presence.tif").exists():
            pd.testing.assert_frame_equal(pd.read_parquet(output_directory / "selection.parquet"), plans[day, tile])
        else:
            unfinished.append(day)
    if not unfinished:
        continue
    with tempfile.TemporaryDirectory(prefix=f"{tile}-", dir=STAGE_ROOT) as temporary:
        local_directory = Path(temporary)
        database = PIXEL_CACHE / tile / f"{tile}.sqlite"
        local_database = local_directory / database.name
        stage_started = time.perf_counter()
        shutil.copyfile(database, local_database)
        stage_seconds = time.perf_counter() - stage_started
        with closing(sqlite3.connect(local_database.as_uri() + "?mode=ro", uri=True)) as connection:
            for day in unfinished:
                plan = plans[day, tile]
                available = set(connection.execute("SELECT window_id, product_id FROM observations"))
                selected = plan.loc[plan.selected_count.eq(4)]
                missing = sum(key not in available for rank in range(4)
                              for key in zip(selected.window_id, selected[f"product_{rank}"]))
                if missing:
                    print(f"Skipping {tile} {day}: staged snapshot lacks {missing} selected observations")
                    continue
                output_directory = OUTPUT_ROOT / day / tile
                output_directory.mkdir(parents=True, exist_ok=True)
                left, bottom = int(plan.minx.min()), int(plan.miny.min())
                right, top = int(plan.minx.max()) + 1000, int(plan.miny.max()) + 1000
                epsg = 32600 + int(tile[:2])
                local_tile = local_directory / "tile.tif"
                complete = plan.loc[plan.selected_count.eq(4)].sort_values(
                    ["miny", "minx"], ascending=[False, True])
                rows = list(complete.itertuples(index=False))
                batches = [rows[offset:offset+BATCH_SIZE] for offset in range(0, len(rows), BATCH_SIZE)]
                read_seconds = wait_seconds = prediction_seconds = write_seconds = 0.0
                inference_started = time.perf_counter()
                with ThreadPoolExecutor(max_workers=1) as reader, rasterio.Env(GDAL_CACHEMAX=256 * 1024**2):
                    pending = reader.submit(read_batch, local_database, batches[0]) if batches else None
                    with rasterio.open(local_tile, "w", **raster_profile((left, bottom, right, top), epsg)) as destination:
                        for index, batch_rows in enumerate(tqdm(batches, desc=f"{tile} {day} batches", mininterval=1)):
                            started = time.perf_counter()
                            native, duration = pending.result()
                            wait_seconds += time.perf_counter() - started
                            read_seconds += duration
                            if index + 1 < len(batches):
                                pending = reader.submit(read_batch, local_database, batches[index + 1])
                            started = time.perf_counter()
                            probabilities = predict_batch(model, native)
                            pixels = torch.round(probabilities * 100).to(torch.uint8).cpu().numpy()
                            prediction_seconds += time.perf_counter() - started
                            started = time.perf_counter()
                            for row, values in zip(batch_rows, pixels):
                                destination.write(values, 1, window=RasterWindow(
                                    int(row.minx) - left, top - int(row.miny) - 1000, 1000, 1000))
                            write_seconds += time.perf_counter() - started
                inference_seconds = time.perf_counter() - inference_started

                # A final COG marks completion; partial tiles have no reusable state.
                selection_path = output_directory / "selection.parquet"
                temporary_selection = selection_path.with_suffix(".parquet.part")
                plan.to_parquet(temporary_selection, index=False)
                temporary_selection.replace(selection_path)
                cog_started = time.perf_counter()
                finish_cog(local_tile, output_directory / "presence.tif", dict(
                    target_date=day, mgrs_tile=tile, checkpoint_sha256=checkpoint_sha256,
                    model_run_id=model_information["run_id"], model_step=model_information["step"],
                    model_repository=MODEL_REPOSITORY, model_revision=model_revision,
                    probability_encoding="integer percent 0..100; 255 nodata",
                    output_core_metres=1000, prediction_window_metres=1408,
                    halo_north_west_metres=160, halo_south_east_metres=248,
                    halo_padding="nearest_valid", batch_size=BATCH_SIZE,
                    inference_dtype=run_settings["inference_dtype"], cudnn_deterministic=True))
                cog_seconds = time.perf_counter() - cog_started
                local_tile.unlink()
                print(f"{tile} {day}: staging {stage_seconds:.1f}s; inference {inference_seconds:.1f}s; "
                      f"decoder worker {read_seconds:.1f}s (overlaps GPU); waiting {wait_seconds:.1f}s; "
                      f"prediction {prediction_seconds:.1f}s; writes {write_seconds:.1f}s; "
                      f"COG + publish {cog_seconds:.1f}s")
                print("Completed:", output_directory / "presence.tif")

# %% [markdown]
# ## Build the static STAC Collection
#
# One Item per tile/date, with the target date as the nominal UTC datetime.
# `ssd_rs:input_start_datetime` / `input_end_datetime` describe the actual
# contributing imagery; they are not the date the model predicts. The Parquet
# retains products and sensing dates per 1 km cell. Collection membership is
# discovered from completed COGs, so rebuilding after adding dates retains
# older Items. Relative links keep the directory portable for later hosting.
# Full MGRS squares and overlapping UTM zones are retained; consumers must
# choose ownership before national sums. This product is probability, not a
# calibrated building-count estimate.

# %%
def prediction_item(cog_path, selection_path, identifier, information):
    plan = pd.read_parquet(selection_path)
    complete = plan.selected_count.eq(4)
    sensing = pd.to_datetime(pd.concat([plan.loc[complete, f"sensing_{rank}"] for rank in range(4)]), utc=True)
    with rasterio.open(cog_path) as source:
        footprint = mapping(box(*source.bounds).segmentize(1000))
        geometry = transform_geom(source.crs, "EPSG:4326", footprint)
        coordinates = np.asarray(geometry["coordinates"][0])
        bbox = [*coordinates.min(axis=0), *coordinates.max(axis=0)]
        tags = source.tags()
        item = pystac.Item(identifier, geometry, bbox,
                           datetime.fromisoformat(tags["target_date"]).replace(tzinfo=timezone.utc),
                           properties={"mgrs:tile": tags["mgrs_tile"], "ssd_rs:model": information,
                                       "ssd_rs:ready_cells": int(complete.sum()),
                                       "ssd_rs:short_cells": int((~complete).sum())})
        if len(sensing):
            item.properties.update({"ssd_rs:input_start_datetime": sensing.min().isoformat(),
                                    "ssd_rs:input_end_datetime": sensing.max().isoformat()})
        ProjectionExtension.ext(item, add_if_missing=True).apply(
            code=source.crs.to_string(), shape=[source.height, source.width],
            transform=list(source.transform)[:6])
    asset = pystac.Asset("presence.tif", media_type=pystac.MediaType.COG, roles=["data"],
                         title="Building presence probability, integer percent")
    item.add_asset("presence", asset)
    RasterExtension.ext(asset, add_if_missing=True).bands = [RasterBand.create(
        nodata=255, data_type="uint8", spatial_resolution=1, scale=0.01, offset=0,
        unit="1")]
    item.add_asset("selection", pystac.Asset("selection.parquet", media_type="application/vnd.apache.parquet",
                                             roles=["metadata"], title="Exact per-cell capture selections"))
    return item


collection = pystac.Collection(
    id=f"sentinel2-student-presence-{model_revision}-whole1km-read1408-nearest-valid-fp16", description=(
        f"HRNet building presence from {MODEL_REPOSITORY} at revision {model_revision}; four newest acceptable L2A captures "
        "per 1 km cell; one 1408 m prediction window per cell. 1 m grid, integer percent 0–100, nodata 255; ZSTD COGs. "
        "Target dates are nominal; per-cell source dates and products are selection assets."),
    extent=pystac.Extent(pystac.SpatialExtent([[-180, -90, 180, 90]]),
                         pystac.TemporalExtent([[None, None]])), license="proprietary")
collection.set_self_href(str(OUTPUT_ROOT / "collection.json"))
collection.add_asset("inference", pystac.Asset("inference.json", media_type="application/json", roles=["metadata"]))
for cog_path in sorted(OUTPUT_ROOT.glob("*/*/presence.tif")):
    day, tile = cog_path.parent.parent.name, cog_path.parent.name
    item = prediction_item(cog_path, cog_path.with_name("selection.parquet"), f"{tile}_{day}", model_information)
    item.set_self_href(str(cog_path.with_name("item.json")))
    # Preserve the explicit date/tile layout instead of assigning a new href.
    collection.add_item(item, set_parent=False)
    item.set_parent(collection)
if not list(collection.get_items()):
    raise RuntimeError("No completed prediction COGs to catalogue")
collection.update_extent_from_items()
collection.save(catalog_type=pystac.CatalogType.SELF_CONTAINED)
print("STAC Collection:", OUTPUT_ROOT / "collection.json")
print("Items:", len(list(collection.get_items())))

# %% [markdown]
# ## Verify one saved product
#
# Read a small window covering the pilot and compare its stored integer percent
# to the in-memory prediction. Check the COG layout, encoding and relative STAC
# links. Overviews are for display; quantitative analysis uses base pixels.
# `collection.validate_all()` additionally checks JSON schemas if network access
# is available; it may retrieve STAC and extension schemas.

# %%
pilot_cog = OUTPUT_ROOT / pilot_day / pilot_tile / "presence.tif"
with rasterio.open(pilot_cog) as source:
    assert source.dtypes == ("uint8",) and source.nodata == 255
    assert source.compression.name.lower() == "zstd" and source.scales == (0.01,)
    assert source.res == (1, 1)
    window = RasterWindow(int(pilot_row.minx - source.bounds.left),
                          int(source.bounds.top - pilot_row.miny - 1000), 1000, 1000)
    stored = source.read(1, window=window)
    verification_batch_size = int(source.tags()["batch_size"])
    verification_rows = list(pilot_plan.loc[pilot_plan.selected_count.eq(4)].sort_values(
        ["miny", "minx"], ascending=[False, True]).itertuples(index=False))
    pilot_index = next(index for index, row in enumerate(verification_rows) if row.window_id == pilot_row.window_id)
    first = pilot_index // verification_batch_size * verification_batch_size
    verification_native, _ = read_batch(pilot_database, verification_rows[first:first+verification_batch_size])
    expected = torch.round(predict_batch(model, verification_native)[pilot_index-first] * 100).to(torch.uint8).cpu().numpy()
    np.testing.assert_array_equal(stored, expected)
assert cog_validate(str(pilot_cog), quiet=True)[0]
saved_collection = pystac.Collection.from_file(str(OUTPUT_ROOT / "collection.json"))
for item in saved_collection.get_items():
    for asset in item.assets.values():
        assert Path(asset.get_absolute_href()).is_file()
print("Verified COG encoding, pilot pixels, and STAC asset links")
