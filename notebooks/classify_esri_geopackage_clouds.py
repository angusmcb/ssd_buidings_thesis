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
# # Classify cloudy Esri GeoPackage tiles
#
# Read every GeoPackage below a Hugging Face bucket prefix, identify the raster
# GeoPackages containing native Esri tiles, and run the trained cloud classifier
# over every tile at `SOURCE_ZOOM`. Each input imagery GeoPackage produces a
# vector GeoPackage with the same relative path and filename below
# `HF_OUTPUT_PREFIX`. Its `cloud_tiles` layer contains one EPSG:3857 polygon per
# tile classified as cloud, together with the tile address and cloud probability.
# An empty layer is still written when a source contains no cloudy tiles.
#
# Source imagery remains unchanged. The separate polygon files are small,
# inspectable in QGIS, and can be consumed before expensive student dataset
# materialization.

# %%
from __future__ import annotations

import io
import json
import os
import shutil
import sqlite3
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import geopandas as gpd
import huggingface_hub
import numpy as np
import pandas as pd
import torch
from PIL import Image
from shapely.geometry import box
from torchvision import transforms
from torchvision.models import resnet18

# %% [markdown]
# ## Configuration
#
# `HF_PREFIX` may be any bucket directory. All `*.gpkg` files are synchronized;
# vector-only GeoPackages and raster GeoPackages without `SOURCE_TABLE` are
# reported and skipped. Output paths preserve the source directory structure,
# so identical filenames in nested folders do not collide.
#
# On Slurm, large imagery downloads use the persistent BeeGFS cache; model files
# and outputs use per-job node-local storage. Each imagery GeoPackage is copied
# to node-local storage for inference and removed afterwards. Allow space for the
# largest input plus outputs. With `UPLOAD_TO_HF=True`, each completed polygon
# GeoPackage is uploaded immediately, before starting the next input. `SSD_RS_CACHE_DIR`, `SSD_RS_NODE_LOCAL_DIR`, and
# `SSD_RS_OUTPUT_DIR` can override the defaults. Pin `MODEL_REVISION` before a
# production run.

# %%
HF_BUCKET = "angusmcb/ssd_rs"
HF_PREFIX = "z17-imagery/z17"
HF_OUTPUT_PREFIX = "z17-cloud-classification"
UPLOAD_TO_HF = True

SOURCE_TABLE = "esri_wayback"
SOURCE_ZOOM = 17
BATCH_SIZE = 128
PREPARATION_WORKERS = 4
PROGRESS_EVERY_TILES = 10_000
CLOUD_PROBABILITY_THRESHOLD = 0.5
MAX_TILES = None  # Set to 1 or 2 for a smoke test.

# The preparation workers already run concurrently; avoid nested CPU thread pools.
torch.set_num_threads(1)

MODEL_REPOSITORY = "angusmcb/z17-resnet-cloud-classifier"
MODEL_REVISION = None
MODEL_FILENAME = "cloud_classifier.pt"

PROJECT_ROOT = next(
    (path for path in (Path.cwd(), *Path.cwd().parents) if (path / "pyproject.toml").is_file()),
    Path.cwd(),
)
IS_SLURM = bool(os.environ.get("SLURM_JOB_ID"))
if IS_SLURM:
    default_cache_root = Path.home() / "scratch/ssd_rs/cache"
    node_local_base = Path(
        os.environ.get("SLURM_TMPDIR", os.environ.get("TMPDIR", "/scratch"))
    )
    if node_local_base == Path("/scratch"):
        node_local_base /= os.environ.get("USER", "ssd-rs")
    default_work_root = node_local_base / f"ssd-rs-esri-clouds-{os.environ['SLURM_JOB_ID']}"
else:
    default_cache_root = PROJECT_ROOT / "cache"
    default_work_root = PROJECT_ROOT / "work/esri-cloud-classification"
CACHE_ROOT = Path(os.environ.get("SSD_RS_CACHE_DIR", default_cache_root)).expanduser().resolve()
WORK_ROOT = Path(
    os.environ.get("SSD_RS_NODE_LOCAL_DIR", default_work_root)
).expanduser().resolve()
DOWNLOAD_ROOT = CACHE_ROOT / "esri-cloud-classification" / "inputs"
OUTPUT_ROOT = Path(
    os.environ.get("SSD_RS_OUTPUT_DIR", WORK_ROOT / "outputs")
).expanduser().resolve()

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
)
DEVICE

# %% [markdown]
# ## Synchronize source GeoPackages

# %%
DOWNLOAD_ROOT.mkdir(parents=True, exist_ok=True)
huggingface_hub.sync_bucket(
    source=f"hf://buckets/{HF_BUCKET}/{HF_PREFIX}",
    dest=str(DOWNLOAD_ROOT),
    delete=True,
    include=["*.gpkg", "**/*.gpkg"],
    verbose=True,
)


def contains_source_tiles(path: Path) -> bool:
    with closing(sqlite3.connect(path)) as database:
        table_exists = database.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (SOURCE_TABLE,),
        ).fetchone()
    return table_exists is not None


all_geopackages = sorted(DOWNLOAD_ROOT.rglob("*.gpkg"))
SOURCE_GPKGS = [path for path in all_geopackages if contains_source_tiles(path)]
SKIPPED_GPKGS = [path for path in all_geopackages if path not in SOURCE_GPKGS]
if not SOURCE_GPKGS:
    raise FileNotFoundError(
        f"no GeoPackages containing {SOURCE_TABLE!r} found below {HF_BUCKET}/{HF_PREFIX}"
    )

OUTPUT_GPKGS = [OUTPUT_ROOT / path.relative_to(DOWNLOAD_ROOT) for path in SOURCE_GPKGS]
print(
    json.dumps(
        {
            "bucket": HF_BUCKET,
            "prefix": HF_PREFIX,
            "imagery_geopackages": len(SOURCE_GPKGS),
            "skipped_geopackages": [str(path.relative_to(DOWNLOAD_ROOT)) for path in SKIPPED_GPKGS],
        },
        indent=2,
    )
)

# %% [markdown]
# ## Load the classifier

# %%

checkpoint_path = Path(
    huggingface_hub.hf_hub_download(
        MODEL_REPOSITORY,
        MODEL_FILENAME,
        revision=MODEL_REVISION,
        cache_dir=WORK_ROOT / "huggingface",
    )
)

checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
classes = list(checkpoint["classes"])
if checkpoint["model"] != "resnet18" or checkpoint["num_classes"] != len(classes):
    raise ValueError(
        "checkpoint must contain a full ResNet-18 classifier, got "
        f"{checkpoint['model']!r} with {checkpoint['num_classes']} classes"
    )
if "cloud" not in classes:
    raise ValueError(f"checkpoint classes do not contain 'cloud': {classes}")

decode_transform = transforms.PILToTensor()
norm_transform = transforms.Compose(
    [
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.Resize(224),
    ]
)
classifier = resnet18(weights=None)
classifier.fc = torch.nn.Linear(classifier.fc.in_features, len(classes))
classifier.load_state_dict(checkpoint["model_state_dict"])
classifier.eval().to(DEVICE)
cloud_class_index = classes.index("cloud")

print(f"loaded {checkpoint_path} with classes {classes} on {DEVICE}")

# %% [markdown]
# ## Tile inference and polygon writing
#
# The GeoPackage tile matrix metadata defines each polygon exactly; no imagery
# pixels are resampled or rewritten. Only native `SOURCE_ZOOM` rows are read, so
# display overviews cannot create duplicate cloud features. Preparation workers
# decode RGB images into byte tensors, with one PyTorch CPU thread per worker.
# The current batch is transferred as bytes; conversion to float, scaling,
# normalization and resizing run together on `DEVICE` before inference. The
# original transform order and interpolation settings are retained. CUDA
# preprocessing can introduce small floating-point differences from CPU results.
# At most `PREPARATION_WORKERS` batches are queued; batch size, tile order and
# cloud threshold remain unchanged. Progress is reported about every
# `PROGRESS_EVERY_TILES` tiles, plus a completion message per GeoPackage.

# %%
def read_rgb(payload: bytes) -> Image.Image:
    with Image.open(io.BytesIO(payload)) as image:
        return image.convert("RGB")


def prepare_batch(rows: list) -> tuple[list, torch.Tensor]:
    addresses = [(column, row) for column, row, _ in rows]
    values = torch.stack(
        [decode_transform(read_rgb(payload)) for _, _, payload in rows]
    )
    return addresses, values


def prepared_batches(path: Path):
    # SQLite reads stay on the calling thread; workers decode and stack byte tensors.
    with closing(sqlite3.connect(path)) as database, ThreadPoolExecutor(
        max_workers=PREPARATION_WORKERS
    ) as workers:
        rows = database.execute(
            f"SELECT tile_column, tile_row, tile_data FROM {SOURCE_TABLE} "
            "WHERE zoom_level=? LIMIT ?",
            (SOURCE_ZOOM, -1 if MAX_TILES is None else MAX_TILES),
        )
        pending = deque()
        for batch in iter(lambda: rows.fetchmany(BATCH_SIZE), []):
            pending.append(workers.submit(prepare_batch, batch))
            if len(pending) >= PREPARATION_WORKERS:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def classify_batch(values: torch.Tensor) -> np.ndarray:
    if DEVICE.type == "cuda":
        values = values.pin_memory()
    with torch.inference_mode():
        values = values.to(DEVICE, non_blocking=True)
        values = values.to(dtype=torch.float32).div_(255)
        values = norm_transform(values)
        probabilities = classifier(values).softmax(dim=1)[:, cloud_class_index]
    return probabilities.cpu().numpy()


def tile_matrix(path: Path) -> dict:
    with closing(sqlite3.connect(path)) as database:
        row = database.execute(
            """
            SELECT matrix_set.min_x, matrix_set.max_y,
                   matrix_set.srs_id,
                   matrix.tile_width, matrix.tile_height,
                   matrix.pixel_x_size, matrix.pixel_y_size
            FROM gpkg_tile_matrix_set AS matrix_set
            JOIN gpkg_tile_matrix AS matrix
              ON matrix.table_name = matrix_set.table_name
            WHERE matrix_set.table_name = ? AND matrix.zoom_level = ?
            """,
            (SOURCE_TABLE, SOURCE_ZOOM),
        ).fetchone()
    if row is None:
        raise ValueError(f"{path} has no {SOURCE_TABLE} tile matrix at z{SOURCE_ZOOM}")
    keys = (
        "min_x",
        "max_y",
        "srs_id",
        "tile_width",
        "tile_height",
        "pixel_x_size",
        "pixel_y_size",
    )
    return dict(zip(keys, row))


def tile_polygon(column: int, row: int, matrix: dict):
    tile_width = matrix["tile_width"] * matrix["pixel_x_size"]
    tile_height = matrix["tile_height"] * matrix["pixel_y_size"]
    min_x = matrix["min_x"] + column * tile_width
    max_y = matrix["max_y"] - row * tile_height
    return box(min_x, max_y - tile_height, min_x + tile_width, max_y)


def write_cloud_geopackage(
    source_path: Path, output_path: Path, input_path: Path | None = None
) -> dict:
    input_path = source_path if input_path is None else input_path
    matrix = tile_matrix(input_path)
    if matrix["srs_id"] != 3857:
        raise ValueError(
            f"{source_path} uses SRS {matrix['srs_id']}; "
            "the Esri cloud classifier expects EPSG:3857"
        )
    cloudy_tiles = []
    tiles_seen = 0
    next_progress = PROGRESS_EVERY_TILES

    batches = prepared_batches(input_path)
    try:
        for addresses, values in batches:
            probabilities = classify_batch(values)
            for (column, row), probability in zip(addresses, probabilities):
                if probability >= CLOUD_PROBABILITY_THRESHOLD:
                    cloudy_tiles.append(
                        {
                            "zoom": SOURCE_ZOOM,
                            "tile_column": int(column),
                            "tile_row": int(row),
                            "cloud_probability": float(probability),
                            "geometry": tile_polygon(int(column), int(row), matrix),
                        }
                    )
            tiles_seen += len(addresses)
            if tiles_seen >= next_progress:
                print(
                    f"{source_path.name}: classified {tiles_seen:,} tiles, "
                    f"found {len(cloudy_tiles):,} cloudy",
                    flush=True,
                )
                next_progress = (tiles_seen // PROGRESS_EVERY_TILES + 1) * PROGRESS_EVERY_TILES
    finally:
        batches.close()

    if tiles_seen == 0:
        raise ValueError(f"{source_path} has no tiles at z{SOURCE_ZOOM}")

    frame = pd.DataFrame(
        cloudy_tiles,
        columns=["zoom", "tile_column", "tile_row", "cloud_probability", "geometry"],
    )
    clouds = gpd.GeoDataFrame(frame, geometry="geometry", crs="EPSG:3857")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.unlink(missing_ok=True)
    clouds.to_file(output_path, layer="cloud_tiles", driver="GPKG")
    return {
        "source": str(source_path.relative_to(DOWNLOAD_ROOT)),
        "output": str(output_path.relative_to(OUTPUT_ROOT)),
        "tiles": tiles_seen,
        "cloud_tiles": len(clouds),
        "cloud_fraction": len(clouds) / tiles_seen,
    }

# %% [markdown]
# ## Classify and upload each imagery GeoPackage
#
# On Slurm, the `TemporaryDirectory` removes the copied imagery GeoPackage as
# soon as classification finishes, including when classification raises an error.
# Only one input is staged at a time; the persistent download cache is retained.
# Each completed polygon GeoPackage is uploaded before processing the next input,
# so a later failure does not lose previously uploaded results. Upload failures
# stop the loop and retain the local polygon file for retry. With
# `UPLOAD_TO_HF=False`, outputs remain below `OUTPUT_ROOT`.

# %%
results = []
for source_path, output_path in zip(SOURCE_GPKGS, OUTPUT_GPKGS):
    if IS_SLURM:
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="imagery-", dir=WORK_ROOT) as directory:
            if source_path.stat().st_size > shutil.disk_usage(directory).free:
                raise OSError(f"not enough node-local space to stage {source_path.name}")
            staged_path = Path(directory) / source_path.name
            shutil.copyfile(source_path, staged_path)
            result = write_cloud_geopackage(source_path, output_path, staged_path)
    else:
        result = write_cloud_geopackage(source_path, output_path)
    results.append(result)
    if UPLOAD_TO_HF:
        destination = f"{HF_OUTPUT_PREFIX}/{output_path.relative_to(OUTPUT_ROOT).as_posix()}"
        huggingface_hub.batch_bucket_files(HF_BUCKET, add=[(output_path, destination)])
    print(
        f"{source_path.name}: classified {result['tiles']:,} tiles, "
        f"found {result['cloud_tiles']:,} cloudy"
        + (f"; uploaded to {HF_BUCKET}/{destination}" if UPLOAD_TO_HF else ""),
        flush=True,
    )
pd.DataFrame(results)
