# %% [markdown]
# # Run the z17 ResNet-18 footprint U-Net over the student Esri GeoPackages
#
# This lists the imagery GeoPackages in the Hugging Face bucket folder
# `z17-imagery/z17`, syncs them to persistent scratch, and writes one two-band PNG
# probability GeoPackage per input. A tile is predicted only when all eight
# neighbouring source tiles exist. Their imagery supplies an 80-pixel halo;
# only the original 256×256 centre is saved. Capture-footprint GeoPackages can
# remain in the same bucket folder: `*-imagery*.gpkg` selects both ordinary
# imagery and the national `-imagery-full.gpkg` file.
# PNG values store building-presence percent as uint8 values 0..100. Base and
# complete overview tiles are single-band; boundary overviews add alpha.

# %%
import io
import json
import os
import sqlite3
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import cv2
import huggingface_hub
import numpy as np
import rasterio
import torch
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from torchvision.models import resnet18

# %% [markdown]
# ## Configuration
# The bucket may be private; authenticate with `HF_TOKEN` or a token saved by
# `huggingface_hub.login()` before running the download cell.

# %%
HF_BUCKET = "angusmcb/ssd_rs"
HF_PREFIX = "z17-imagery/z17"
HF_OUTPUT_PREFIX = "z17-inference"
PROJECT_ROOT = next(
    (path for path in (Path.cwd(), *Path.cwd().parents)
     if (path / "pyproject.toml").is_file()),
    Path.cwd(),
)
NODE_LOCAL_ROOT = Path("/scratch" if os.environ.get("SLURM_JOB_ID") else tempfile.gettempdir())
PERSISTENT_ROOT = (
    Path.home() / "scratch/ssd_rs" if os.environ.get("SLURM_JOB_ID")
    else PROJECT_ROOT
)
DOWNLOAD_ROOT = Path(os.environ.get(
    "SSD_RS_IMAGERY_DIR", PERSISTENT_ROOT / "data/sources/z17-imagery/z17",
)).expanduser()
MODEL_CACHE = PERSISTENT_ROOT / "cache/huggingface"
OUTPUT_ROOT = Path(
    os.environ.get(
        "SSD_RS_OUTPUT_DIR",
        PROJECT_ROOT / "runs/z17-inference",
    )
).expanduser()
SOURCE_TABLE = "esri_wayback"
OUTPUT_TABLE = "building_presence"
SOURCE_ZOOM = 17
TILE_PIXELS = 256
HALO_PIXELS = 80  # Beyond the model's 74-pixel reach; aligned to its stride of 8.
MAX_TILES = None  # Set to a small number for a smoke test.
PROBABILITY_MAX = 100

MODEL_REPOSITORY = "angusmcb/hot-z17-resnet18-footprints"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
BATCH_SIZE = 24 if DEVICE.type == "cuda" else 12
COMMIT_EVERY_TILES = 2048
PNG_WORKERS = min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
torch.backends.cudnn.benchmark = True
cv2.setNumThreads(1)  # Keep decoding inside the loader thread without extra CPU workers.

if DEVICE.type == 'cpu':
    raise RuntimeError('This needs a gpu')
DEVICE

# %% [markdown]
# ## Sync imagery GeoPackages to persistent scratch
# On Slurm, inputs stay under `$HOME/scratch/ssd_rs/data/sources/z17-imagery/z17`.
# Rerunning the sync reuses unchanged files. Footprint GeoPackages are excluded.
# Bind the resolved `$HOME/scratch` path as well as `/scratch` in Apptainer.
# At inference time only one input is copied to node-local scratch, then removed.
# Completed outputs go to `runs/z17-inference` (or `SSD_RS_OUTPUT_DIR`), outside
# the disposable scratch cache. Each completed file uploads to `z17-inference`
# immediately, without waiting for the other inputs.

# %%
run_storage = tempfile.TemporaryDirectory(prefix="ssd-rs-student-esri-z17-", dir=NODE_LOCAL_ROOT)
LOCAL_ROOT = Path(run_storage.name)
DOWNLOAD_ROOT.mkdir(parents=True, exist_ok=True)
download_started = time.perf_counter()
huggingface_hub.sync_bucket(
    source=f"hf://buckets/{HF_BUCKET}/{HF_PREFIX}",
    dest=str(DOWNLOAD_ROOT),
    include=["*-imagery*.gpkg"],
    verbose=True,
)
print(f"persistent imagery sync: {time.perf_counter() - download_started:.1f} s")

SOURCE_GPKGS = sorted(DOWNLOAD_ROOT.rglob("*-imagery*.gpkg"))
if not SOURCE_GPKGS:
    raise FileNotFoundError(
        f"no *-imagery*.gpkg files found below {HF_BUCKET}/{HF_PREFIX}"
    )

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT_GPKGS = [
    OUTPUT_ROOT / source_gpkg.relative_to(DOWNLOAD_ROOT).parent
    / f"{source_gpkg.stem}-building-presence.gpkg"
    for source_gpkg in SOURCE_GPKGS
]

print(json.dumps({
    "bucket": HF_BUCKET,
    "prefix": HF_PREFIX,
    "imagery_files": [str(path) for path in SOURCE_GPKGS],
    "device": str(DEVICE),
}, indent=2))

# %% [markdown]
# ## Load the Hugging Face model
# The architecture and RGB normalization match `train_highres_model`. The
# model predicts every pixel of the supplied image. The 416×416 inference input
# contains real neighbouring imagery; only the centre 256×256 pixels are saved.
# The latest model is resolved once when this cell runs, and its commit is
# recorded in each completed GeoPackage.

# %%
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class ResNet18UNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        backbone = resnet18(weights=None)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.full_resolution = DoubleConv(3, base)
        self.up3 = nn.ConvTranspose2d(256, base * 4, 2, 2)
        self.dec3 = DoubleConv(base * 4 + 128, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.dec2 = DoubleConv(base * 2 + 64, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.dec1 = DoubleConv(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x):
        detail = self.full_resolution(x)
        normalized = (x - self.rgb_mean) / self.rgb_std
        half = self.layer1(self.relu(self.bn1(self.conv1(normalized))))
        quarter = self.layer2(half)
        eighth = self.layer3(quarter)
        d3 = self.dec3(torch.cat([self.up3(eighth), quarter], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), half], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), detail], 1))
        return self.head(d1)


model_directory = Path(
    huggingface_hub.snapshot_download(
        MODEL_REPOSITORY,
        allow_patterns=["config.json", "model.safetensors"],
        cache_dir=MODEL_CACHE,
    )
)
model_commit = model_directory.name
model_config = json.loads((model_directory / "config.json").read_text())
if model_config["architecture"] != "ssd-rs-resnet18-footprint-unet":
    raise ValueError(f"unexpected model architecture: {model_config['architecture']}")
if model_config["architecture_version"] != 1:
    raise ValueError("This notebook requires the training notebook's baseline architecture version 1")
if model_config["dataset_variant"] != f"z{SOURCE_ZOOM}":
    raise ValueError(f"model variant does not match z{SOURCE_ZOOM} imagery")
model = ResNet18UNet(base=model_config["base"])
model.load_state_dict(load_file(str(model_directory / "model.safetensors")), strict=True)
model = model.to(DEVICE).eval()
if DEVICE.type == "cuda":
    model = model.to(memory_format=torch.channels_last)
print(f"loaded {MODEL_REPOSITORY}@{model_commit} on {DEVICE}")

# %% [markdown]
# ## Define per-file inference helpers
# Cache decoded neighboring tiles and prefetch one batch while the GPU runs.
# The previous prediction batch is encoded and written on a separate thread,
# so PNG encoding and SQLite writes no longer delay the next GPU batch. The
# queues stay bounded.

# %%
def read_rgb(payload: bytes) -> np.ndarray:
    # GeoPackage tile coordinates define orientation; ignore any JPEG EXIF tag.
    image = cv2.imdecode(
        np.frombuffer(payload, dtype=np.uint8),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def halo_image(read_tile, column, row):
    canvas = np.empty((TILE_PIXELS + 2 * HALO_PIXELS,) * 2 + (3,), dtype=np.uint8)
    source_slices = {
        -1: slice(-HALO_PIXELS, None),
        0: slice(None),
        1: slice(0, HALO_PIXELS),
    }
    target_slices = {
        -1: slice(0, HALO_PIXELS),
        0: slice(HALO_PIXELS, HALO_PIXELS + TILE_PIXELS),
        1: slice(-HALO_PIXELS, None),
    }
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            canvas[target_slices[dy], target_slices[dx]] = (
                read_tile(column + dx, row + dy)[source_slices[dy], source_slices[dx]]
            )
    return canvas


def probability_png(probability: np.ndarray) -> bytes:
    probability = np.asarray(probability, dtype=np.float32)
    valid = np.isfinite(probability)
    encoded = np.zeros(probability.shape, dtype=np.uint8)
    encoded[valid] = np.rint(
        np.clip(probability[valid], 0, 1) * PROBABILITY_MAX
    ).astype(np.uint8)
    payload = io.BytesIO()
    if valid.all():
        Image.fromarray(encoded, mode="L").save(payload, format="PNG", compress_level=1)
    else:
        alpha = np.where(valid, 255, 0).astype(np.uint8)
        Image.fromarray(np.dstack((encoded, alpha)), mode="LA").save(
            payload, format="PNG", compress_level=1
        )
    return payload.getvalue()


def create_output_geopackage(source_gpkg: Path, output_gpkg: Path):
    with rasterio.open(source_gpkg) as source:
        output_shape = (source.width, source.height)
        output_transform = source.transform
        output_crs = source.crs

    output_gpkg.unlink(missing_ok=True)
    with rasterio.open(
        output_gpkg,
        "w",
        driver="GPKG",
        RASTER_TABLE=OUTPUT_TABLE,
        TILING_SCHEME="GoogleMapsCompatible",
        TILE_FORMAT="PNG",
        METADATA_TABLES="YES",
        width=output_shape[0],
        height=output_shape[1],
        count=2,
        dtype="uint8",
        crs=output_crs,
        transform=output_transform,
        FIELD_NAME="building_presence",
        QUANTITY_DEFINITION="Building presence probability",
        UOM="probability",
    ):
        pass

    # GDAL only writes its band-count hint automatically for custom tile matrix
    # sets. Add it explicitly so this mixture of grayscale and grayscale + alpha
    # PNGs opens as two bands rather than GDAL's conservative RGBA fallback.
    image_structure = (
        '<GDALMultiDomainMetadata><Metadata domain="IMAGE_STRUCTURE">'
        '<MDI key="BAND_COUNT">2</MDI><MDI key="TILE_FORMAT">PNG</MDI>'
        '</Metadata></GDALMultiDomainMetadata>'
    )
    with closing(sqlite3.connect(output_gpkg)) as output, output:
        metadata_id = output.execute(
            "INSERT INTO gpkg_metadata "
            "(md_scope, md_standard_uri, mime_type, metadata) "
            "VALUES ('dataset', 'http://gdal.org', 'text/xml', ?)",
            (image_structure,),
        ).lastrowid
        output.execute(
            "INSERT INTO gpkg_metadata_reference "
            "(reference_scope, table_name, column_name, row_id_value, "
            "timestamp, md_file_id, md_parent_id) "
            "VALUES ('table', ?, NULL, NULL, "
            "strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), ?, NULL)",
            (OUTPUT_TABLE, metadata_id),
        )
    return output_shape


def predict_batch(records):
    coordinates, images = zip(*records)
    values = torch.from_numpy(np.stack(images).transpose(0, 3, 1, 2))
    with torch.inference_mode():
        # Transfer uint8 rather than float32, then normalize on the GPU.
        if DEVICE.type == "cuda":
            values = values.contiguous(memory_format=torch.channels_last).pin_memory()
        values = values.to(DEVICE, non_blocking=DEVICE.type == "cuda")
        values = values.to(dtype=torch.float32).div_(255.0)
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            raw = model(values)
        presence = raw.sigmoid()[
            :, 0, HALO_PIXELS:-HALO_PIXELS, HALO_PIXELS:-HALO_PIXELS
        ].float().cpu().numpy()
    return coordinates, presence


def write_batch(output, coordinates, presence, statistics, png_executor):
    previous_tiles = statistics["count"] // (TILE_PIXELS * TILE_PIXELS)
    probabilities = presence.astype(np.float64)
    statistics["sum"] += probabilities.sum()
    statistics["squared_sum"] += np.square(probabilities).sum()
    statistics["count"] += probabilities.size
    output.executemany(
        f"INSERT INTO {OUTPUT_TABLE} "
        "(zoom_level, tile_column, tile_row, tile_data) VALUES (?, ?, ?, ?)",
        [
            (SOURCE_ZOOM, column, row, payload)
            for (column, row), payload in zip(
                coordinates, png_executor.map(probability_png, presence),
            )
        ],
    )
    tiles_seen = statistics["count"] // (TILE_PIXELS * TILE_PIXELS)
    if tiles_seen // COMMIT_EVERY_TILES > previous_tiles // COMMIT_EVERY_TILES:
        output.commit()
        print(f"inferred {tiles_seen:,} tiles", flush=True)


def source_batches(source_gpkg):
    """Decode the next batch on a CPU thread with its own SQLite connection."""
    with closing(sqlite3.connect(f"{source_gpkg.as_uri()}?mode=ro", uri=True)) as source:
        source_tiles = {
            (int(column), int(row))
            for column, row in source.execute(
                f"SELECT tile_column, tile_row FROM {SOURCE_TABLE} WHERE zoom_level=?",
                (SOURCE_ZOOM,),
            )
        }
        eligible_tiles = [
            (column, row)
            for column, row in sorted(source_tiles, key=lambda tile: (tile[1], tile[0]))
            if all(
                (column + dx, row + dy) in source_tiles
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
            )
        ]
        print(
            f"{source_gpkg.name}: {len(eligible_tiles):,} of {len(source_tiles):,} "
            "source tiles have a complete halo", flush=True,
        )
        if not eligible_tiles:
            raise ValueError(f"source has no tiles with a complete halo: {source_gpkg}")
        if MAX_TILES is not None:
            eligible_tiles = eligible_tiles[:MAX_TILES]

        # Adjacent windows reuse decoded imagery; cap it at about 192 MiB.
        row_width = max(column for column, _ in source_tiles) - min(
            column for column, _ in source_tiles
        ) + 1
        @lru_cache(maxsize=min(1024, max(384, 3 * row_width)))
        def read_tile(column, row):
            payload = source.execute(
                f"SELECT tile_data FROM {SOURCE_TABLE} "
                "WHERE zoom_level=? AND tile_column=? AND tile_row=?",
                (SOURCE_ZOOM, column, row),
            ).fetchone()[0]
            return read_rgb(payload)

        batch = []
        for column, row in eligible_tiles:
            batch.append(((column, row), halo_image(read_tile, column, row)))
            if len(batch) == BATCH_SIZE:
                yield batch
                batch = []
        if batch:
            yield batch


def run_inference(source_gpkg: Path, output_gpkg: Path):
    statistics = {"sum": 0.0, "squared_sum": 0.0, "count": 0}
    output_shape = create_output_geopackage(source_gpkg, output_gpkg)
    batches = source_batches(source_gpkg)
    with ThreadPoolExecutor(max_workers=1) as loader, ThreadPoolExecutor(
        max_workers=1,
    ) as writer, ThreadPoolExecutor(max_workers=PNG_WORKERS) as png_executor:
        # Only the writer thread owns this connection. CPU encoding/statistics
        # and SQLite writes can now overlap the next model forward pass.
        output = writer.submit(sqlite3.connect, output_gpkg).result()
        pending_write = None
        try:
            writer.submit(
                output.executescript,
                "PRAGMA journal_mode=TRUNCATE; PRAGMA synchronous=NORMAL;",
            ).result()
            pending = loader.submit(next, batches, None)
            while (batch := pending.result()) is not None:
                pending = loader.submit(next, batches, None)
                coordinates, presence = predict_batch(batch)
                # At most one write and one decoded batch are prefetched.
                if pending_write is not None:
                    pending_write.result()
                pending_write = writer.submit(
                    write_batch, output, coordinates, presence, statistics, png_executor,
                )
            if pending_write is not None:
                pending_write.result()
            writer.submit(output.commit).result()
        finally:
            loader.submit(batches.close).result()
            writer.submit(output.close).result()
    tiles_seen = statistics["count"] // (TILE_PIXELS * TILE_PIXELS)
    print(f"{source_gpkg.name}: inferred {tiles_seen:,} tiles", flush=True)
    return statistics, output_shape

# %% [markdown]
# ## Define output finalization helpers

# %%
def read_probability(payload: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        encoded = np.asarray(image, dtype=np.uint8)
        if image.mode == "L":
            return encoded.astype(np.float32) / PROBABILITY_MAX
        encoded = np.asarray(image.convert("LA"), dtype=np.uint8)
    probability = encoded[..., 0].astype(np.float32) / PROBABILITY_MAX
    probability[encoded[..., 1] == 0] = np.nan
    return probability


def average_probability_tile(tile: np.ndarray) -> np.ndarray:
    blocks = tile.reshape(128, 2, 128, 2).transpose(0, 2, 1, 3)
    valid = np.isfinite(blocks)
    counts = valid.sum(axis=(2, 3))
    sums = np.where(valid, blocks, 0).sum(axis=(2, 3), dtype=np.float64)
    result = np.full((128, 128), np.nan, dtype=np.float32)
    np.divide(sums, counts, out=result, where=counts > 0)
    return result


def build_sparse_overviews(output_gpkg: Path):
    """Stream at most four child PNGs per parent instead of retaining a whole zoom."""
    with closing(sqlite3.connect(output_gpkg)) as output, output:
        for zoom in range(SOURCE_ZOOM - 1, -1, -1):
            children = output.execute(
                f"SELECT tile_column, tile_row, tile_data FROM {OUTPUT_TABLE} "
                "WHERE zoom_level=? ORDER BY tile_row / 2, tile_column / 2",
                (zoom + 1,),
            )
            records = []
            parent_count = 0
            for (parent_row, parent_column), group in groupby(
                children, key=lambda child: (child[1] // 2, child[0] // 2),
            ):
                parent = np.full((256, 256), np.nan, dtype=np.float32)
                for column, row, payload in group:
                    reduced = average_probability_tile(read_probability(payload))
                    left = (column & 1) * 128
                    top = (row & 1) * 128
                    parent[top:top + 128, left:left + 128] = reduced
                records.append((zoom, parent_column, parent_row, probability_png(parent)))
                parent_count += 1
                if len(records) == 256:
                    output.executemany(
                        f"INSERT INTO {OUTPUT_TABLE} "
                        "(zoom_level, tile_column, tile_row, tile_data) VALUES (?, ?, ?, ?)",
                        records,
                    )
                    records = []
            output.executemany(
                f"INSERT INTO {OUTPUT_TABLE} "
                "(zoom_level, tile_column, tile_row, tile_data) VALUES (?, ?, ?, ?)",
                records,
            )
            output.commit()
            print(
                f"{output_gpkg.name}: built z{zoom} overview: {parent_count:,} tiles",
                flush=True,
            )


def finalize_output(
    source_gpkg: Path,
    output_gpkg: Path,
    statistics: dict,
    output_shape: tuple[int, int],
):
    mean = statistics["sum"] / statistics["count"]
    variance = max(
        0.0,
        statistics["squared_sum"] / statistics["count"] - mean * mean,
    )
    with rasterio.open(output_gpkg, "r+") as output:
        output.update_tags(
            MODEL_REPOSITORY=MODEL_REPOSITORY,
            MODEL_COMMIT=model_commit,
            HALO_PIXELS=str(HALO_PIXELS),
        )
        output.update_tags(
            1,
            STATISTICS_MINIMUM="0",
            STATISTICS_MAXIMUM=str(PROBABILITY_MAX),
            STATISTICS_MEAN=str(mean * PROBABILITY_MAX),
            STATISTICS_STDDEV=str(np.sqrt(variance) * PROBABILITY_MAX),
            STATISTICS_VALID_PERCENT=str(
                100 * statistics["count"] / (output.width * output.height)
            ),
        )

    return {
        "source": str(source_gpkg),
        "output": str(output_gpkg),
        "source_zoom": SOURCE_ZOOM,
        "output_shape": list(output_shape),
        "tiles": statistics["count"] // (TILE_PIXELS * TILE_PIXELS),
        "mean_probability": mean,
        "model_commit": model_commit,
    }


def upload_output(output_gpkg):
    """Upload one finalized file; keep its durable local copy if uploading fails."""
    bucket_path = f"{HF_OUTPUT_PREFIX}/{output_gpkg.relative_to(OUTPUT_ROOT).as_posix()}"
    print(f"uploading {output_gpkg.name} to {HF_BUCKET}/{bucket_path}", flush=True)
    huggingface_hub.batch_bucket_files(HF_BUCKET, add=[(output_gpkg, bucket_path)])
    print(f"uploaded {output_gpkg.name}", flush=True)
    return bucket_path


def finish_source_gpkg(
    source_gpkg, local_output, output_gpkg, statistics, output_shape, inference_seconds,
):
    """Build overviews after inference has closed this file's output connection."""
    overviews_started = time.perf_counter()
    build_sparse_overviews(local_output)
    overviews_seconds = time.perf_counter() - overviews_started
    result = finalize_output(
        source_gpkg,
        local_output,
        statistics,
        output_shape,
    )
    # Publish only complete files; preserve an earlier output if finalization fails.
    output_gpkg.parent.mkdir(parents=True, exist_ok=True)
    partial_output = output_gpkg.with_suffix(".gpkg.partial")
    if local_output != partial_output:
        shutil.copyfile(local_output, partial_output)
        local_output.unlink()
    partial_output.replace(output_gpkg)
    result["output"] = str(output_gpkg)
    result["inference_seconds"] = inference_seconds
    result["overviews_seconds"] = overviews_seconds
    result["tiles_per_second"] = result["tiles"] / inference_seconds
    upload_started = time.perf_counter()
    result["bucket_path"] = upload_output(output_gpkg)
    result["upload_seconds"] = time.perf_counter() - upload_started
    print(json.dumps(result, indent=2))
    return result

# %% [markdown]
# ## Run the analysis for every imagery GeoPackage
# It is safe to inspect or edit `SOURCE_GPKGS` first. One background thread
# builds overviews, saves the completed output to durable storage, and uploads
# it to the bucket while the next file is inferred. Only one input and at most two outputs occupy `/scratch`.
# When an input fits locally but leaves too little room for predictions (notably
# the national `-imagery-full.gpkg`), its output is written directly to a temporary
# file beside the durable output. Completed files replace the final output only
# after overviews and metadata are finished. The background queue stays bounded,
# and the cell waits for every upload before returning. Upload failures surface
# here; the completed durable file remains available to retry.

# %%
results = []
with ThreadPoolExecutor(max_workers=1) as overview_executor:
    previous_output = None
    for file_index, (source_gpkg, output_gpkg) in enumerate(zip(SOURCE_GPKGS, OUTPUT_GPKGS)):
        print(f"processing {source_gpkg.name}", flush=True)
        source_bytes = source_gpkg.stat().st_size
        required_bytes = source_bytes + 1024**3
        if shutil.disk_usage(LOCAL_ROOT).free < required_bytes and previous_output is not None:
            results.append(previous_output.result())
            previous_output = None
        free_bytes = shutil.disk_usage(LOCAL_ROOT).free
        if free_bytes < required_bytes:
            raise OSError(f"Insufficient node-local scratch for {source_gpkg.name}: "
                          f"need {required_bytes / 1024**3:.1f} GiB free for its input")
        local_source = LOCAL_ROOT / source_gpkg.name
        # Keep writes local when there is ample space for predictions/overviews.
        # Large national inputs use durable output storage so they still fit.
        if free_bytes >= 3 * source_bytes + 1024**3:
            local_output = LOCAL_ROOT / f"{file_index}-{output_gpkg.name}"
        else:
            output_gpkg.parent.mkdir(parents=True, exist_ok=True)
            local_output = output_gpkg.with_suffix(".gpkg.partial")
            print(f"writing predictions directly to {local_output}", flush=True)
        copy_started = time.perf_counter()
        try:
            shutil.copyfile(source_gpkg, local_source)
            print(f"local staging: {time.perf_counter() - copy_started:.1f} s", flush=True)
            inference_started = time.perf_counter()
            statistics, output_shape = run_inference(local_source, local_output)
        finally:
            local_source.unlink(missing_ok=True)
        inference_seconds = time.perf_counter() - inference_started
        if previous_output is not None:
            results.append(previous_output.result())
        previous_output = overview_executor.submit(
            finish_source_gpkg, source_gpkg, local_output, output_gpkg,
            statistics, output_shape, inference_seconds,
        )
    if previous_output is not None:
        results.append(previous_output.result())

results

# %% [markdown]
# Each output contains z17 model tiles and sparse lower-zoom overview tiles.
# PNG values are uint8 percentages from 0 to 100. Complete tiles are single-band;
# boundary overviews add alpha to make missing quadrants transparent. GDAL exposes
# the layer as grayscale + alpha throughout. A later notebook can add a
# `building_fractional_count` table using the same tile grid.

# %% [markdown]
# ## Completed uploads
# Files are uploaded individually in the background completion step above.
# If inference fails later, earlier uploads remain in `z17-inference`.
# If an upload fails, retry its retained local file with
# `upload_output(OUTPUT_GPKGS[index])`; other inputs need not have finished.

# %%
print(f"uploaded {len(results)} files to {HF_BUCKET}/{HF_OUTPUT_PREFIX}")
