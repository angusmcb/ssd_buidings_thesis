"""Georeferenced prediction blocks (docs/inference_methodology.md §9.2).

Each block CORE is written as **two** single-band Cloud-Optimized GeoTIFFs
in the zone's native CRS — a GeoTIFF is single-dtype, so each product takes
its natural type:

- ``presence`` — building probability as 0..100 percent, uint8 (nodata 255;
  0 is a valid "no building" value);
- ``count``    — per-cell building-count **contribution** (the predicted
  mean native 0.5 m centroid density x ``count_cell_area_factor`` = 64, so
  the raster sum IS the estimated building total, §9.2), float32. Values
  below ``config.count_zero_epsilon`` are written as exactly 0 — empty land
  otherwise carries the softplus tail's tiny nonzero density, which neither
  compresses nor helps a total, and whose national sum is the §8
  false-positive accumulation. That zeroing, not the dtype, is what shrinks
  the file (~21x on a dense block, to ~nothing on empty land); float32 is
  kept over float16 because float16 GeoTIFFs are not portable across GDAL
  versions/QGIS — an easy-access requirement, not a size one.

Height and the genuine-frame count are dropped from the published product;
the frame count rides along as a per-image tag.

Cores exactly partition the output grid, so mosaicking is pure placement —
no blending. Products are per UTM zone; the 35/36 overlap band is
deliberately predicted in both zones and deduplication is left to the
consumer (§9.2).

Everything written here stays in the PRIVATE operational bucket (§9.3):
block COGs, state and manifests are working/provenance artefacts, not
website assets. Publishing is a separate validate->render->release step into
the public bucket (viewer_design.md §3.1) — nothing in this package writes
there.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ssd_rs.paths import exports_dir

from .config import (
    PRESENCE_NODATA,
    PRESENCE_SCALE,
    InferenceConfig,
    block_output_blob,
)
from .grid import Block

if TYPE_CHECKING:
    from google.cloud.storage import Bucket


def block_output_path(config: InferenceConfig, zone: int, year: int,
                      block_name: str, product: str) -> Path:
    root = config.output_dir or (exports_dir() / "inference"
                                 / config.run_name / "outputs")
    return root / f"z{zone}" / f"y{year}" / product / f"{block_name}.tif"


def _write_single_band_cog(path: Path, block: Block, band: np.ndarray,
                           dtype: str, band_name: str, tags: dict[str, str],
                           nodata: float | None = None) -> str:
    """Write one single-band core COG atomically; return its sha256."""
    import rasterio
    from rasterio.transform import Affine

    side = block.core_m // int(block.core_transform()[0])
    if band.shape != (side, side):
        raise ValueError(f"{band_name} band has shape {band.shape}, "
                         f"expected {(side, side)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part.tif")
    # GDAL's floating-point predictor (3) applies only to Float32/64; integer
    # rasters use horizontal differencing (2).
    predictor = 3 if np.dtype(dtype).kind == "f" else 2
    profile = dict(
        driver="COG", width=side, height=side, count=1, dtype=dtype,
        crs=f"EPSG:326{block.zone}", transform=Affine(*block.core_transform()),
        compress="ZSTD", level=19, predictor=predictor,
        overview_resampling="average")
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(temporary, "w", **profile) as dataset:
        dataset.write(band.astype(dtype), 1)
        dataset.set_band_description(1, band_name)
        dataset.update_tags(**tags)
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_block_products(config: InferenceConfig, block: Block, year: int,
                         presence: np.ndarray, count_contribution: np.ndarray,
                         qa_frames: int, tags: dict[str, str],
                         ) -> dict[str, tuple[Path, str]]:
    """Write the published presence + count products for one core.

    ``presence`` is a probability in [0, 1]; ``count_contribution`` is
    density x count_cell_area_factor. Returns ``{product: (path, sha256)}``.
    """
    shared = dict(tags, BLOCK=block.name, YEAR=str(year),
                  QA_GENUINE_FRAMES=str(qa_frames))

    percent = np.rint(np.clip(presence, 0.0, 1.0) * PRESENCE_SCALE)
    percent = percent.astype(np.uint8)
    presence_path = block_output_path(config, block.zone, year, block.name,
                                      "presence")
    presence_sha = _write_single_band_cog(
        presence_path, block, percent, "uint8", "presence_percent",
        dict(shared, PRESENCE_SCALE=str(PRESENCE_SCALE)),
        nodata=float(PRESENCE_NODATA))

    count = np.where(count_contribution < config.count_zero_epsilon, 0.0,
                     count_contribution).astype(np.float32)
    count_path = block_output_path(config, block.zone, year, block.name,
                                   "count")
    count_sha = _write_single_band_cog(
        count_path, block, count, "float32", "count_contribution",
        dict(shared, COUNT_CELL_AREA_FACTOR=tags.get("COUNT_CELL_AREA_FACTOR", ""),
             COUNT_ZERO_EPSILON=repr(config.count_zero_epsilon),
             COUNT_BAND_IS_CONTRIBUTION="1"))
    return {"presence": (presence_path, presence_sha),
            "count": (count_path, count_sha)}


def upload_block(bucket: "Bucket", config: InferenceConfig, path: Path,
                 zone: int, year: int, block_name: str, product: str) -> str:
    blob_name = block_output_blob(config.run_name, zone, year, block_name,
                                  product)
    bucket.blob(blob_name).upload_from_filename(path)
    return blob_name


def mosaic_blocks(bucket: "Bucket", config: InferenceConfig, zone: int,
                  year: int, destination: Path,
                  bounds: tuple[int, int, int, int] | None = None,
                  product: str = "count") -> Path:
    """Combine one product's written block cores into one annual COG. Cores
    partition the grid, so this is pure placement (merge sees no overlaps,
    §9.1). Meant for pilot areas and QA extracts — pass ``bounds`` to keep it
    small; a whole zone at 4 m belongs in a tiling step, not one raster."""
    import rasterio
    from rasterio.merge import merge

    from .grid import parse_block_name

    prefix = block_output_blob(config.run_name, zone, year, "",
                               product).rsplit("/", 1)[0]
    names = [blob.name for blob in bucket.list_blobs(prefix=prefix + "/")
             if blob.name.endswith(".tif")]
    if bounds is not None:
        def core_intersects(blob_name: str) -> bool:
            block = parse_block_name(
                blob_name.rsplit("/", 1)[-1].removesuffix(".tif"), config)
            left, bottom, right, top = block.core_bounds
            return not (right <= bounds[0] or left >= bounds[2]
                        or top <= bounds[1] or bottom >= bounds[3])
        names = [name for name in names if core_intersects(name)]
    if not names:
        raise FileNotFoundError(f"no block outputs under {prefix}/ for the "
                                "requested area")

    local_dir = Path(config.cache_dir) / "inference" / config.run_name \
        / "mosaic_inputs" / f"z{zone}_y{year}_{product}"
    local_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in names:
        local = local_dir / name.rsplit("/", 1)[-1]
        if not local.exists():
            bucket.blob(name).download_to_filename(local)
        paths.append(local)

    datasets = [rasterio.open(path) for path in paths]
    try:
        dtype = datasets[0].dtypes[0]
        nodata = datasets[0].nodata
        descriptions = datasets[0].descriptions
        mosaic, transform = merge(datasets, bounds=bounds, nodata=nodata)
        profile = {
            "driver": "COG", "width": mosaic.shape[2], "height": mosaic.shape[1],
            "count": mosaic.shape[0], "dtype": dtype,
            "crs": f"EPSG:326{zone}", "transform": transform,
            "compress": "ZSTD", "level": 19, "overview_resampling": "average",
        }
        if nodata is not None:
            profile["nodata"] = nodata
        destination.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(destination, "w", **profile) as output:
            output.write(mosaic.astype(dtype))
            for index, band_name in enumerate(descriptions, 1):
                if band_name:
                    output.set_band_description(index, band_name)
            output.update_tags(RUN=config.run_name, YEAR=str(year),
                               PRODUCT=product, BLOCKS=str(len(paths)))
    finally:
        for dataset in datasets:
            dataset.close()
    print(f"mosaicked {len(paths)} {product} blocks -> {destination}")
    return destination
