"""Open Buildings Temporal label archive: one 3-band GeoTIFF per (patch, year).

For every sample rectangle (from :mod:`~ssd_rs.patches`) and every Open
Buildings Temporal year, this fetches the three label bands at 4 m via
``computePixels`` (through :mod:`~ssd_rs.ee_setup`) — on the SAME frozen grid
as the imagery, so labels and imagery pair folder-for-folder — and writes them
to ``gs://{BUCKET}/{PREFIX}/labels/z{zone}/{patch}/{year}.tif``.

Unlike the imagery, every (patch, year) yields a valid tile (0 is a valid "no
building" label), so there are no rejections and resume is a simple skip of
years already on disk.

    from ssd_rs import ob_export, patches
    ob_export.init(authenticate=True)
    table = patches.build_patch_table(36)
    ob_export.run(36, table, limit_patches=25)     # pilot
    ob_export.run(36, table)                        # full
"""
from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import ee
import numpy as np
import pandas as pd

from . import ee_setup, eeutils
from .config import (
    LABEL_BANDS, LABEL_MULT, LABEL_PX, LABEL_SCALE, PATCH_M, PREFIX,
    tiff_creation_options,
)
from .ee_setup import init  # re-exported so notebooks can call ob_export.init()

__all__ = ["init", "label_assets", "run"]

_ASSET_COLLECTION = "GOOGLE/Research/open-buildings-temporal/v1"


def label_assets(zone: int) -> dict[int, str]:
    """``{year: asset_id}`` for this zone's Open Buildings Temporal images.
    ``eeutils.open_buildings`` restricts to the zone's own image, so the ids
    encode this zone only (e.g. ``17_EPSG_32636_2022_06_30``)."""
    ids = eeutils.open_buildings(zone).aggregate_array("system:index").getInfo()
    return {int(asset_id.split("_")[-3]): f"{_ASSET_COLLECTION}/{asset_id}"
            for asset_id in ids}


def process_label(patch, year: int, asset_id: str) -> str:
    """Fetch and write the 3-band label tile for one (patch, year). Values are
    stored uint16 with GeoTIFF band scales (fraction x10000, height in cm,
    presence x10000)."""
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    zone, left, top = patch.zone, patch.minx, patch.miny + PATCH_M
    # The OBT asset's 4 m request is served by its precomputed mean pyramid.
    # This is the desired representation: 4 m mean native count density, with
    # the 64x area correction applied only when a map is integrated to a count.
    array = ee_setup.compute_pixels(
        ee.Image(asset_id), zone, left, top, LABEL_PX, LABEL_SCALE)
    with MemoryFile() as memory_file:
        with memory_file.open(
                driver="GTiff", width=LABEL_PX, height=LABEL_PX,
                count=len(LABEL_BANDS), dtype="uint16",
                crs=f"EPSG:326{int(zone)}",
                transform=from_origin(left, top, LABEL_SCALE, LABEL_SCALE),
                **tiff_creation_options(LABEL_PX)) as dataset:
            for index, band in enumerate(LABEL_BANDS, 1):
                scaled = np.clip(array[band] * LABEL_MULT[band], 0, 65535)
                dataset.write(scaled.astype(np.uint16), index)
                dataset.set_band_description(index, band)
            dataset.scales = [1.0 / LABEL_MULT[band] for band in LABEL_BANDS]
            dataset.update_tags(OB_ASSET=asset_id, OB_YEAR=str(year))
        ee_setup.bucket.blob(
            f"{PREFIX}/labels/z{int(zone)}/{patch.name}/{year}.tif"
        ).upload_from_string(memory_file.read(), content_type="image/tiff")
    return "written"


def run(zone: int, patch_table: pd.DataFrame, *, years: list[int] | None = None,
        workers: int = 32, patch_workers: int = 8,
        limit_patches: int | None = None) -> Counter:
    """Write a label tile per (patch, year), resumably (skips years already on
    disk per patch). ``years`` defaults to every Open Buildings Temporal year
    available for the zone."""
    assert ee_setup.bucket is not None, "call ob_export.init() first"
    assets = label_assets(zone)
    selected_years = sorted(years) if years else sorted(assets)
    selected = patch_table.head(limit_patches) if limit_patches else patch_table
    print(f"zone {zone}: {len(selected)} patches x years {selected_years}")

    request_pool = ThreadPoolExecutor(workers)
    statuses = Counter()

    def handle_patch(patch):
        present = {blob.name.rsplit("/", 1)[-1].removesuffix(".tif") for blob in
                   ee_setup.bucket.list_blobs(
                       prefix=f"{PREFIX}/labels/z{zone}/{patch.name}/")}
        todo = [year for year in selected_years if str(year) not in present]

        def run_one(year):
            try:
                return process_label(patch, year, assets[year])
            except Exception as error:
                return f"error:{type(error).__name__}"

        return ["exists"] * (len(selected_years) - len(todo)) + \
            list(request_pool.map(run_one, todo))

    processed, start_time = 0, time.monotonic()
    with ThreadPoolExecutor(patch_workers) as patch_pool:
        futures = [patch_pool.submit(handle_patch, patch)
                   for patch in selected.itertuples()]
        for done, future in enumerate(as_completed(futures), 1):
            for status in future.result():
                statuses[status.split(":")[0]] += 1
                processed += 1
            if done % 25 == 0 or done == len(futures):
                rate = processed / max(time.monotonic() - start_time, 1e-9)
                print(f"  {done}/{len(futures)} patches | {dict(statuses)} | "
                      f"{rate:.1f} labels/s", flush=True)
    print("done:", dict(statuses))
    return statuses
