"""Sentinel-2 patch archive: one 15-band GeoTIFF per (patch, datatake).

For every sample rectangle and every Sentinel-2 acquisition covering it, this
fetches an aligned 15-band tile via
``computePixels`` (through :mod:`~ssd_rs.ee_setup`), screens it with Cloud
Score+, and writes it to ``gs://{BUCKET}/{PREFIX}/z{zone}/{patch}/{key}.tif``.

Resume is driven by a **state parquet** (``{PREFIX}/state/z{zone}.parquet``)
that records every terminal decision — written AND the cloud/nodata/off
rejections that leave no file behind. By default :func:`run` TRUSTS that state
and never lists the bucket (listing thousands of folders took 30-60 min); pass
``relist=True`` for a slower pass that folds any on-disk frame missing from
state back into it.

    from ssd_rs import s2_export
    s2_export.init(authenticate=True)                     # Colab
    indices = s2_export.build_or_load_indices(36)         # cached in the bucket
    s2_export.run(36, *indices, limit_patches=25)         # pilot
    s2_export.run(36, *indices)                           # full, resumable
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import ee
import pandas as pd
import pyproj
import shapely
import shapely.geometry
from shapely.geometry import box
from shapely.strtree import STRtree

from . import ee_setup, gcs, patches
from .config import (
    ALL_BANDS, BANDS, BUCKET, CS_CLEAR, END, MAX_CLOUD_FRAC, MAX_SCENE_CLOUD,
    MIN_COVERAGE, PATCH_M, PATCH_PX, PREFIX, SCALE, START, X0, Y0,
    tiff_creation_options,
)
from .ee_setup import init  # re-exported so notebooks can call s2_export.init()

__all__ = ["init", "build_or_load_indices", "load_indices", "run"]

TERMINAL_STATUSES = {"written", "cloud", "nodata", "off"}


# --------------------------------------------------------------- granule index

_DATATAKE_PATTERN = re.compile(r"GS2([ABCD])_(\d{8}T\d{6})")


def datatake_key(datatake_id: str) -> str:
    """``GS2B_20230704T083531_035611_N05.10`` -> ``20230704T083531_S2B`` — the
    per-acquisition folder/file key."""
    match = _DATATAKE_PATTERN.match(datatake_id)
    return f"{match.group(2)}_S2{match.group(1)}"


def build_granule_index(
    zone: int, *, archive_prefix: str = PREFIX,
    include_adjacent_mgrs: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Every (granule, tile, datatake, time) the archive may need, plus one
    footprint envelope per MGRS tile (a superset mapping — the per-frame screen
    rejects patches a datatake does not actually cover). Cached in the bucket."""
    # v2 uses the union of every acquisition footprint for each MGRS tile.
    # A single granule can be only a partial orbit swath and is not a valid
    # proxy for the tile's complete historical coverage.
    suffix = "_crosszone_v2" if include_adjacent_mgrs else ""
    granule_path = f"{archive_prefix}/index/granules_z{zone}{suffix}.parquet"
    tiles_path = f"{archive_prefix}/index/tiles_z{zone}{suffix}.json"
    granules = gcs.read_parquet(ee_setup.bucket, granule_path)
    if (granules is not None and "product_id" in granules.columns
            and ee_setup.bucket.blob(tiles_path).exists()):
        tile_footprints = {
            tile: shapely.geometry.shape(geometry) for tile, geometry in
            json.loads(gcs.blob_bytes(ee_setup.bucket, tiles_path)).items()}
        print(f"zone {zone}: {len(granules)} granules, "
              f"{len(tile_footprints)} tiles (cached)")
        return granules, tile_footprints

    yearly = []
    for year in range(int(START[:4]), int(END[:4])):
        collection = (
            ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
            .filterBounds(patches.zone_region(zone))
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_SCENE_CLOUD)))
        if not include_adjacent_mgrs:
            collection = collection.filter(
                ee.Filter.stringStartsWith("MGRS_TILE", str(zone)))
        # Keep identity fields in tupled rows. Independent aggregate_array
        # calls silently misalign columns when any property is absent.
        rows = ee.List(collection.reduceColumns(
            ee.Reducer.toList(5),
            ["system:index", "MGRS_TILE", "DATATAKE_IDENTIFIER",
             "system:time_start", "PRODUCT_ID"],
        ).get("list")).getInfo()
        yearly.append(pd.DataFrame(
            rows, columns=["granule", "tile", "dt_id", "t", "product_id"]))
        print(f"  {year}: {len(yearly[-1])} granules")
    granules = pd.concat(yearly, ignore_index=True)
    granules["t"] = pd.to_datetime(granules["t"], unit="ms", utc=True)
    granules["dt_key"] = granules["dt_id"].map(datatake_key)

    collection = (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterDate(START, END)
        .filterBounds(patches.zone_region(zone))
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_SCENE_CLOUD)))
    if not include_adjacent_mgrs:
        collection = collection.filter(
            ee.Filter.stringStartsWith("MGRS_TILE", str(zone)))
    tiles = sorted(granules.tile.unique())
    def tile_envelope(tile):
        geometry = ee_setup.retry(
            lambda: collection.filter(ee.Filter.eq("MGRS_TILE", tile))
            .geometry(1000).bounds(1000).getInfo())
        return tile, shapely.geometry.shape(geometry).envelope

    # One historical union per MGRS tile avoids false gaps from an arbitrary
    # partial swath and stays below EE's combined-union memory cap.
    with ThreadPoolExecutor(max_workers=8) as pool:
        tile_footprints = dict(pool.map(tile_envelope, tiles))

    gcs.write_parquet(ee_setup.bucket, granules, granule_path)
    ee_setup.bucket.blob(tiles_path).upload_from_string(json.dumps(
        {tile: shapely.geometry.mapping(geometry)
         for tile, geometry in tile_footprints.items()}))
    print(f"zone {zone}: {len(granules)} granules, "
          f"{len(tile_footprints)} tiles (built + cached)")
    return granules, tile_footprints


def build_angles_index(
    zone: int, *, archive_prefix: str = PREFIX,
    include_adjacent_mgrs: bool = False,
) -> pd.DataFrame:
    """Mean incidence angles per granule — the satellite viewing geometry the
    paper feeds as metadata channels. One metadata pass over the same filtered
    collection as the granule index (no pixel traffic); cached in the bucket.
    The training notebook joins these to frames via the S2_GRANULES tag."""
    suffix = "_crosszone" if include_adjacent_mgrs else ""
    path = f"{archive_prefix}/index/angles_z{zone}{suffix}.parquet"
    cached = gcs.read_parquet(ee_setup.bucket, path)
    if cached is not None:
        print(f"zone {zone}: {len(cached)} granule angles (cached)")
        return cached

    yearly = []
    for year in range(int(START[:4]), int(END[:4])):
        collection = (
            ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
            .filterBounds(patches.zone_region(zone))
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_SCENE_CLOUD)))
        if not include_adjacent_mgrs:
            collection = collection.filter(
                ee.Filter.stringStartsWith("MGRS_TILE", str(zone)))
        # a tupled reducer keeps rows aligned by construction: a granule
        # missing either angle property is dropped WHOLE (separate
        # aggregate_array calls would silently misalign the lists — some
        # granules genuinely lack these properties). Granules without a row
        # get the training-time fallback angles.
        rows = ee.List(collection.reduceColumns(
            ee.Reducer.toList(3),
            ["system:index", "MEAN_INCIDENCE_AZIMUTH_ANGLE_B8",
             "MEAN_INCIDENCE_ZENITH_ANGLE_B8"],
        ).get("list")).getInfo()
        frame = pd.DataFrame(
            rows, columns=["granule", "incidence_azimuth", "incidence_zenith"])
        yearly.append(frame)
        print(f"  {year}: {len(frame)} granule angles")
    table = pd.concat(yearly, ignore_index=True)
    gcs.write_parquet(ee_setup.bucket, table, path)
    print(f"zone {zone}: {len(table)} granule angles (built + cached)")
    return table


def build_or_load_indices(zone: int):
    """``(patch_table, granules, tile_footprints)``, building and caching
    whatever is missing. Needs Earth Engine; use in the notebook's first run."""
    patch_table = patches.build_patch_table(zone)
    granules, tile_footprints = build_granule_index(zone)
    return patch_table, granules, tile_footprints


def load_indices(zone: int):
    """Load pre-built indices; error if absent (a headless worker should not
    rebuild — run the notebook's index cells once first)."""
    patch_table = patches.load_patch_table(zone)
    granules = gcs.read_parquet(ee_setup.bucket, f"{PREFIX}/index/granules_z{zone}.parquet")
    tiles_path = f"{PREFIX}/index/tiles_z{zone}.json"
    if granules is None or not ee_setup.bucket.blob(tiles_path).exists():
        raise FileNotFoundError(
            f"granule index for zone {zone} not found — run "
            "s2_export.build_or_load_indices() in the notebook once first")
    tile_footprints = {
        tile: shapely.geometry.shape(geometry) for tile, geometry in
        json.loads(gcs.blob_bytes(ee_setup.bucket, tiles_path)).items()}
    print(f"zone {zone}: {len(patch_table)} patches, {len(granules)} granules, "
          f"{len(tile_footprints)} tiles")
    return patch_table, granules, tile_footprints


# --------------------------------------------------------------------- worker

_expression_cache: dict[tuple, ee.Image] = {}
_expression_lock = threading.Lock()


def datatake_image(granule_ids: tuple[str, ...]) -> ee.Image:
    """The 15-band image for one acquisition, built from EXPLICIT granule asset
    ids (no per-request collection query — this is what keeps a request ~1 s
    rather than ~3 s). Mosaics the granules where a datatake spans several MGRS
    tiles."""
    with _expression_lock:
        image = _expression_cache.get(granule_ids)
        if image is None:
            sentinel = [ee.Image("COPERNICUS/S2_HARMONIZED/" + g) for g in granule_ids]
            cloud_score = [ee.Image("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED/" + g)
                           for g in granule_ids]
            sentinel_mosaic = (sentinel[0] if len(sentinel) == 1
                               else ee.ImageCollection.fromImages(sentinel).mosaic())
            cloud_mosaic = (cloud_score[0] if len(cloud_score) == 1
                            else ee.ImageCollection.fromImages(cloud_score).mosaic())
            image = (sentinel_mosaic.select(BANDS + ["QA60"])
                     .addBands(cloud_mosaic.select("cs_cdf").multiply(10000))
                     .toUint16())
            _expression_cache[granule_ids] = image
    return image


def process_frame(
    patch,
    datatake: str,
    granule_ids: tuple[str, ...],
    screen_first: bool = False,
    *,
    archive_prefix: str = PREFIX,
) -> str:
    """Fetch, cloud-screen and write one (patch, datatake). Returns a status:
    ``written`` / ``cloud`` / ``nodata`` / ``off``."""
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    side_m = int(getattr(patch, "side_m", PATCH_M))
    if side_m <= 0 or side_m % SCALE:
        raise ValueError("patch side must be a positive multiple of 10 m")
    pixels = side_m // SCALE
    zone, left, top = patch.zone, patch.minx, patch.miny + side_m
    if side_m == PATCH_M:
        if ((int(patch.minx) - X0) % PATCH_M
                or (int(patch.miny) - Y0) % PATCH_M):
            raise ValueError(
                f"patch is off the frozen project grid: "
                f"({patch.minx}, {patch.miny})")
    else:
        lattice_m = int(getattr(patch, "lattice_m", 60))
        origin_x = int(getattr(patch, "lattice_origin_x", 0))
        origin_y = int(getattr(patch, "lattice_origin_y", 0))
        if side_m % lattice_m or (
            (int(patch.minx) - origin_x) % lattice_m
            or (int(patch.miny) - origin_y) % lattice_m
        ):
            raise ValueError(
                f"targeted patch is off its {lattice_m} m lattice: "
                f"({patch.minx}, {patch.miny})"
            )
    image = datatake_image(granule_ids)
    if screen_first:
        screen = ee_setup.compute_pixels(
            image, zone, left, top, pixels, SCALE, band_ids=["B2", "cs_cdf"])
        blue, cloud_score = screen["B2"], screen["cs_cdf"]
    else:
        full = ee_setup.compute_pixels(image, zone, left, top, pixels, SCALE)
        blue, cloud_score = full["B2"], full["cs_cdf"]

    valid = blue > 0
    valid_fraction = float(valid.mean())
    if valid_fraction == 0.0:
        return "off"
    if valid_fraction < MIN_COVERAGE:
        return "nodata"
    cloud_fraction = float((cloud_score[valid] < CS_CLEAR * 10000).mean())
    if cloud_fraction > MAX_CLOUD_FRAC:
        return "cloud"

    if screen_first:
        full = ee_setup.compute_pixels(image, zone, left, top, pixels, SCALE)
    with MemoryFile() as memory_file:
        with memory_file.open(
                driver="GTiff", width=pixels, height=pixels,
                count=len(ALL_BANDS), dtype="uint16", crs=f"EPSG:326{int(zone)}",
                transform=from_origin(left, top, SCALE, SCALE), nodata=0,
                **tiff_creation_options(pixels)) as dataset:
            for index, band in enumerate(ALL_BANDS, 1):
                dataset.write(full[band], index)
                dataset.set_band_description(index, band)
            dataset.update_tags(
                S2_DATATAKE_KEY=datatake, S2_GRANULES=",".join(granule_ids),
                S2_CLOUD_FRAC=f"{cloud_fraction:.6f}",
                S2_VALID_FRAC=f"{valid_fraction:.6f}",
                CS_CLEAR_THRESHOLD=str(CS_CLEAR))
        ee_setup.bucket.blob(
            f"{archive_prefix}/z{int(zone)}/{patch.name}/{datatake}.tif"
        ).upload_from_string(memory_file.read(), content_type="image/tiff")
    return "written"


# ------------------------------------------------------------------------ run

def _state_blob(
    zone: int,
    archive_prefix: str,
    state_blob: str | None,
) -> str:
    return state_blob or f"{archive_prefix}/state/z{zone}.parquet"


def _load_state(
    zone: int,
    archive_prefix: str = PREFIX,
    state_blob: str | None = None,
) -> dict:
    table = gcs.read_parquet(
        ee_setup.bucket, _state_blob(zone, archive_prefix, state_blob))
    if table is None:
        return {}
    table = table[table.status.isin(TERMINAL_STATUSES)]  # drop legacy errors -> retry
    return {(row.name_, row.dt_key): row.status for row in
            table.rename(columns={"name": "name_"}).itertuples()}


def _save_state(
    zone: int,
    state: dict,
    archive_prefix: str = PREFIX,
    state_blob: str | None = None,
) -> None:
    if state:
        gcs.write_parquet(ee_setup.bucket, pd.DataFrame(
            [{"name": name, "dt_key": datatake, "status": status}
             for (name, datatake), status in state.items()]),
            _state_blob(zone, archive_prefix, state_blob))


def run(zone: int, patch_table: pd.DataFrame, granules: pd.DataFrame,
        tile_footprints: dict, *, start: str = START, end: str = END,
        workers: int = 144, patch_workers: int = 16,
        limit_patches: int | None = None, screen_first: bool = False,
        use_state: bool = True, relist: bool = False,
        archive_prefix: str = PREFIX,
        state_blob: str | None = None) -> Counter:
    """Archive every (patch, datatake) in scope, resumably.

    By default TRUSTS the state parquet and never lists the bucket — frames
    recorded there (written or rejected) are skipped instantly (reported
    ``done``). ``relist=True`` additionally lists each patch folder and folds
    any on-disk frame missing from state back into it (reported ``found``); use
    it after an ungraceful kill or when mixing writers. ``use_state=False``
    disables state entirely (smoke runs). ``state_blob`` can isolate resumable
    state for disjoint parallel patch shards while ``archive_prefix`` keeps
    their imagery in the same canonical archive."""
    assert ee_setup.bucket is not None, "call s2_export.init() first"
    selected = patch_table.head(limit_patches) if limit_patches else patch_table
    in_window = granules[(granules.t >= pd.Timestamp(start, tz="UTC")) &
                         (granules.t < pd.Timestamp(end, tz="UTC"))]

    footprints = list(tile_footprints.items())
    tree = STRtree([geometry for _, geometry in footprints])
    to_lonlat = pyproj.Transformer.from_crs(32600 + zone, 4326, always_xy=True)

    def tiles_covering(patch) -> list[str]:
        side_m = int(getattr(patch, "side_m", PATCH_M))
        longitudes, latitudes = to_lonlat.transform(
            [patch.minx, patch.minx + side_m],
            [patch.miny, patch.miny + side_m],
        )
        bounding_box = box(min(longitudes), min(latitudes),
                           max(longitudes), max(latitudes))
        return [footprints[i][0]
                for i in tree.query(bounding_box, predicate="intersects")]

    granules_by_tile = dict(iter(in_window.groupby("tile")))
    state = _load_state(zone, archive_prefix, state_blob) if use_state else {}
    if use_state:
        print(f"state: {len(state):,} prior decisions "
              f"({'relist reconcile on' if relist else 'trusting state'})")

    request_pool = ThreadPoolExecutor(workers)
    statuses = Counter()

    def handle_patch(patch):
        covering = [tile for tile in tiles_covering(patch)
                    if tile in granules_by_tile]
        results = []
        if not covering:
            return results
        candidates = pd.concat([granules_by_tile[tile] for tile in covering],
                               ignore_index=True)
        # Targeted archives (for example dated HOT campaigns) can attach a
        # narrower acquisition window to each patch. The national archive's
        # patch table has no such columns and retains the historical global
        # start/end behaviour.
        export_start = getattr(patch, "export_start", None)
        export_end = getattr(patch, "export_end", None)
        if export_start is not None and not pd.isna(export_start):
            candidates = candidates[
                candidates.t >= pd.Timestamp(export_start, tz="UTC")]
        if export_end is not None and not pd.isna(export_end):
            candidates = candidates[
                candidates.t < pd.Timestamp(export_end, tz="UTC")]
        on_disk = set()
        if relist:
            on_disk = {blob.name.rsplit("/", 1)[-1].removesuffix(".tif") for blob in
                       ee_setup.bucket.list_blobs(
                           prefix=f"{archive_prefix}/z{zone}/{patch.name}/")}
        jobs = []
        for datatake, group in sorted(candidates.groupby("dt_key")):
            key = (patch.name, datatake)
            if key in state:
                results.append((*key, "done"))          # trusted: already decided
            elif datatake in on_disk:
                results.append((*key, "found"))         # reconcile -> state=written
            else:
                jobs.append((datatake, tuple(sorted(group.granule))))

        def run_one(job):
            datatake, granule_ids = job
            try:
                status = process_frame(
                    patch, datatake, granule_ids,
                    screen_first=screen_first,
                    archive_prefix=archive_prefix)
            except Exception as error:
                status = f"error:{type(error).__name__}"
            return (patch.name, datatake, status)

        results += list(request_pool.map(run_one, jobs))
        return results

    processed = last_processed = 0
    last_report = last_save = time.monotonic()
    with ThreadPoolExecutor(patch_workers) as patch_pool:
        futures = [patch_pool.submit(handle_patch, patch)
                   for patch in selected.itertuples()]
        for done, future in enumerate(as_completed(futures), 1):
            for name, datatake, status in future.result():
                base = status.split(":")[0]
                statuses[base] += 1
                processed += 1
                if base in TERMINAL_STATUSES:
                    state[(name, datatake)] = base       # fresh terminal decision
                elif base == "found":
                    state[(name, datatake)] = "written"  # reconciled on-disk frame
                # "done" already in state; "error" not recorded (retries)
            if use_state and time.monotonic() - last_save > 300:
                _save_state(zone, state, archive_prefix, state_blob)
                last_save = time.monotonic()
            if done % 10 == 0 or done == len(futures):
                now = time.monotonic()
                rate = (processed - last_processed) / max(now - last_report, 1e-9)
                last_processed, last_report = processed, now
                print(f"  {done}/{len(futures)} patches | {dict(statuses)} | "
                      f"{rate:.1f} frames/s", flush=True)
    if use_state:
        _save_state(zone, state, archive_prefix, state_blob)
    print("done:", dict(statuses))
    return statuses
