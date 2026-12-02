"""Inference planning: Cloud Score+ screening and frozen shard manifests.

Implements the §4.3 hybrid (docs/inference_methodology.md): Earth Engine is
asked ONLY for ``cs_cdf`` — one request per (shard window, acquisition), a
~4 MB single-band read instead of thirteen spectral bands — and both halves
of the training acceptance rule are evaluated from it per block window:
coverage from the cs_cdf footprint and cloudiness from
``cs_cdf >= CS_CLEAR``. The pilot verifies that this produces exactly the
same accepted frame set as the archive's B2-based rule; rejection reasons may
differ where Cloud Score+'s footprint is smaller. Frame
selection then applies the normative training rule — the imported
``select_stack_frames`` plus the half-window pre-filter — per (block, year).

Everything a worker later needs is frozen per shard (§7), append-safe because
each shard owns its own files under ``inference/{run}/manifests/{shard}/``:

- ``screen.parquet``  — every (block, acquisition) decision with its reason;
- ``frames.parquet``  — the chosen chronological frames per (block, year);
- ``granules.parquet``— granule identity: EE id, PRODUCT_ID, GRANULE_ID,
  viewing angles, timestamps;
- ``objects.parquet`` — exact public-GCS object names and generations.

``run.json`` at the run root binds the checkpoint (URI + sha256), code
commit, configuration and block list so a rerun cannot silently pick newer
reprocessed products, different frames or different weights.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import ee
import pandas as pd

from .. import ee_setup, gcs
from ..config import BUCKET, INFERENCE_PREFIX, MODELS_PREFIX, PREFIX, SCALE
from ..training.data import select_stack_frames
from .config import (
    MANIFEST_FORMAT_VERSION,
    InferenceConfig,
    inference_prefix,
    run_manifest_blob,
    shard_manifest_prefix,
)
from .grid import Block, Shard, blocks_for_geometry, group_by_shard
from .products import (
    list_product_objects,
    parse_tile_metadata,
    public_bucket,
    resolve_granule_in_product,
)

S2_COLLECTION = "COPERNICUS/S2_HARMONIZED"
CS_PLUS_COLLECTION = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"

SHARD_ARTIFACTS = ("screen", "frames", "granules", "objects")
SCREEN_COLUMNS = ("block", "dt_key", "status", "valid_fraction",
                  "cloud_fraction", "min_cs_cdf", "granules")
FRAME_COLUMNS = ("block", "year", "position", "dt_key", "timestamp",
                 "ee_granules")
GRANULE_COLUMNS = ("ee_granule", "product_id", "granule_id", "time_start",
                   "incidence_azimuth", "incidence_zenith")
OBJECT_COLUMNS = ("ee_granule", "kind", "band", "object_name", "generation",
                  "size")

_cs_expression_cache: dict[tuple, ee.Image] = {}
_cs_expression_lock = threading.Lock()


def cloud_score_image(granule_ids: tuple[str, ...]) -> ee.Image:
    """cs_cdf x 10000 as uint16 from EXPLICIT Cloud Score+ granule assets,
    mosaicked exactly like the archive exporter's screen
    (:func:`ssd_rs.s2_export.datatake_image`, minus the spectral bands)."""
    with _cs_expression_lock:
        image = _cs_expression_cache.get(granule_ids)
        if image is None:
            assets = [ee.Image(f"{CS_PLUS_COLLECTION}/{g}") for g in granule_ids]
            mosaic = (assets[0] if len(assets) == 1
                      else ee.ImageCollection.fromImages(assets).mosaic())
            image = mosaic.select("cs_cdf").multiply(10000).toUint16()
            _cs_expression_cache[granule_ids] = image
    return image


# ------------------------------------------------------------ block sources

def utm_polygon(lonlat_geometry, zone: int):
    """Project a lon/lat shapely geometry into the zone's UTM metres."""
    import pyproj
    from shapely.ops import transform as shapely_transform

    transformer = pyproj.Transformer.from_crs(4326, 32600 + zone, always_xy=True)
    return shapely_transform(transformer.transform, lonlat_geometry)


def blocks_for_mgrs_tiles(zone: int, tiles: list[str],
                          config: InferenceConfig) -> list[Block]:
    """Blocks whose core intersects any of the named MGRS tiles (the §11
    one-tile pilot entry point). Footprint envelopes come from the archive's
    cached granule index."""
    import shapely.geometry

    tiles_path = f"{PREFIX}/index/tiles_z{zone}.json"
    footprints = json.loads(gcs.blob_bytes(ee_setup.bucket, tiles_path))
    missing = [tile for tile in tiles if tile not in footprints]
    if missing:
        raise KeyError(f"tiles {missing} not in the zone {zone} granule index")
    blocks: dict[str, Block] = {}
    for tile in tiles:
        lonlat = shapely.geometry.shape(footprints[tile])
        for block in blocks_for_geometry(zone, utm_polygon(lonlat, zone), config):
            blocks[block.name] = block
    return sorted(blocks.values(), key=lambda b: (-b.miny, b.minx))


def blocks_for_archive_patches(zone: int, config: InferenceConfig,
                               limit: int | None = None) -> list[Block]:
    """Blocks covering the settlement-selected archive patches — useful for
    pilots that want dense truth, not a complete land grid (§8)."""
    from ..patches import load_patch_table
    from .grid import block_containing

    table = load_patch_table(zone)
    if limit:
        table = table.head(limit)
    blocks: dict[str, Block] = {}
    for row in table.itertuples():
        block = block_containing(zone, row.minx + 1, row.miny + 1, config)
        blocks[block.name] = block
    return sorted(blocks.values(), key=lambda b: (-b.miny, b.minx))


def blocks_for_national_grid(zone: int, config: InferenceConfig) -> list[Block]:
    """The unfiltered national land grid for one zone (§8): every block whose
    core intersects the buffered South Sudan boundary — the same geoBoundaries
    source and buffer training sample selection used — clipped to the zone's
    longitude slice. The boundary geojson is cached beside the run manifests
    so the grid is reproducible without Earth Engine."""
    import shapely.geometry

    from ..eeutils import south_sudan_geometry
    from ..patches import zone_lonlat_bounds

    boundary_blob = f"{INFERENCE_PREFIX}/boundary_ssd_buffered.geojson"
    blob = ee_setup.bucket.blob(boundary_blob)
    if blob.exists():
        lonlat = shapely.geometry.shape(json.loads(blob.download_as_bytes()))
    else:
        geojson = south_sudan_geometry().getInfo()
        lonlat = shapely.geometry.shape(geojson)
        blob.upload_from_string(json.dumps(geojson))
        print("cached national boundary:", boundary_blob)
    zone_slice = shapely.geometry.box(*zone_lonlat_bounds(zone))
    clipped = lonlat.intersection(zone_slice)
    return blocks_for_geometry(zone, utm_polygon(clipped, zone), config)


# --------------------------------------------------------------- screening

def candidate_datatakes(granules: pd.DataFrame, tile_footprints: dict,
                        shard: Shard, start: pd.Timestamp,
                        end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """dt_key -> granule rows for acquisitions that may cover the shard's
    screen window in [start, end)."""
    import shapely.geometry

    screen_utm = shapely.geometry.box(*shard.screen_bounds)
    import pyproj
    from shapely.ops import transform as shapely_transform

    to_lonlat = pyproj.Transformer.from_crs(32600 + shard.zone, 4326,
                                            always_xy=True)
    screen_lonlat = shapely_transform(to_lonlat.transform, screen_utm)
    covering = {tile for tile, footprint in tile_footprints.items()
                if footprint.intersects(screen_lonlat)}
    in_window = granules[(granules.t >= start) & (granules.t < end)
                         & granules.tile.isin(covering)]
    return dict(iter(in_window.groupby("dt_key")))


def screen_shard(shard: Shard, blocks: list[Block],
                 datatakes: dict[str, pd.DataFrame], config: InferenceConfig,
                 workers: int = 32) -> pd.DataFrame:
    """One cs_cdf read per acquisition over the shard's screen window, then
    the archive-equivalent acceptance decision per block window (§4.3)."""
    clear_threshold = int(round(config.cs_clear * 10000))
    slices = {block.name: shard.block_screen_slice(block) for block in blocks}

    def screen_one(item) -> list[dict]:
        dt_key, group = item
        granule_ids = tuple(sorted(group.granule))
        array = ee_setup.compute_pixels(
            cloud_score_image(granule_ids), shard.zone,
            shard.screen_bounds[0], shard.screen_bounds[3],
            shard.screen_pixels, SCALE)["cs_cdf"]
        rows = []
        for block in blocks:
            window = array[slices[block.name]]
            footprint = window > 0
            valid_fraction = float(footprint.mean())
            if valid_fraction == 0.0:
                status, cloud_fraction = "off", 0.0
            elif valid_fraction < config.min_coverage:
                status, cloud_fraction = "nodata", 0.0
            else:
                cloud_fraction = float((window[footprint] < clear_threshold).mean())
                status = ("cloud" if cloud_fraction > config.max_cloud_frac
                          else "accepted")
            rows.append({
                "block": block.name, "dt_key": dt_key, "status": status,
                "valid_fraction": valid_fraction,
                "cloud_fraction": cloud_fraction,
                "min_cs_cdf": float(window[footprint].min()) / 10000
                              if footprint.any() else float("nan"),
                "granules": ",".join(granule_ids),
            })
        return rows

    records: list[dict] = []
    with ThreadPoolExecutor(workers) as pool:
        for rows in pool.map(screen_one, sorted(datatakes.items())):
            records.extend(rows)
    # Preserve the manifest schema when a geographic edge shard has no
    # candidate datatakes.  Pandas otherwise creates a columnless DataFrame,
    # which makes the normal empty-shard path fail before it can be frozen.
    return pd.DataFrame.from_records(records, columns=SCREEN_COLUMNS)


# ---------------------------------------------------------- frame selection

def select_shard_frames(blocks: list[Block], screen: pd.DataFrame,
                        config: InferenceConfig) -> pd.DataFrame:
    """Frozen chronological frames per (block, year), by the normative
    training rule (§5.3): half-window pre-filter, then
    ``select_stack_frames``, then chronological positions."""
    accepted = screen[screen.status == "accepted"]
    granules_by_dt = dict(zip(accepted.dt_key, accepted.granules))
    accepted_by_block = dict(iter(accepted.groupby("block")))
    records: list[dict] = []
    for block in blocks:
        rows = accepted_by_block.get(block.name)
        if rows is None:
            continue
        frames = [(pd.to_datetime(dt_key[:15], format="%Y%m%dT%H%M%S"), dt_key)
                  for dt_key in rows.dt_key]
        for year in config.years:
            anchor = pd.Timestamp(config.anchor_dates[year])
            window = [(stamp, dt_key) for stamp, dt_key in frames
                      if abs((stamp - anchor).days) < config.half_window_days]
            stack = select_stack_frames(window, anchor, config.t_frames)
            records.extend({
                "block": block.name, "year": year, "position": position,
                "dt_key": dt_key, "timestamp": stamp,
                "ee_granules": granules_by_dt[dt_key],
            } for position, (stamp, dt_key) in enumerate(stack))
    return pd.DataFrame.from_records(records, columns=FRAME_COLUMNS)


# ------------------------------------------------- granule identity/objects

def resolve_granules_and_objects(
        ee_to_product_id: dict[str, str], workers: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Granule identity, viewing angles, sensing time AND every object's name
    and generation — all from the public mirror and the raw ``MTD_TL.xml``,
    with no Earth Engine.

    For a given SAFE the XML is authoritative, so it cannot disagree with the
    values Earth Engine exposes (Earth Engine copies them from the same
    metadata). ``ee_to_product_id`` carries the exact ``PRODUCT_ID`` captured
    from Earth Engine during granule-index construction; the public mirror is
    used only to discover the corresponding GRANULE folder. Returns
    ``(granules, objects)`` with the same schema the pipeline used before.
    A partially mirrored product fails here, at planning time.
    """
    if not ee_to_product_id:
        return (
            pd.DataFrame.from_records([], columns=GRANULE_COLUMNS),
            pd.DataFrame.from_records([], columns=OBJECT_COLUMNS),
        )

    bucket = public_bucket(workers * 2)

    def resolve_one(ee_granule: str):
        product_id = ee_to_product_id[ee_granule]
        granule_id = resolve_granule_in_product(bucket, product_id, ee_granule)
        objects = list_product_objects(bucket, product_id, granule_id)
        name, generation, _ = objects.tile_metadata
        tile_metadata = parse_tile_metadata(
            bucket.blob(name, generation=generation).download_as_bytes())
        granule_row = {
            "ee_granule": ee_granule, "product_id": product_id,
            "granule_id": granule_id, "time_start": tile_metadata.sensing_time,
            "incidence_azimuth": tile_metadata.incidence_azimuth_b8,
            "incidence_zenith": tile_metadata.incidence_zenith_b8,
        }
        object_rows = [dict(record, ee_granule=ee_granule)
                       for record in objects.rows()]
        return granule_row, object_rows

    granule_rows: list[dict] = []
    object_rows: list[dict] = []
    with ThreadPoolExecutor(workers) as pool:
        for granule_row, rows in pool.map(resolve_one, ee_to_product_id):
            granule_rows.append(granule_row)
            object_rows.extend(rows)
    granules = pd.DataFrame.from_records(granule_rows, columns=GRANULE_COLUMNS)
    granules["time_start"] = pd.to_datetime(granules["time_start"], utc=True)
    return granules, pd.DataFrame.from_records(object_rows,
                                                columns=OBJECT_COLUMNS)


# ------------------------------------------------------------- run planning

def config_record(config: InferenceConfig) -> dict:
    record = asdict(config)
    record["cache_dir"] = str(config.cache_dir)
    record["output_dir"] = (str(config.output_dir)
                            if config.output_dir is not None else None)
    record["years"] = list(config.years)
    return record


def config_from_record(record: dict, cache_dir: Path | None = None) -> InferenceConfig:
    values = dict(record)
    values["years"] = tuple(values["years"])
    values["cache_dir"] = Path(cache_dir or values["cache_dir"])
    values["output_dir"] = (Path(values["output_dir"])
                            if values.get("output_dir") else None)
    return InferenceConfig(**values)


def resolve_checkpoint(bucket, config: InferenceConfig) -> dict:
    """Pin the run to one checkpoint object: URI + sha256 + local copy.

    A run name resolves best.pt (the metric-selected checkpoint training
    maintains) over final.pt over the rolling checkpoint. The resolved URI
    and checksum are frozen in run.json, so a later best.pt update can never
    silently change an existing inference run; pass ``checkpoint_uri`` (for
    example an immutable ``checkpoints/step_*.pt`` snapshot) to pin a
    specific object up front.
    """
    if config.checkpoint_uri:
        uri = config.checkpoint_uri
        if not uri.startswith(f"gs://{BUCKET}/"):
            raise ValueError(f"checkpoint_uri must live in gs://{BUCKET}/: {uri}")
        blob_name = uri.removeprefix(f"gs://{BUCKET}/")
    else:
        candidates = [f"{MODELS_PREFIX}/{config.checkpoint_run}/{name}"
                      for name in ("best.pt", "final.pt", "checkpoint.pt")]
        blob_name = next((name for name in candidates
                          if bucket.blob(name).exists()), candidates[-1])
        uri = f"gs://{BUCKET}/{blob_name}"
    blob = bucket.blob(blob_name)
    if not blob.exists():
        raise FileNotFoundError(f"checkpoint not found: {uri}")
    local = Path(config.cache_dir) / "inference" / config.run_name / "checkpoint.pt"
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        temporary = local.with_name(local.name + ".part")
        blob.download_to_filename(temporary)
        temporary.replace(local)
        print("downloaded checkpoint:", uri)
    digest = hashlib.sha256(local.read_bytes()).hexdigest()
    return {"uri": uri, "sha256": digest, "local_path": str(local)}


def shard_artifact_blob(run_name: str, shard_name: str, artifact: str) -> str:
    return f"{shard_manifest_prefix(run_name, shard_name)}/{artifact}.parquet"


def shard_is_planned(bucket, run_name: str, shard_name: str) -> bool:
    return all(bucket.blob(shard_artifact_blob(run_name, shard_name, artifact))
               .exists() for artifact in SHARD_ARTIFACTS)


def plan_shard(bucket, shard: Shard, blocks: list[Block],
               granules: pd.DataFrame, tile_footprints: dict,
               config: InferenceConfig, workers: int = 32) -> dict:
    """Screen, select and resolve one shard; write its four frozen artifacts.
    Already-planned shards are left untouched — manifests are immutable."""
    if shard_is_planned(bucket, config.run_name, shard.name):
        print(f"shard {shard.name}: already planned, skipping")
        return {"shard": shard.name, "skipped": True}

    anchors = [pd.Timestamp(date, tz="UTC") for date in config.anchor_dates.values()]
    window = pd.Timedelta(days=config.half_window_days)
    datatakes = candidate_datatakes(
        granules, tile_footprints, shard,
        min(anchors) - window, max(anchors) + window)
    started = time.time()
    screen = screen_shard(shard, blocks, datatakes, config, workers)
    frames = select_shard_frames(blocks, screen, config)

    product_ids = granules.set_index("granule")["product_id"]
    ee_to_product_id = {
        granule: product_ids.at[granule]
        for row in frames.itertuples()
        for granule in row.ee_granules.split(",")
    }
    granule_records, objects = resolve_granules_and_objects(ee_to_product_id)

    artifacts = {"screen": screen, "frames": frames,
                 "granules": granule_records, "objects": objects}
    for artifact, table in artifacts.items():
        gcs.write_parquet(
            bucket, table,
            shard_artifact_blob(config.run_name, shard.name, artifact))
    summary = {
        "shard": shard.name, "blocks": len(blocks),
        "datatakes_screened": len(datatakes),
        "accepted": int((screen.status == "accepted").sum()),
        "frames": len(frames), "granules": len(granule_records),
        "seconds": round(time.time() - started, 1),
    }
    empty = {(block.name, year) for block in blocks for year in config.years} \
        - set(map(tuple, frames[["block", "year"]].drop_duplicates().values))
    if empty:
        summary["stacks_without_frames"] = len(empty)
    print(f"shard {shard.name}: {summary}")
    return summary


def plan_run(config: InferenceConfig, blocks: list[Block], *,
             source_description: str, workers: int = 32) -> None:
    """Freeze the whole run: run.json, block table, per-shard manifests.

    Requires :func:`ssd_rs.ee_setup.init` first. Planning is resumable —
    finished shards are skipped — but a run.json whose configuration differs
    from the current one is a hard failure: a frozen run is immutable, use a
    new run name instead.
    """
    from ..s2_export import build_granule_index
    from ..training.loop import environment_record
    from ..training.sampling import load_incidence

    bucket = ee_setup.bucket
    assert bucket is not None, "call ee_setup.init() first"
    if not blocks:
        raise ValueError("no blocks to plan")

    checkpoint = resolve_checkpoint(bucket, config)
    _, incidence_fallback = load_incidence(bucket, config.zone)
    manifest = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "inference_config": config_record(config),
        "checkpoint": {key: value for key, value in checkpoint.items()
                       if key != "local_path"},
        "collections": {"spectral": S2_COLLECTION, "cloud_score": CS_PLUS_COLLECTION},
        "incidence_fallback": list(incidence_fallback),
        "blocks_source": source_description,
        "environment": environment_record(),
    }
    manifest_blob = bucket.blob(run_manifest_blob(config.run_name))
    if manifest_blob.exists():
        existing = json.loads(manifest_blob.download_as_bytes())
        frozen = dict(existing["inference_config"],
                      cache_dir=manifest["inference_config"]["cache_dir"],
                      output_dir=manifest["inference_config"]["output_dir"])
        if frozen != manifest["inference_config"] \
                or existing["checkpoint"] != manifest["checkpoint"]:
            raise ValueError(
                f"run {config.run_name!r} already exists with a different "
                "configuration or checkpoint — inference runs are immutable; "
                "choose a new run name")
        print(f"resuming plan for existing run {config.run_name!r}")
    else:
        manifest_blob.upload_from_string(
            json.dumps(manifest, indent=2, sort_keys=True, default=str))
        print("saved run manifest:", run_manifest_blob(config.run_name))

    by_shard = group_by_shard(blocks, config)
    block_table = pd.DataFrame.from_records([
        {"block": block.name, "minx": block.minx, "miny": block.miny,
         "zone": block.zone, "shard": shard.name}
        for shard, members in sorted(by_shard.items(), key=lambda kv: kv[0].name)
        for block in members
    ])
    gcs.write_parquet(bucket, block_table,
                      f"{inference_prefix(config.run_name)}/blocks.parquet")
    print(f"planning {len(blocks)} blocks in {len(by_shard)} shards "
          f"({source_description})")

    # The archive's cached granule index, built on demand for a new zone
    # (a metadata-only Earth Engine pass).
    granules, tile_footprints = build_granule_index(config.zone)
    for shard, members in sorted(by_shard.items(), key=lambda kv: kv[0].name):
        plan_shard(bucket, shard, members, granules, tile_footprints,
                   config, workers)
    print("plan complete")


def load_run(bucket, run_name: str,
             cache_dir: Path | None = None) -> tuple[InferenceConfig, dict]:
    """Rebuild the frozen configuration + manifest for workers and tools."""
    blob = bucket.blob(run_manifest_blob(run_name))
    if not blob.exists():
        raise FileNotFoundError(f"no inference run named {run_name!r}")
    manifest = json.loads(blob.download_as_bytes())
    if manifest.get("format_version") != MANIFEST_FORMAT_VERSION:
        raise ValueError(f"unsupported inference manifest version for {run_name!r}")
    config = config_from_record(manifest["inference_config"], cache_dir)
    return config, manifest


def load_shard_manifests(bucket, config: InferenceConfig,
                         shard_name: str) -> dict[str, pd.DataFrame]:
    tables = {}
    for artifact in SHARD_ARTIFACTS:
        table = gcs.read_parquet(
            bucket, shard_artifact_blob(config.run_name, shard_name, artifact))
        if table is None:
            raise FileNotFoundError(
                f"shard {shard_name} of run {config.run_name!r} is not planned "
                f"(missing {artifact}.parquet)")
        tables[artifact] = table
    return tables


def planned_shards(bucket, config: InferenceConfig) -> pd.DataFrame:
    """The run's block table (block -> shard assignment)."""
    table = gcs.read_parquet(
        bucket, f"{inference_prefix(config.run_name)}/blocks.parquet")
    if table is None:
        raise FileNotFoundError(f"run {config.run_name!r} has no blocks.parquet")
    return table
