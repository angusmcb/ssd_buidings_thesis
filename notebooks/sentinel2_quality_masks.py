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
# # Sentinel-2 SCL quality masks
#
# This notebook discovers Sentinel-2 L2A scenes in Microsoft Planetary Computer, freezes one Azure COG product per acquisition, maintains a stable capture inventory, and writes per-MGRS-tile quality grids back to 2015. A `bad_pct_1km` value is the percentage of valid native SCL samples belonging to classes 3, 8, 9, or 10 (cloud shadow, medium/high-probability cloud, or cirrus). `255` means that the selected MPC product had incomplete SCL coverage for that cell.

# %% [markdown]
# ## Environment
#
# Run this from the repository environment (for example, `uv run jupyter lab`). The project declares the required packages: `pystac-client`, `rasterio`, `pandas`, `pyarrow`, and `zarr`. MPC catalogue access is public; short-lived Azure read signatures are minted at runtime and are never saved in the inventory. No Earth Engine credentials are needed.

# %%
from __future__ import annotations

import csv
import hashlib
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import requests
import rioxarray  # noqa: F401  # registers the .rio accessor on xarray objects
import xarray as xr
import zarr
from huggingface_hub import HfFileSystem
from pystac import Item
from pystac_client import Client
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm
from urllib3.util.retry import Retry

BUCKET_ID = os.environ.get("SSD_RS_HF_BUCKET", "angusmcb/ssd_rs")

# Useful while iterating on the notebook.
pd.set_option("display.max_columns", None)

# %% [markdown]
# ## Self-contained Microsoft Planetary Computer helpers
#
# These definitions intentionally live in the notebook so a run does not clone or import the `ssd_rs` package. Product ranking and capture keys remain identical to the package implementation used to create the existing inventory.

# %%
MPC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
MPC_SAS_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token"
MPC_COLLECTION = "sentinel-2-l2a"

_PRODUCT_PATTERN = re.compile(
    r"^(?P<platform>S2[ABC])_MSIL2A_"
    r"(?P<sensing>\d{8}T\d{6})_N(?P<baseline>\d{4})_"
    r"(?P<orbit>R\d{3})_T(?P<tile>\d{2}[A-Z]{3})_"
    r"(?P<created>\d{8}T\d{6})(?:\.SAFE)?$"
)


@dataclass(frozen=True, order=True)
class CaptureKey:
    platform: str
    sensing: str
    orbit: str
    mgrs_tile: str


@dataclass(frozen=True)
class ProductIdentity:
    key: CaptureKey
    processing_baseline: int
    created: str


@dataclass(frozen=True)
class GroupWindow:
    """A fixed square inference core and its symmetric 10 m context halo."""

    mgrs_tile: str
    group_row: int
    group_column: int
    core_minx: int
    core_miny: int
    core_size_m: int = 4_000
    halo_m: int = 560

    @property
    def core_bounds(self) -> tuple[int, int, int, int]:
        return (
            self.core_minx,
            self.core_miny,
            self.core_minx + self.core_size_m,
            self.core_miny + self.core_size_m,
        )


def parse_product_identity(product_uri: str) -> ProductIdentity:
    """Parse the stable acquisition key and reprocessing rank from a product URI."""
    match = _PRODUCT_PATTERN.match(str(product_uri))
    if match is None:
        raise ValueError(f"Unrecognised Sentinel-2 L2A product URI: {product_uri}")
    fields = match.groupdict()
    return ProductIdentity(
        key=CaptureKey(
            platform=fields["platform"],
            sensing=fields["sensing"],
            orbit=fields["orbit"],
            mgrs_tile=fields["tile"],
        ),
        processing_baseline=int(fields["baseline"]),
        created=fields["created"],
    )


def item_product_identity(item: Item) -> ProductIdentity:
    product_uri = item.properties.get("s2:product_uri")
    if not product_uri:
        raise ValueError(f"MPC item {item.id} has no s2:product_uri")
    return parse_product_identity(str(product_uri))


def preferred_items(items: Iterable[Item]) -> dict[CaptureKey, Item]:
    """Choose the highest baseline, then newest product, for each acquisition."""
    selected: dict[CaptureKey, tuple[tuple[int, str, str], Item]] = {}
    for item in items:
        identity = item_product_identity(item)
        rank = (identity.processing_baseline, identity.created, item.id)
        current = selected.get(identity.key)
        if current is None or rank > current[0]:
            selected[identity.key] = (rank, item)
    return {key: ranked_item[1] for key, ranked_item in selected.items()}


class PlanetaryComputerL2A:
    """Small client for catalogue discovery and short-lived Azure asset signing."""

    def __init__(self, session: requests.Session | None = None):
        self.session = session or requests.Session()
        self.catalog = Client.open(MPC_STAC_URL)
        self._sas_token: str | None = None
        self._sas_expiry: pd.Timestamp | None = None
        self._sas_lock = threading.Lock()

    def search_tile(self, mgrs_tile: str, start: str, end: str) -> list[Item]:
        search = self.catalog.search(
            collections=[MPC_COLLECTION],
            datetime=f"{start}/{end}",
            query={"s2:mgrs_tile": {"eq": mgrs_tile}},
        )
        return list(search.items())

    def sas_token(self, *, refresh: bool = False) -> str:
        with self._sas_lock:
            expires_soon = (
                self._sas_expiry is not None
                and self._sas_expiry
                <= pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=5)
            )
            if self._sas_token is None or refresh or expires_soon:
                response = self.session.get(
                    f"{MPC_SAS_URL}/{MPC_COLLECTION}", timeout=30
                )
                response.raise_for_status()
                payload = response.json()
                self._sas_token = str(payload["token"])
                self._sas_expiry = pd.Timestamp(payload["msft:expiry"])
            return self._sas_token

    def signed_href(self, href: str) -> str:
        parts = urlsplit(href)
        query = "&".join(value for value in (parts.query, self.sas_token()) if value)
        return urlunsplit((parts.scheme, parts.netloc, parts.path, query, parts.fragment))

    def signed_asset_href(self, item: Item, asset_name: str) -> str:
        if asset_name not in item.assets:
            raise KeyError(f"MPC item {item.id} has no asset {asset_name!r}")
        return self.signed_href(item.assets[asset_name].href)


def group_windows_from_quality_grid(
    mgrs_tile: str,
    x: np.ndarray,
    y: np.ndarray,
    *,
    group_size_km: int = 4,
    extra_pixels_per_km: int = 28,
) -> list[GroupWindow]:
    """Build row-major fixed groups from a 1 km centre-coordinate grid."""
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("x and y must be equal-length one-dimensional coordinates")
    if len(x) % group_size_km:
        raise ValueError(f"{len(x)} cells cannot be divided into {group_size_km} km groups")
    if not np.all(np.diff(x) == 1_000) or not np.all(np.diff(y) == -1_000):
        raise ValueError("quality coordinates must be 1 km centres ordered x east, y south")
    total_extra_pixels = group_size_km * extra_pixels_per_km
    if total_extra_pixels % 2:
        raise ValueError("total extra pixels must split evenly across both sides")
    halo_m = total_extra_pixels // 2 * 10
    tile_minx = int(x[0] - 500)
    tile_maxy = int(y[0] + 500)
    groups_per_side = len(x) // group_size_km
    core_size_m = group_size_km * 1_000
    return [
        GroupWindow(
            mgrs_tile=mgrs_tile,
            group_row=row,
            group_column=column,
            core_minx=tile_minx + column * core_size_m,
            core_miny=tile_maxy - (row + 1) * core_size_m,
            core_size_m=core_size_m,
            halo_m=halo_m,
        )
        for row in range(groups_per_side)
        for column in range(groups_per_side)
    ]


def aggregate_quality_groups(
    values: np.ndarray,
    *,
    group_size_km: int = 4,
    missing_quality: int = 255,
) -> np.ndarray:
    """Return the worst constituent 1 km quality for each fixed spatial group."""
    values = np.asarray(values)
    if values.ndim != 3 or values.shape[1] != values.shape[2]:
        raise ValueError("quality must have shape (time, y, x) on a square grid")
    side = values.shape[1]
    if side % group_size_km:
        raise ValueError(f"{side} cells cannot be divided into {group_size_km} km groups")
    groups = side // group_size_km
    blocks = values.reshape(
        values.shape[0], groups, group_size_km, groups, group_size_km
    ).transpose(0, 1, 3, 2, 4)
    missing = np.any(blocks == missing_quality, axis=(3, 4))
    worst = np.max(blocks, axis=(3, 4)).astype(np.uint8)
    worst[missing] = np.uint8(missing_quality)
    return worst


def select_recent_group_captures(
    quality: np.ndarray,
    times: Iterable[pd.Timestamp],
    *,
    captures_per_group: int,
    max_bad_percent: int,
    missing_quality: int = 255,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the newest acceptable observations and achieved depth per group."""
    quality = np.asarray(quality)
    time_index = pd.DatetimeIndex(pd.to_datetime(list(times)))
    if quality.shape[0] != len(time_index):
        raise ValueError("quality time axis and times have different lengths")
    order = np.argsort(time_index.values)[::-1]
    selected = np.full((*quality.shape[1:], captures_per_group), -1, dtype=np.int32)
    depth = np.zeros(quality.shape[1:], dtype=np.uint16)
    for index in order:
        values = quality[index]
        accepted = (
            (values != missing_quality)
            & (values <= max_bad_percent)
            & (depth < captures_per_group)
        )
        if accepted.any():
            rows, columns = np.nonzero(accepted)
            selected[rows, columns, depth[rows, columns]] = index
            depth[rows, columns] += 1
        if np.all(depth == captures_per_group):
            break
    return selected, depth

# %%
# --- Edit these values for a run ------------------------------------------------
MGRS_TILE_CONFIG_URI = f"hf://buckets/{BUCKET_ID}/config/s2_tiles_of_interest.csv"


def load_mgrs_tiles(config_uri: str) -> list[str]:
    """Download and validate the authoritative MGRS tile list from HF storage."""
    filesystem = HfFileSystem(token=True)
    with filesystem.open(config_uri, "r", encoding="utf-8", newline="") as config_file:
        reader = csv.DictReader(config_file)
        if reader.fieldnames != ["s2_tile"]:
            raise ValueError(
                f"{config_uri} has columns {reader.fieldnames}; expected ['s2_tile']"
            )
        tiles = [str(row["s2_tile"]).strip() for row in reader]
    invalid = [tile for tile in tiles if not re.fullmatch(r"\d{2}[A-Z]{3}", tile)]
    if invalid:
        raise ValueError(f"{config_uri} contains invalid MGRS tiles: {invalid[:10]}")
    if len(tiles) != len(set(tiles)):
        raise ValueError(f"{config_uri} contains duplicate MGRS tiles")
    if not tiles:
        raise ValueError(f"{config_uri} contains no MGRS tiles")
    return tiles


MGRS_TILES = load_mgrs_tiles(MGRS_TILE_CONFIG_URI)
print(f"Loaded {len(MGRS_TILES):,} MGRS tiles from {MGRS_TILE_CONFIG_URI}")
# MGRS_TILES = ["36NYN", "36NZM"]
START_DATE = "2015-07-01"  # Sentinel-2A mission start; inclusive
END_DATE = "2026"  # inclusive; pystac-client passes this STAC interval through

# Keep durable outputs outside notebooks/. Change these paths if a shared data volume is used.
# OUTPUT_DIRECTORY = Path("../data/inventories/sentinel2_quality")
OUTPUT_DIRECTORY = Path("data/inventories/sentinel2_quality_mpc")

CAPTURES_PATH = OUTPUT_DIRECTORY / "captures.parquet"
DISCOVERY_STATE_PATH = OUTPUT_DIRECTORY / "catalog_queries.parquet"
ZARR_PATH = OUTPUT_DIRECTORY / "quality.zarr"

COLLECTION = MPC_COLLECTION
SOURCE_CATALOG = "microsoft-planetary-computer"
QUALITY_PRODUCER_VERSION = "mpc-scl-bad-pct-1km-v1"
# Later runs retain historical coverage and refresh only this recent overlap.
# Increase the lookback (or force a full refresh) to search for older backfills.
CATALOG_REFRESH_LOOKBACK_DAYS = 45
CATALOG_REFRESH_TTL_HOURS = 12
FORCE_FULL_CATALOG_REFRESH = False

SAMPLES_PER_1KM_CELL = 50  # native 20 m SCL pixels per 1 km cell
# Each SCL scene is decoded into several temporary arrays. Keep this low
# on notebook kernels; raise only after measuring available RAM.
MAX_CONCURRENT_COG_READS = max(1, int(os.environ.get("SSD_RS_MAX_CONCURRENT_COG_READS", "2")))
MISSING = np.uint8(255)
OBSCURED_SCL_CLASSES = np.array([3, 8, 9, 10], dtype=np.uint8)

OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

# %%
METADATA_COLUMNS = [
    "source_catalog",
    "mpc_item_id",
    "capture_key",
    "mgrs_tile",
    "datetime",
    "platform",
    "scl_href",  # unsigned; a fresh SAS token is added only when reading
    "s2:product_uri",
    "s2:processing_baseline",
    "product_created",
    "s2:datatake_id",
    "s2:datastrip_id",
    "s2:product_type",
    "s2:sequence",
    "s2:reflectance_conversion_factor",
    "view:azimuth",
    "view:incidence_angle",
    "view:sun_azimuth",
    "view:sun_elevation",
    "eo:cloud_cover",
    "s2:nodata_pixel_percentage",
    "s2:cloud_shadow_percentage",
    "s2:medium_proba_clouds_percentage",
    "s2:high_proba_clouds_percentage",
    "s2:thin_cirrus_percentage",
]
DISCOVERY_STATE_COLUMNS = [
    "collection",
    "mgrs_tile",
    "start",
    "end",
    "item_count",
    "completed_at",
]


def naive_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_convert(None) if timestamp.tzinfo is not None else timestamp


def item_record(item: Item) -> dict:
    """Extract a frozen MPC product record without persisting its SAS token."""
    properties = item.properties
    identity = item_product_identity(item)
    timestamp = naive_timestamp(pd.Timestamp(item.datetime).floor("ms"))
    record = {
        "source_catalog": SOURCE_CATALOG,
        "mpc_item_id": item.id,
        "capture_key": "|".join(
            (
                identity.key.platform,
                identity.key.sensing,
                identity.key.orbit,
                identity.key.mgrs_tile,
            )
        ),
        "mgrs_tile": identity.key.mgrs_tile,
        "datetime": timestamp,
        "platform": properties.get("platform"),
        "scl_href": item.assets["SCL"].href,
        "s2:product_uri": properties.get("s2:product_uri"),
        "s2:processing_baseline": identity.processing_baseline / 100,
        "product_created": pd.Timestamp(identity.created),
    }
    for column in METADATA_COLUMNS:
        if column not in record:
            record[column] = properties.get(column)
    return record


def read_parquet_or_empty(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns)
    return pd.read_parquet(path).reindex(columns=columns)


def write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary_path, index=False)
    temporary_path.replace(path)


def merge_capture_records(existing: pd.DataFrame, discovered: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([existing, discovered], ignore_index=True)
    combined = combined.drop_duplicates("capture_key", keep="last")
    return (
        combined.loc[:, METADATA_COLUMNS]
        .sort_values(["mgrs_tile", "datetime", "mpc_item_id"], kind="stable")
        .reset_index(drop=True)
    )


def capture_scope(
    captures: pd.DataFrame, mgrs_tiles: Iterable[str], start: str, end: str
) -> pd.DataFrame:
    start_time, end_time = inclusive_interval_bounds(start, end)
    timestamps = pd.to_datetime(captures["datetime"])
    selected = captures.loc[
        captures["mgrs_tile"].isin(set(mgrs_tiles))
        & timestamps.between(start_time, end_time, inclusive="both")
    ]
    return selected.sort_values(["mgrs_tile", "datetime", "mpc_item_id"]).reset_index(drop=True)


def inclusive_interval_bounds(start: str, end: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Interpret year/month/date endpoints as inclusive periods for local filtering."""
    start_time = naive_timestamp(start)
    end_time = naive_timestamp(end)
    if isinstance(end, str):
        text = end.strip()
        if len(text) == 4 and text.isdigit():
            end_time = pd.Period(text, freq="Y").end_time
        elif len(text) == 7 and text[4] == "-":
            end_time = pd.Period(text, freq="M").end_time
        elif len(text) == 10 and text.count("-") == 2:
            end_time += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    return start_time, end_time


def query_state_row(
    state: pd.DataFrame, collection: str, mgrs_tile: str, start: str, end: str
) -> pd.Series | None:
    match = state.loc[
        (state["collection"] == collection)
        & (state["mgrs_tile"] == mgrs_tile)
        & (state["start"] == start)
        & (state["end"] == end)
    ]
    return None if match.empty else match.iloc[-1]


def query_is_fresh_and_complete(
    state: pd.DataFrame,
    captures: pd.DataFrame,
    collection: str,
    mgrs_tile: str,
    start: str,
    end: str,
) -> bool:
    row = query_state_row(state, collection, mgrs_tile, start, end)
    if row is None:
        return False
    age = pd.Timestamp.now(tz="UTC").tz_convert(None) - pd.Timestamp(row["completed_at"])
    saved = capture_scope(captures, [mgrs_tile], start, end)
    return (
        age <= pd.Timedelta(hours=CATALOG_REFRESH_TTL_HOURS)
        and len(saved) == int(row["item_count"])
        and saved["scl_href"].notna().all()
    )


def discovery_start(
    state: pd.DataFrame,
    saved_tile: pd.DataFrame,
    mgrs_tile: str,
    requested_start: str,
) -> str:
    """Use the full interval initially, then a recent overlap for updates."""
    if FORCE_FULL_CATALOG_REFRESH or saved_tile.empty:
        return requested_start
    tile_state = state.loc[(state["collection"] == COLLECTION) & (state["mgrs_tile"] == mgrs_tile)]
    requested_start_time = inclusive_interval_bounds(requested_start, requested_start)[0]
    covered_from = [
        inclusive_interval_bounds(str(value), str(value))[0]
        for value in tile_state["start"].dropna()
    ]
    if not covered_from or min(covered_from) > requested_start_time:
        return requested_start
    latest = pd.to_datetime(saved_tile["datetime"]).max()
    overlap_start = max(
        requested_start_time,
        latest - pd.Timedelta(days=CATALOG_REFRESH_LOOKBACK_DAYS),
    )
    return overlap_start.isoformat()


def replace_capture_scope(
    captures: pd.DataFrame,
    discovered: pd.DataFrame,
    mgrs_tile: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Replace a refreshed interval so withdrawn catalogue items are not retained."""
    start_time, end_time = inclusive_interval_bounds(start, end)
    timestamps = pd.to_datetime(captures["datetime"])
    in_scope = (captures["mgrs_tile"] == mgrs_tile) & timestamps.between(
        start_time, end_time, inclusive="both"
    )
    return merge_capture_records(captures.loc[~in_scope], discovered)


def discover_captures(
    mgrs_tiles: Iterable[str], start: str, end: str, captures_path: Path, state_path: Path
) -> pd.DataFrame:
    """Checkpoint compact records and refresh only a recent overlap on later runs."""
    captures = read_parquet_or_empty(captures_path, METADATA_COLUMNS)
    state = read_parquet_or_empty(state_path, DISCOVERY_STATE_COLUMNS)
    mpc = PlanetaryComputerL2A()
    unique_tiles = list(dict.fromkeys(mgrs_tiles))

    for mgrs_tile in unique_tiles:
        saved_tile = capture_scope(captures, [mgrs_tile], start, end)
        query_start = discovery_start(state, saved_tile, mgrs_tile, start)
        if query_is_fresh_and_complete(state, captures, COLLECTION, mgrs_tile, query_start, end):
            count = len(capture_scope(captures, [mgrs_tile], query_start, end))
            print(f"{mgrs_tile}: recent {count:,}-capture query is fresh; skipping STAC")
            continue

        items = mpc.search_tile(mgrs_tile, query_start, end)
        selected_items = preferred_items(items)
        records = [item_record(item) for item in selected_items.values()]
        discovered = pd.DataFrame.from_records(records, columns=METADATA_COLUMNS)
        captures = replace_capture_scope(captures, discovered, mgrs_tile, query_start, end)
        write_parquet_atomic(captures, captures_path)

        completed = pd.DataFrame.from_records(
            [
                {
                    "collection": COLLECTION,
                    "mgrs_tile": mgrs_tile,
                    "start": query_start,
                    "end": end,
                    "item_count": len(discovered),
                    "completed_at": pd.Timestamp.now(tz="UTC").tz_convert(None),
                }
            ],
            columns=DISCOVERY_STATE_COLUMNS,
        )
        state = pd.concat([state, completed], ignore_index=True)
        state = state.drop_duplicates(["collection", "mgrs_tile", "start", "end"], keep="last")
        write_parquet_atomic(state, state_path)
        print(
            f"{mgrs_tile}: refreshed {len(discovered):,} acquisitions from {query_start} "
            f"({len(items) - len(discovered):,} superseded product(s) discarded)"
        )
        del items, selected_items, records, discovered, saved_tile

    return (
        captures.loc[captures["mgrs_tile"].isin(unique_tiles)]
        .sort_values(["mgrs_tile", "datetime", "mpc_item_id"])
        .reset_index(drop=True)
    )


# %%
captures = discover_captures(MGRS_TILES, START_DATE, END_DATE, CAPTURES_PATH, DISCOVERY_STATE_PATH)
print(f"{len(captures):,} captures selected from {CAPTURES_PATH}")
captures.head()


# %%
# Restart here after running imports, configuration, and the discovery-function cell.
# Skip the call to discover_captures when resuming only the COG downloads.
def load_capture_inventory(path: Path) -> pd.DataFrame:
    stored = pd.read_parquet(path)
    missing_columns = set(METADATA_COLUMNS) - set(stored.columns)
    if missing_columns:
        raise RuntimeError(f"{path} lacks restart fields {sorted(missing_columns)}")
    captures = (
        stored.loc[stored["mgrs_tile"].isin(set(MGRS_TILES))]
        .sort_values(["mgrs_tile", "datetime", "mpc_item_id"])
        .reset_index(drop=True)
    )
    if captures.empty:
        raise RuntimeError(f"{path} has no captures for the configured tiles and dates")
    if captures["scl_href"].isna().any():
        raise RuntimeError(
            f"{path} contains captures without SCL URLs; run discover_captures to refresh them"
        )
    return captures


captures = load_capture_inventory(CAPTURES_PATH)
print(f"Loaded {len(captures):,} compact captures from {CAPTURES_PATH}; no STAC query was made")


# %% [markdown]
# ## COG reading and aggregation
#
# Each Sentinel-2 granule is about 109.8 km wide, including overlap margins. The quality function signs and downloads the selected Azure SCL COG in one request, then crops its fully contained, UTM-aligned 100 × 100 km square and reads native 20 m classes locally. This avoids several latency-sensitive range requests. The resulting 100 × 100 cells each contain 50 × 50 SCL samples and represent one square kilometre of the MGRS tile. Partial swaths remain explicit as `255`.

# %%
def retrying_session() -> requests.Session:
    """Build a Session that retries transient catalogue, SAS, and COG failures."""
    retry = Retry(
        total=6,
        connect=6,
        read=6,
        status=6,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry, pool_connections=1, pool_maxsize=1)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


MPC_ASSETS = PlanetaryComputerL2A(session=retrying_session())
# Mint once before starting worker threads. The same retry policy applies when
# the shared token is refreshed during a long run.
MPC_ASSETS.sas_token()
_DOWNLOAD_THREAD_LOCAL = threading.local()


def download_session() -> requests.Session:
    """Return one retrying Session per worker thread."""
    session = getattr(_DOWNLOAD_THREAD_LOCAL, "session", None)
    if session is None:
        session = retrying_session()
        _DOWNLOAD_THREAD_LOCAL.session = session
    return session


def mgrs_projected_crs(mgrs_tile: str) -> rasterio.crs.CRS:
    """Return the standard UTM CRS encoded by a five-character MGRS tile."""
    if len(mgrs_tile) != 5 or not mgrs_tile[:2].isdigit():
        raise ValueError(f"Invalid MGRS tile: {mgrs_tile!r}")
    zone = int(mgrs_tile[:2])
    latitude_band = mgrs_tile[2].upper()
    if not 1 <= zone <= 60 or latitude_band not in "CDEFGHJKLMNPQRSTUVWX":
        raise ValueError(f"Invalid MGRS tile: {mgrs_tile!r}")
    epsg = (32600 if latitude_band >= "N" else 32700) + zone
    return rasterio.crs.CRS.from_epsg(epsg)


def quality_grid_1km(scl_href: str, mgrs_tile: str) -> xr.DataArray:
    """Return cloud-obscured percentages for the MGRS tile's 100 × 100 km square."""
    grid_size_metres = 100_000
    url = MPC_ASSETS.signed_href(scl_href)
    # Stream the COG to disk. Keeping response.content and a MemoryFile here
    # briefly doubled the peak memory for every concurrent worker.
    with tempfile.NamedTemporaryFile(suffix=".tif") as temporary_file:
        with download_session().get(url, timeout=(15, 180), stream=True) as response:
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    temporary_file.write(chunk)
        temporary_file.flush()
        with rasterio.open(temporary_file.name) as dataset:
            minx = ceil(dataset.bounds.left / grid_size_metres) * grid_size_metres
            maxx = floor(dataset.bounds.right / grid_size_metres) * grid_size_metres
            miny = ceil(dataset.bounds.bottom / grid_size_metres) * grid_size_metres
            maxy = floor(dataset.bounds.top / grid_size_metres) * grid_size_metres
            if maxx - minx != grid_size_metres or maxy - miny != grid_size_metres:
                raise ValueError(
                    f"SCL extent has no contained 100 km MGRS square: {dataset.bounds}"
                )
            window = from_bounds(minx, miny, maxx, maxy, transform=dataset.transform)
            scl = dataset.read(1, window=window.round_offsets().round_lengths(), masked=True)
            expected_crs = mgrs_projected_crs(mgrs_tile)
            if dataset.crs is not None and dataset.crs != expected_crs:
                raise ValueError(
                    f"{mgrs_tile}: SCL CRS {dataset.crs} does not match {expected_crs}"
                )
            crs = dataset.crs or expected_crs
            if dataset.crs is None:
                print(f"{mgrs_tile}: SCL COG has no CRS metadata; inferred {expected_crs}")
    if scl.shape[0] != scl.shape[1] or scl.shape[0] % 100:
        raise ValueError(f"SCL window cannot be divided into 100 × 100 cells: {scl.shape}")
    samples = scl.shape[0] // 100
    values = np.asarray(scl.filled(0), dtype=np.uint8)
    source_valid = ~np.ma.getmaskarray(scl) & (values != 0)  # SCL 0 is no data
    valid = source_valid.reshape(100, samples, 100, samples).transpose(0, 2, 1, 3)
    obscured = (
        np.isin(values, OBSCURED_SCL_CLASSES)
        .reshape(100, samples, 100, samples)
        .transpose(0, 2, 1, 3)
    )
    complete = valid.all(axis=(2, 3))
    numerator = obscured.sum(axis=(2, 3))
    quality = np.full((100, 100), MISSING, dtype=np.uint8)
    # A single missing sampled pixel makes the entire 1 km cell unavailable.
    # Use nearest integer percentage rather than truncating fractional values.
    quality[complete] = np.rint(100 * numerator[complete] / samples**2).astype(np.uint8)
    x = np.arange(minx + 500, maxx, 1_000)
    y = np.arange(maxy - 500, miny, -1_000)
    result = (
        xr.DataArray(
            quality,
            name="bad_pct_1km",
            dims=("y", "x"),
            coords={"x": x, "y": y},
        )
        .rio.set_spatial_dims(x_dim="x", y_dim="y")
        .rio.write_crs(crs)
        .rio.write_transform(from_origin(minx, maxy, 1_000, 1_000))
    )
    # Do not retain the full-scene masks while the next worker starts.
    del scl, values, source_valid, valid, obscured, complete, numerator
    return result


def quality_grid_result(
    scl_href: str, mgrs_tile: str
) -> tuple[xr.DataArray | None, Exception | None]:
    """Capture an item-level failure so other concurrent downloads can finish."""
    try:
        return quality_grid_1km(scl_href, mgrs_tile), None
    except Exception as error:
        return None, error



# %%
def completed_item_ids(store_path: Path, mgrs_tile: str) -> set[str]:
    if not store_path.exists() or mgrs_tile not in zarr.open_group(str(store_path), mode="r"):
        return set()
    tile_data = xr.open_zarr(str(store_path), group=mgrs_tile, consolidated=False)
    try:
        if "mpc_item_id" not in tile_data.coords:
            return set()
        return set(map(str, tile_data.mpc_item_id.values))
    finally:
        tile_data.close()


def append_quality(
    store_path: Path,
    mgrs_tile: str,
    timestamp: pd.Timestamp,
    mpc_item_id: str,
    quality: xr.DataArray,
) -> None:
    observation = quality.expand_dims(
        time=[np.datetime64(timestamp.to_datetime64(), "ms")]
    ).to_dataset()
    observation = observation.assign_coords(mpc_item_id=("time", [mpc_item_id]))
    observation.time.encoding.update(dtype="int64", units="milliseconds since 1970-01-01 00:00:00")
    observation["bad_pct_1km"].encoding["fill_value"] = MISSING
    observation = observation.rio.set_spatial_dims(x_dim="x", y_dim="y")
    observation = observation.rio.write_crs(quality.rio.crs)
    observation = observation.rio.write_transform(quality.rio.transform())
    grid_mapping = observation["bad_pct_1km"].encoding.pop("grid_mapping")
    observation["bad_pct_1km"].attrs["grid_mapping"] = grid_mapping
    root = zarr.open_group(str(store_path), mode="a")
    if mgrs_tile in root:
        observation.to_zarr(
            str(store_path), group=mgrs_tile, mode="a", append_dim="time", consolidated=False
        )
    else:
        observation.to_zarr(str(store_path), group=mgrs_tile, mode="a", consolidated=False)


def replace_tile_directory_atomic(
    target_path: Path, temporary_path: Path, backup_path: Path
) -> None:
    """Swap one derived Zarr group, restoring the old group if the swap fails."""
    if backup_path.exists() and not target_path.exists():
        backup_path.replace(target_path)
    elif backup_path.exists():
        shutil.rmtree(backup_path)
    if not temporary_path.exists():
        raise FileNotFoundError(temporary_path)
    try:
        target_path.replace(backup_path)
        temporary_path.replace(target_path)
    except Exception:
        if not target_path.exists() and backup_path.exists():
            backup_path.replace(target_path)
        raise
    else:
        shutil.rmtree(backup_path)


def normalize_tile_time_axis(store_path: Path, mgrs_tile: str, desired_times: pd.Series) -> None:
    """Drop withdrawn captures and sort a changed tile without loading other tiles."""
    if not store_path.exists() or mgrs_tile not in zarr.open_group(str(store_path), mode="r"):
        return
    tile_data = xr.open_zarr(str(store_path), group=mgrs_tile, consolidated=False)
    try:
        current = pd.DatetimeIndex(tile_data.time.values)
        desired = pd.DatetimeIndex(pd.to_datetime(desired_times)).unique().sort_values()
        keep = current.isin(desired) & ~current.duplicated(keep="last")
        retained = current[keep].sort_values()
        if current.equals(retained):
            return
        normalized = tile_data.isel(time=np.flatnonzero(keep)).sortby("time").load()
    finally:
        tile_data.close()

    target_path = store_path / mgrs_tile
    temporary_path = store_path.parent / f".{store_path.name}.{mgrs_tile}.rebuild"
    backup_path = store_path.parent / f".{store_path.name}.{mgrs_tile}.backup"
    if temporary_path.exists():
        shutil.rmtree(temporary_path)
    normalized.to_zarr(str(temporary_path), mode="w", consolidated=False)
    replace_tile_directory_atomic(target_path, temporary_path, backup_path)
    print(f"{mgrs_tile}: rewrote tile chronologically ({len(retained):,} captures)")


def update_quality_store(captures: pd.DataFrame, store_path: Path) -> None:
    selected = captures.sort_values(["mgrs_tile", "datetime", "mpc_item_id"])
    failures: list[str] = []
    for mgrs_tile, tile_captures in selected.groupby("mgrs_tile", sort=True):
        # A Zarr time coordinate can represent only one observation per timestamp.
        tile_captures = tile_captures.drop_duplicates("datetime", keep="last")
        completed = completed_item_ids(store_path, str(mgrs_tile))
        pending = tile_captures.loc[~tile_captures.mpc_item_id.isin(completed)]
        if len(pending) == 0:
            print(f"{mgrs_tile}. All {len(tile_captures)} already stored")
        else:
            pending_rows = list(pending.itertuples(index=False))
            with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_COG_READS) as executor:
                results = executor.map(
                    quality_grid_result,
                    (row.scl_href for row in pending_rows),
                    (str(row.mgrs_tile) for row in pending_rows),
                )
                progress = tqdm(
                    zip(pending_rows, results),
                    total=len(pending_rows),
                    desc=f"{mgrs_tile} ({len(pending_rows):,}/{len(tile_captures):,} pending)",
                    unit="capture",
                )
                for row, (quality, error) in progress:
                    if error is not None:
                        failure = f"{row.mpc_item_id}: {type(error).__name__}: {error}"
                        failures.append(failure)
                        tqdm.write(f"FAILED {failure}")
                        continue
                    assert quality is not None
                    append_quality(
                        store_path,
                        str(mgrs_tile),
                        pd.Timestamp(row.datetime),
                        str(row.mpc_item_id),
                        quality,
                    )
        normalize_tile_time_axis(store_path, str(mgrs_tile), tile_captures["datetime"])
    if failures:
        preview = "\n".join(f"- {failure}" for failure in failures[:10])
        if len(failures) > 10:
            preview += f"\n- ... and {len(failures) - 10} more"
        raise RuntimeError(
            f"{len(failures)} capture(s) failed after retries. Successful captures were stored "
            f"and will be skipped when this cell is rerun:\n{preview}"
        )


update_quality_store(captures, ZARR_PATH)

# %%
tile = MGRS_TILES[0]
quality_data = xr.open_zarr(str(ZARR_PATH), group=tile, consolidated=False)
print(quality_data)
print("CRS:", quality_data.rio.crs)
print("transform:", quality_data.rio.transform())

index = -1
print("time:", quality_data.time[index].values)
print("masked 1 km cells:", int((quality_data.bad_pct_1km[index] == MISSING).sum()))
quality_data.close()

# %% [markdown]
# ## Coverage and strict-clear diagnostics
#
# This view makes catalogue gaps, partial swaths, an interrupted producer, and weak 4 km inference groups visible before publication. Red crosses and labels identify groups that cannot yet supply the requested strict-clear depth. Change `DIAGNOSTIC_TILE` to inspect another MGRS tile.

# %%
DIAGNOSTIC_TILE = "36NYM"
DIAGNOSTIC_CAPTURES = 32
DIAGNOSTIC_MAX_BAD_PERCENT = 0
DIAGNOSTIC_GROUP_KM = 4

stored_tiles = set(zarr.open_group(str(ZARR_PATH), mode="r").group_keys())
if DIAGNOSTIC_TILE not in stored_tiles:
    raise KeyError(
        f"{DIAGNOSTIC_TILE} is not stored yet; available diagnostic tiles: {sorted(stored_tiles)}"
    )

diagnostic_data = xr.open_zarr(str(ZARR_PATH), group=DIAGNOSTIC_TILE, consolidated=False)
try:
    diagnostic_times = pd.DatetimeIndex(pd.to_datetime(diagnostic_data.time.values))
    diagnostic_quality = np.asarray(diagnostic_data.bad_pct_1km.values)
    diagnostic_x = np.asarray(diagnostic_data.x.values)
    diagnostic_y = np.asarray(diagnostic_data.y.values)
finally:
    diagnostic_data.close()

tile_inventory = captures.loc[captures.mgrs_tile == DIAGNOSTIC_TILE]
inventory_times = pd.DatetimeIndex(pd.to_datetime(tile_inventory.datetime))
pending_times = inventory_times[~inventory_times.isin(diagnostic_times)]
one_km_full_coverage = np.sum(diagnostic_quality != MISSING, axis=0)
one_km_strict_clear = np.sum(diagnostic_quality <= DIAGNOSTIC_MAX_BAD_PERCENT, axis=0)
group_quality = aggregate_quality_groups(
    diagnostic_quality,
    group_size_km=DIAGNOSTIC_GROUP_KM,
    missing_quality=int(MISSING),
)
selected_indices, selected_depth = select_recent_group_captures(
    group_quality,
    diagnostic_times,
    captures_per_group=DIAGNOSTIC_CAPTURES,
    max_bad_percent=DIAGNOSTIC_MAX_BAD_PERCENT,
    missing_quality=int(MISSING),
)
group_strict_clear = np.sum(group_quality <= DIAGNOSTIC_MAX_BAD_PERCENT, axis=0)
weak_row, weak_column = np.unravel_index(np.argmin(selected_depth), selected_depth.shape)
windows = group_windows_from_quality_grid(
    DIAGNOSTIC_TILE,
    diagnostic_x,
    diagnostic_y,
    group_size_km=DIAGNOSTIC_GROUP_KM,
    extra_pixels_per_km=28,
)
weak_window = next(
    window
    for window in windows
    if (window.group_row, window.group_column) == (weak_row, weak_column)
)
weak_series = group_quality[:, weak_row, weak_column]
weak_missing = weak_series == MISSING
weak_clear = weak_series <= DIAGNOSTIC_MAX_BAD_PERCENT
weak_bad = ~(weak_missing | weak_clear)

print(
    f"{DIAGNOSTIC_TILE}: inventory {len(tile_inventory):,}, stored {len(diagnostic_times):,}, "
    f"pending {len(pending_times):,}; stored range {diagnostic_times.min()} to {diagnostic_times.max()}"
)
print(
    f"4 km groups complete at depth {DIAGNOSTIC_CAPTURES}: "
    f"{int((selected_depth == DIAGNOSTIC_CAPTURES).sum()):,}/{selected_depth.size:,}; "
    f"minimum depth {int(selected_depth.min())}"
)
print(
    f"Weakest group r{weak_row:02d}/c{weak_column:02d}: core {weak_window.core_bounds}, "
    f"{int((~weak_missing).sum())} full-coverage observations and "
    f"{int(weak_clear.sum())} strict-clear observations."
)
if len(pending_times):
    print(f"WARNING: producer is incomplete; first pending times: {list(pending_times[:5])}")

figure, axes = plt.subplots(2, 2, figsize=(16, 13), constrained_layout=True)
coverage_image = axes[0, 0].imshow(one_km_full_coverage, cmap="magma")
axes[0, 0].set_title("1 km cells: acquisitions with complete SCL coverage")
figure.colorbar(coverage_image, ax=axes[0, 0], label="capture count")
clear_image = axes[0, 1].imshow(one_km_strict_clear, cmap="viridis")
axes[0, 1].set_title("1 km cells: strict-clear acquisitions")
figure.colorbar(clear_image, ax=axes[0, 1], label="capture count")
depth_image = axes[1, 0].imshow(
    np.minimum(group_strict_clear, DIAGNOSTIC_CAPTURES),
    vmin=0,
    vmax=DIAGNOSTIC_CAPTURES,
    cmap="viridis",
    interpolation="nearest",
)
incomplete_rows, incomplete_columns = np.nonzero(selected_depth < DIAGNOSTIC_CAPTURES)
axes[1, 0].scatter(incomplete_columns, incomplete_rows, marker="x", color="red", s=35)
for row, column in zip(incomplete_rows, incomplete_columns):
    axes[1, 0].text(
        column,
        row,
        str(int(selected_depth[row, column])),
        ha="center",
        va="bottom",
        color="white",
        fontsize=7,
    )
axes[1, 0].set_title(f"4 km groups: strict-clear depth (target {DIAGNOSTIC_CAPTURES})")
axes[1, 0].set_xlabel("group column west → east")
axes[1, 0].set_ylabel("group row north → south")
figure.colorbar(depth_image, ax=axes[1, 0], label="available depth, capped at target")
axes[1, 1].scatter(
    diagnostic_times[weak_clear], weak_series[weak_clear], s=12, color="green", label="accepted"
)
axes[1, 1].scatter(
    diagnostic_times[weak_bad],
    weak_series[weak_bad],
    s=12,
    color="orange",
    label="cloud/cirrus/shadow",
)
axes[1, 1].scatter(
    diagnostic_times[weak_missing],
    np.full(weak_missing.sum(), 105),
    marker="x",
    s=18,
    color="red",
    label="incomplete SCL coverage",
)
axes[1, 1].set_ylim(-5, 110)
axes[1, 1].set_title(f"Weakest 4 km group r{weak_row:02d}/c{weak_column:02d} through time")
axes[1, 1].set_ylabel("worst constituent 1 km bad %; 105 = missing")
axes[1, 1].legend(loc="upper right")
for axis in axes.flat:
    axis.grid(False)
plt.show()

# %%
# Select one fully valid, cloud-free 1 km cell and verify its frozen MPC product.
tile = MGRS_TILES[0]
quality_data = xr.open_zarr(str(ZARR_PATH), group=tile, consolidated=False)
try:
    time_index = -1
    quality = quality_data.bad_pct_1km.isel(time=time_index)
    clear_indices = np.argwhere(np.asarray(quality.values) == 0)
    if len(clear_indices) == 0:
        raise LookupError(
            f"No cloud-free, fully valid 1 km cells at {quality_data.time[time_index].values}"
        )
    row, column = clear_indices[0]
    selected_time = pd.Timestamp(quality_data.time[time_index].values).floor("ms")
    selected_x = int(quality.x.values[column])
    selected_y = int(quality.y.values[row])
finally:
    quality_data.close()

match = captures.loc[(captures.mgrs_tile == tile) & (captures.datetime == selected_time)]
if len(match) != 1:
    raise LookupError(
        f"Expected one inventory row for {tile} at {selected_time}, found {len(match)}"
    )

item_id = str(match.iloc[0].mpc_item_id)
item = MPC_ASSETS.catalog.get_collection(COLLECTION).get_item(item_id)
if item is None:
    raise LookupError(f"STAC item not found: {item_id}")

# Download the exact 1 km red-band (B04) window at its native 10 m resolution.
with rasterio.open(MPC_ASSETS.signed_asset_href(item, "B04")) as dataset:
    cell_window = (
        from_bounds(
            selected_x - 500,
            selected_y - 500,
            selected_x + 500,
            selected_y + 500,
            transform=dataset.transform,
        )
        .round_offsets()
        .round_lengths()
    )
    red_patch = dataset.read(1, window=cell_window, masked=True)

assert red_patch.shape == (100, 100)
assert not np.ma.getmaskarray(red_patch).any()
print(
    f"Downloaded red band for {item.id}: 1 km cell at ({selected_x}, {selected_y}), "
    f"values {red_patch.min()}–{red_patch.max()}."
)

# %%
# Incrementally finalize the append-friendly source into an object-store-friendly Zarr.
# Unchanged MGRS groups are reused; only groups whose time axes changed are rebuilt.
import json

PUBLISH_DIRECTORY = OUTPUT_DIRECTORY / "huggingface-publish"
PUBLISHED_ZARR_PATH = PUBLISH_DIRECTORY / "quality.zarr"
PUBLISHED_CAPTURES_PATH = PUBLISH_DIRECTORY / CAPTURES_PATH.name
PUBLISHED_DISCOVERY_STATE_PATH = PUBLISH_DIRECTORY / DISCOVERY_STATE_PATH.name
PUBLISHED_MANIFEST_PATH = PUBLISH_DIRECTORY / "manifest.json"
TIME_CHUNK_SIZE = 128

required_source_paths = [CAPTURES_PATH, DISCOVERY_STATE_PATH, ZARR_PATH]
missing_source_paths = [path for path in required_source_paths if not path.exists()]
if missing_source_paths:
    raise FileNotFoundError(f"Cannot finalize incomplete dataset; missing: {missing_source_paths}")


def validate_quality_store_complete(captures: pd.DataFrame, store_path: Path) -> int:
    """Require an exact, chronological quality observation for every selected capture."""
    selected = captures.sort_values(["mgrs_tile", "datetime", "mpc_item_id"])
    expected_tiles = set(map(str, selected.mgrs_tile.unique()))
    stored_tiles = set(zarr.open_group(str(store_path), mode="r").group_keys())
    problems = []
    if stored_tiles != expected_tiles:
        problems.append(
            f"tile groups differ: missing={sorted(expected_tiles - stored_tiles)}, "
            f"extra={sorted(stored_tiles - expected_tiles)}"
        )
    observation_count = 0
    for mgrs_tile, tile_captures in selected.groupby("mgrs_tile", sort=True):
        tile = str(mgrs_tile)
        if tile not in stored_tiles:
            continue
        expected = tile_captures.drop_duplicates("datetime", keep="last")
        stored = xr.open_zarr(str(store_path), group=tile, consolidated=False)
        try:
            expected_times = pd.DatetimeIndex(pd.to_datetime(expected.datetime))
            stored_times = pd.DatetimeIndex(pd.to_datetime(stored.time.values))
            expected_items = np.asarray(expected.mpc_item_id, dtype=str)
            stored_items = np.asarray(stored.mpc_item_id.values, dtype=str)
            if not expected_times.equals(stored_times) or not np.array_equal(
                expected_items, stored_items
            ):
                missing_items = sorted(set(expected_items) - set(stored_items))
                extra_items = sorted(set(stored_items) - set(expected_items))
                problems.append(
                    f"{tile}: expected {len(expected_items):,}, stored {len(stored_items):,}; "
                    f"missing={missing_items[:3]}, extra={extra_items[:3]}"
                )
            observation_count += len(stored_items)
        finally:
            stored.close()
    if problems:
        raise RuntimeError(
            "Quality store is incomplete or inconsistent; rerun the producer cell first:\n- "
            + "\n- ".join(problems[:20])
        )
    return observation_count


quality_observation_count = validate_quality_store_complete(captures, ZARR_PATH)
print(f"Validated {quality_observation_count:,} inventory-matched quality observations")


def quality_arrays_equal(source: xr.Dataset, published: xr.Dataset) -> bool:
    """Compare all quality chunks while keeping peak memory bounded."""
    for start in range(0, source.sizes["time"], TIME_CHUNK_SIZE):
        stop = min(start + TIME_CHUNK_SIZE, source.sizes["time"])
        if not np.array_equal(
            source["bad_pct_1km"].isel(time=slice(start, stop)).values,
            published["bad_pct_1km"].isel(time=slice(start, stop)).values,
        ):
            return False
    return True


def publication_group_matches(tile: str) -> bool:
    if not PUBLISHED_ZARR_PATH.exists():
        return False
    published_root = zarr.open_group(str(PUBLISHED_ZARR_PATH), mode="r")
    if tile not in published_root:
        return False
    source = xr.open_zarr(str(ZARR_PATH), group=tile, consolidated=False)
    published = xr.open_zarr(str(PUBLISHED_ZARR_PATH), group=tile, consolidated=False)
    try:
        chunks = published["bad_pct_1km"].encoding.get("chunks")
        return (
            source.sizes == published.sizes
            and np.array_equal(source.time.values, published.time.values)
            and np.array_equal(source.mpc_item_id.values, published.mpc_item_id.values)
            and chunks is not None
            and chunks[0] <= TIME_CHUNK_SIZE
            and tuple(chunks[1:]) == (100, 100)
            # Unversioned groups from the first release are accepted only after the
            # full value comparison below, then stamped in place by the caller.
            and published.attrs.get("quality_producer_version")
            in (None, QUALITY_PRODUCER_VERSION)
            and quality_arrays_equal(source, published)
        )
    finally:
        source.close()
        published.close()


def rebuild_publication_group(tile: str) -> None:
    source = xr.open_zarr(str(ZARR_PATH), group=tile, consolidated=False)
    temporary_path = PUBLISH_DIRECTORY / f".quality.{tile}.rebuild"
    backup_path = PUBLISH_DIRECTORY / f".quality.{tile}.backup"
    try:
        rechunked = source.chunk({"time": TIME_CHUNK_SIZE, "y": 100, "x": 100})
        rechunked.attrs["quality_producer_version"] = QUALITY_PRODUCER_VERSION
        for variable in rechunked.variables.values():
            for key in ("chunks", "chunksizes", "preferred_chunks"):
                variable.encoding.pop(key, None)
        if temporary_path.exists():
            shutil.rmtree(temporary_path)
        rechunked.to_zarr(str(temporary_path), mode="w", consolidated=False, zarr_format=3)
    finally:
        source.close()

    target_path = PUBLISHED_ZARR_PATH / tile
    if target_path.exists():
        replace_tile_directory_atomic(target_path, temporary_path, backup_path)
    else:
        temporary_path.replace(target_path)


def source_snapshot_id(source_tiles: list[str]) -> str:
    digest = hashlib.sha256()
    digest.update(QUALITY_PRODUCER_VERSION.encode())
    for source_path in (CAPTURES_PATH, DISCOVERY_STATE_PATH):
        with source_path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
    for tile in source_tiles:
        source = xr.open_zarr(str(ZARR_PATH), group=tile, consolidated=False)
        try:
            digest.update(tile.encode())
            digest.update(np.asarray(source.time.values).astype("datetime64[ms]").tobytes())
            digest.update("\n".join(map(str, source.mpc_item_id.values)).encode())
            digest.update(str(dict(source.sizes)).encode())
        finally:
            source.close()
    published_zarr_files = sorted(
        path for path in PUBLISHED_ZARR_PATH.rglob("*") if path.is_file()
    )
    for file_path in published_zarr_files:
        digest.update(str(file_path.relative_to(PUBLISHED_ZARR_PATH)).encode())
        with file_path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


PUBLISH_DIRECTORY.mkdir(parents=True, exist_ok=True)
# Remove scratch left by the previous all-at-once finalizer, if that run was interrupted.
legacy_rechunk_work_path = PUBLISH_DIRECTORY / "quality.zarr.incomplete"
if legacy_rechunk_work_path.exists():
    shutil.rmtree(legacy_rechunk_work_path)
zarr.open_group(str(PUBLISHED_ZARR_PATH), mode="a", zarr_format=3)
source_tiles = sorted(zarr.open_group(str(ZARR_PATH), mode="r").group_keys())
published_tiles = sorted(zarr.open_group(str(PUBLISHED_ZARR_PATH), mode="r").group_keys())
for removed_tile in sorted(set(published_tiles) - set(source_tiles)):
    shutil.rmtree(PUBLISHED_ZARR_PATH / removed_tile)

rebuilt_tiles = []
content_verified_tiles = set()
for tile in tqdm(source_tiles, desc="Finalizing MGRS tiles"):
    if publication_group_matches(tile):
        published_group = zarr.open_group(str(PUBLISHED_ZARR_PATH / tile), mode="a")
        published_group.attrs["quality_producer_version"] = QUALITY_PRODUCER_VERSION
        content_verified_tiles.add(tile)
        continue
    rebuild_publication_group(tile)
    rebuilt_tiles.append(tile)
zarr.consolidate_metadata(str(PUBLISHED_ZARR_PATH), zarr_format=3)

published_tiles = sorted(zarr.open_group(str(PUBLISHED_ZARR_PATH), mode="r").group_keys())
if published_tiles != source_tiles:
    raise AssertionError("Published Zarr groups do not match the source Zarr")
for tile in tqdm(source_tiles, desc="Verifying finalized tiles"):
    source = xr.open_zarr(str(ZARR_PATH), group=tile, consolidated=False)
    published = xr.open_zarr(str(PUBLISHED_ZARR_PATH), group=tile, consolidated=False)
    try:
        if source.sizes != published.sizes:
            raise AssertionError(f"{tile}: dimension sizes differ")
        np.testing.assert_array_equal(source.time.values, published.time.values)
        np.testing.assert_array_equal(source.mpc_item_id.values, published.mpc_item_id.values)
        chunks = published["bad_pct_1km"].encoding["chunks"]
        if chunks[0] > TIME_CHUNK_SIZE or tuple(chunks[1:]) != (100, 100):
            raise AssertionError(f"{tile}: unexpected published chunks {chunks}")
        if tile not in content_verified_tiles and not quality_arrays_equal(source, published):
            raise AssertionError(f"{tile}: finalized quality values differ from source")
    finally:
        source.close()
        published.close()

shutil.copy2(CAPTURES_PATH, PUBLISHED_CAPTURES_PATH)
shutil.copy2(DISCOVERY_STATE_PATH, PUBLISHED_DISCOVERY_STATE_PATH)
snapshot_id = source_snapshot_id(source_tiles)
previous_manifest = {}
if PUBLISHED_MANIFEST_PATH.exists():
    previous_manifest = json.loads(PUBLISHED_MANIFEST_PATH.read_text(encoding="utf-8"))
configured_release = os.environ.get("SSD_RS_S2_QUALITY_RELEASE")
if configured_release:
    if "/" in configured_release or configured_release == "latest":
        raise ValueError("SSD_RS_S2_QUALITY_RELEASE must be one name and cannot be latest")
    release_name = configured_release
elif previous_manifest.get("source_snapshot_id") == snapshot_id:
    release_name = previous_manifest["release"]
else:
    release_name = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H%M%SZ")
created_at = (
    previous_manifest.get("created_at")
    if previous_manifest.get("source_snapshot_id") == snapshot_id
    else pd.Timestamp.now(tz="UTC").isoformat()
)
published_files = [
    file_path
    for file_path in PUBLISH_DIRECTORY.rglob("*")
    if file_path.is_file()
    and file_path != PUBLISHED_MANIFEST_PATH
    and not any(part.startswith(".") for part in file_path.relative_to(PUBLISH_DIRECTORY).parts)
]
manifest = {
    "format": "zarr-v3",
    "release": release_name,
    "source_snapshot_id": snapshot_id,
    "quality_producer_version": QUALITY_PRODUCER_VERSION,
    "time_chunk_size": TIME_CHUNK_SIZE,
    "mgrs_tile_count": len(source_tiles),
    "capture_count": quality_observation_count,
    "inventory_capture_count": len(captures),
    "source_catalog": SOURCE_CATALOG,
    "source_collection": COLLECTION,
    "source_item_policy": "highest processing baseline, then newest creation",
    "quality_asset": "SCL Azure COG",
    "file_count_before_manifest": len(published_files),
    "bytes_before_manifest": sum(file_path.stat().st_size for file_path in published_files),
    "created_at": created_at,
}
PUBLISHED_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(
    f"Finalized {len(source_tiles):,} tiles; rebuilt {len(rebuilt_tiles):,}. "
    f"Release {release_name} has {len(published_files) + 1:,} files."
)

# %%
# Publish an immutable dated snapshot, then update the convenient latest mirror.
# The dated upload completes first, so a failed upload never advances latest.
from huggingface_hub import create_bucket, sync_bucket

HF_BUCKET = os.environ.get("SSD_RS_HF_BUCKET", "angusmcb/ssd_rs")
HF_BASE_PREFIX = os.environ.get(
    "SSD_RS_S2_QUALITY_PREFIX", "sentinel2-quality-masks/mpc-l2a-v1"
).strip("/")

required_paths = [
    PUBLISHED_CAPTURES_PATH,
    PUBLISHED_DISCOVERY_STATE_PATH,
    PUBLISHED_ZARR_PATH,
    PUBLISHED_MANIFEST_PATH,
]
missing_paths = [path for path in required_paths if not path.exists()]
if missing_paths:
    raise FileNotFoundError(f"Cannot publish incomplete dataset; missing: {missing_paths}")

manifest = json.loads(PUBLISHED_MANIFEST_PATH.read_text(encoding="utf-8"))
release_name = manifest["release"]
file_count = 0
total_bytes = 0
for file_path in PUBLISH_DIRECTORY.rglob("*"):
    relative_parts = file_path.relative_to(PUBLISH_DIRECTORY).parts
    if file_path.is_file() and not any(part.startswith(".") for part in relative_parts):
        file_count += 1
        total_bytes += file_path.stat().st_size

release_destination = f"hf://buckets/{HF_BUCKET}/{HF_BASE_PREFIX}/{release_name}"
latest_destination = f"hf://buckets/{HF_BUCKET}/{HF_BASE_PREFIX}/latest"
print(
    f"Uploading immutable release {release_name}: {file_count:,} files "
    f"({total_bytes / 2**30:.2f} GiB) to {release_destination}"
)
create_bucket(HF_BUCKET, private=True, region="us", exist_ok=True, token=True)
release_plan = sync_bucket(
    source=str(PUBLISH_DIRECTORY),
    dest=release_destination,
    exclude=[".*", "**/.*", "*.tmp", "**/*.tmp"],
    token=True,
    verbose=True,
)
print(release_plan)

print(f"Updating latest mirror at {latest_destination}")
latest_plan = sync_bucket(
    source=str(PUBLISH_DIRECTORY),
    dest=latest_destination,
    exclude=[".*", "**/.*", "*.tmp", "**/*.tmp"],
    delete=True,
    token=True,
    verbose=True,
)
print(latest_plan)
print(f"Published {release_destination}; latest now mirrors this release")
