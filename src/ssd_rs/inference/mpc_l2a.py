"""Planetary Computer Sentinel-2 L2A discovery and native COG windows.

The quality inventory was originally built from Earth Search, while Microsoft
Planetary Computer uses different item ids and a different ``datetime``
convention.  Products are therefore joined by their stable acquisition key:
platform, sensing start, relative orbit, and MGRS tile.  Signed Azure URLs are
short-lived and must never be written to a manifest.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor
import re
import threading
from typing import Iterable
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import pandas as pd
import rasterio
import requests
from pystac import Item
from pystac_client import Client
from rasterio.windows import Window

MPC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
MPC_SAS_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token"
MPC_COLLECTION = "sentinel-2-l2a"

L2A_BANDS = (
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B11", "B12",
)
L2A_BAND_RESOLUTION_M = {
    "B01": 60, "B02": 10, "B03": 10, "B04": 10,
    "B05": 20, "B06": 20, "B07": 20, "B08": 10,
    "B8A": 20, "B09": 60, "B11": 20, "B12": 20,
}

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
    """A 4 km core and its symmetric 10 m context window."""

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

    @property
    def read_bounds(self) -> tuple[int, int, int, int]:
        minx, miny, maxx, maxy = self.core_bounds
        return minx - self.halo_m, miny - self.halo_m, maxx + self.halo_m, maxy + self.halo_m

    @property
    def pixels_10m(self) -> int:
        return (self.core_size_m + 2 * self.halo_m) // 10


def parse_product_identity(product_uri: str) -> ProductIdentity:
    """Parse either an Earth Search product URI or an MPC product URI."""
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
    """Choose one deterministic product per acquisition.

    MPC sometimes retains both the operational product and a later
    reprocessing.  Prefer the highest processing baseline and then the newest
    product creation timestamp.  The selected item id is persisted by callers.
    """
    selected: dict[CaptureKey, tuple[tuple[int, str, str], Item]] = {}
    for item in items:
        identity = item_product_identity(item)
        rank = (identity.processing_baseline, identity.created, item.id)
        current = selected.get(identity.key)
        if current is None or rank > current[0]:
            selected[identity.key] = (rank, item)
    return {key: ranked_item[1] for key, ranked_item in selected.items()}


def inventory_capture_key(product_uri: str) -> CaptureKey:
    return parse_product_identity(product_uri).key


class PlanetaryComputerL2A:
    """Small client for catalogue discovery, signing, and COG window reads."""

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
                and self._sas_expiry <= pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=5)
            )
            if self._sas_token is None or refresh or expires_soon:
                response = self.session.get(f"{MPC_SAS_URL}/{MPC_COLLECTION}", timeout=30)
                response.raise_for_status()
                payload = response.json()
                self._sas_token = str(payload["token"])
                self._sas_expiry = pd.Timestamp(payload["msft:expiry"])
            return self._sas_token

    def signed_href(self, href: str) -> str:
        """Append a fresh collection SAS token to one unsigned asset URL."""
        parts = urlsplit(href)
        query = "&".join(value for value in (parts.query, self.sas_token()) if value)
        return urlunsplit((parts.scheme, parts.netloc, parts.path, query, parts.fragment))

    def signed_asset_href(self, item: Item, band: str) -> str:
        if band not in L2A_BANDS and band != "SCL":
            raise KeyError(f"Unsupported L2A asset {band!r}")
        return self.signed_href(item.assets[band].href)

    def read_window_10m(
        self,
        item: Item,
        bounds: tuple[int, int, int, int],
        bands: Iterable[str] = L2A_BANDS,
    ) -> np.ndarray:
        """Read exact bounds and replicate native 20/60 m samples to 10 m.

        The requested bounds must be on the 10 m lattice.  A native band is
        read using the smallest enclosing integer window, replicated with no
        interpolation, and cropped to the exact requested bounds.  This also
        handles 4 km groups whose edges are not all on the 60 m band lattice.
        """
        minx, miny, maxx, maxy = map(int, bounds)
        if minx >= maxx or miny >= maxy:
            raise ValueError(f"Invalid bounds: {bounds}")
        if any(value % 10 for value in (minx, miny, maxx, maxy)):
            raise ValueError(f"Bounds are not aligned to the 10 m lattice: {bounds}")
        if maxx - minx != maxy - miny:
            raise ValueError("Only square inference windows are supported")

        requested_bands = tuple(bands)
        expected_pixels = (maxx - minx) // 10
        arrays: list[np.ndarray] = []
        environment = {
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "GDAL_PAM_ENABLED": "NO",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
            "GDAL_HTTP_MAX_RETRY": "4",
            "GDAL_HTTP_RETRY_DELAY": "1",
        }
        for band in requested_bands:
            resolution = L2A_BAND_RESOLUTION_M[band]
            href = self.signed_asset_href(item, band)
            with rasterio.Env(**environment), rasterio.open(href) as source:
                if source.crs is None or source.crs.to_epsg() is None:
                    raise ValueError(f"{item.id}/{band} has no projected CRS")
                actual_resolution = int(round(abs(source.transform.a)))
                if actual_resolution != resolution or int(round(abs(source.transform.e))) != resolution:
                    raise ValueError(
                        f"{item.id}/{band} has {source.res}, expected {resolution} m"
                    )
                origin_x = int(round(source.transform.c))
                origin_y = int(round(source.transform.f))
                column_start = floor((minx - origin_x) / resolution)
                column_stop = ceil((maxx - origin_x) / resolution)
                row_start = floor((origin_y - maxy) / resolution)
                row_stop = ceil((origin_y - miny) / resolution)
                native = source.read(
                    1,
                    window=Window(
                        column_start,
                        row_start,
                        column_stop - column_start,
                        row_stop - row_start,
                    ),
                    boundless=True,
                    fill_value=0,
                )

            factor = resolution // 10
            expanded = np.repeat(np.repeat(native, factor, axis=0), factor, axis=1)
            outer_left = origin_x + column_start * resolution
            outer_top = origin_y - row_start * resolution
            crop_column = (minx - outer_left) // 10
            crop_row = (outer_top - maxy) // 10
            exact = expanded[
                crop_row:crop_row + expected_pixels,
                crop_column:crop_column + expected_pixels,
            ]
            if exact.shape != (expected_pixels, expected_pixels):
                raise RuntimeError(
                    f"{item.id}/{band} produced {exact.shape}, expected "
                    f"{(expected_pixels, expected_pixels)}"
                )
            arrays.append(exact.astype(np.uint16, copy=False))
        return np.stack(arrays, axis=0)


def group_windows_from_quality_grid(
    mgrs_tile: str,
    x: np.ndarray,
    y: np.ndarray,
    *,
    group_size_km: int = 4,
    extra_pixels_per_km: int = 28,
) -> list[GroupWindow]:
    """Build row-major fixed groups from a 1 km centre-coordinate grid.

    ``extra_pixels_per_km`` is the *total* extra width.  Thus a 4 km core has
    4 * 28 = 112 extra pixels, split into a 56-pixel halo on each side, and a
    512 x 512 model input.
    """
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
    """Worst constituent 1 km quality for each fixed spatial group."""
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
    """Return selected time indices and achieved depth per group.

    The index result has shape ``(group_y, group_x, captures_per_group)`` and
    uses ``-1`` for a shortfall.  Rank zero is the newest acceptable capture.
    """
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
