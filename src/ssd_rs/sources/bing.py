"""Bing Maps imagery capture-date metadata.

This module reads metadata only. It issues ``HEAD`` requests against the Bing
tile CDN and reports the capture-date range Bing publishes in its
``X-VE-TILEMETA-*`` response headers. It never downloads imagery, and neither
it nor this project grants rights under Microsoft's imagery terms.

Three properties of that header decide the shape of this API:

1. It is a *range*, not a date, and the range can span years.
2. It describes the source imagery product covering the tile, not the tile.
   Measured over Juba the identical range is returned for every tile from
   zoom 13 to zoom 19 and across a degree of longitude, while central Geneva
   returns a three-week range. Sweeping many tiles therefore buys resolution
   the upstream does not have; ``find_tile_metadata`` deduplicates requests
   and ``summarize_capture_ranges`` collapses the result to distinct products.
3. Bing serves exactly one aerial layer, with no historical archive and no
   versioned endpoint.

Because of (3) a requested display date can only be answered two ways, kept
strictly separate: :func:`find_imagery_as_of` *infers* from the currently
served vintage, and :func:`find_archived_tile_metadata` *measures* Internet
Archive replays of the same tile URLs. A capture-date range is never
collapsed to a single capture date, and an inferred state is never presented
as a measured one.
"""

from __future__ import annotations

import json
import math
import random
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from typing import Any

import geopandas as gpd
import pandas as pd
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.prepared import prep

from ssd_rs.assets import prepare_areas
from ssd_rs.cache import Cache, default_cache

SOURCE = "bing"
PRODUCT = "aerial"
SOURCE_URI = "https://www.bing.com/maps"
USER_AGENT = "ssd-rs/0.1"

TILE_URL_TEMPLATES = (
    "https://t{subdomain}.ssl.ak.tiles.virtualearth.net/tiles/a{quadkey}.jpeg?g=1&n=z",
    "https://ecn.t{subdomain}.tiles.virtualearth.net/tiles/a{quadkey}.jpeg?g=1",
)
TILE_SUBDOMAINS = 4
MAX_TILE_ZOOM = 23
LATITUDE_LIMIT = 85.05112878

CAPTURE_RANGE_HEADER = "x-ve-tilemeta-capturedatesrange"
CAPTURE_MAX_MONTH_HEADER = "x-ve-tilemeta-capturedatemaxyymm"
PRODUCT_IDS_HEADER = "x-ve-tilemeta-product-ids"
TILE_INFO_HEADER = "x-ve-tile-info"

# The header describes the imagery product covering the tile, so it must never
# be relabelled as the capture date of what a mapper sees in that tile.
CAPTURE_DATE_SEMANTICS = "product-region-date-range"
DISPLAYED_STATE_METHOD = "inference-from-current-vintage"
ARCHIVE_STATE_METHOD = "internet-archive-replay"
DEFAULT_LICENSE_NOTE = (
    "Microsoft Bing Maps imagery terms apply. This module reads response "
    "headers only and downloads no imagery; tracing Bing imagery into "
    "OpenStreetMap is separately permitted by Microsoft's OSM grant."
)

ARCHIVE_CDX_URL = "https://web.archive.org/cdx/search/cdx"
ARCHIVE_REPLAY_URL = "https://web.archive.org/web/{timestamp}id_/{url}"
ARCHIVE_TILE_HOSTS = (
    "ecn.t0.tiles.virtualearth.net",
    "ecn.t1.tiles.virtualearth.net",
    "ecn.t2.tiles.virtualearth.net",
    "ecn.t3.tiles.virtualearth.net",
    "t0.ssl.ak.tiles.virtualearth.net",
    "t1.ssl.ak.tiles.virtualearth.net",
    "t2.ssl.ak.tiles.virtualearth.net",
    "t3.ssl.ak.tiles.virtualearth.net",
)

TILE_COLUMNS = [
    "area_id",
    "quadkey",
    "tile_x",
    "tile_y",
    "zoom",
    "status",
    "capture_dates_range",
    "capture_start",
    "capture_end",
    "capture_date",
    "capture_date_semantics",
    "capture_date_max_month",
    "product_ids",
    "source",
    "product",
    "tile_url",
    "observed_at",
    "error",
    "source_uri",
    "license",
    "geometry",
]
ARCHIVE_COLUMNS = [
    "quadkey",
    "zoom",
    "status",
    "archived_at",
    "capture_dates_range",
    "capture_start",
    "capture_end",
    "capture_date_max_month",
    "product_ids",
    "capture_date_semantics",
    "method",
    "original_url",
    "archive_url",
    "error",
    "geometry",
]

_DATE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")


class BingMetadataError(RuntimeError):
    """Raised when Bing returns no usable response for a tile."""


# ------------------------------------------------------------ tile system


def lonlat_to_tile(longitude: float, latitude: float, zoom: int) -> tuple[int, int]:
    """Convert a WGS84 position to Bing tile indices.

    Args:
        longitude: WGS84 longitude in degrees.
        latitude: WGS84 latitude in degrees, clamped to the Web Mercator limit.
        zoom: Tile zoom level.

    Returns:
        Zero-based ``(tile_x, tile_y)`` at ``zoom``.

    Raises:
        ValueError: If ``zoom`` is outside the supported range.
    """
    _validate_zoom(zoom)
    latitude = max(min(latitude, LATITUDE_LIMIT), -LATITUDE_LIMIT)
    longitude = max(min(longitude, 180.0), -180.0)
    sine = math.sin(math.radians(latitude))
    x = (longitude + 180.0) / 360.0
    y = 0.5 - math.log((1 + sine) / (1 - sine)) / (4 * math.pi)
    tiles = 1 << zoom
    tile_x = int(min(max(x * tiles, 0), tiles - 1))
    tile_y = int(min(max(y * tiles, 0), tiles - 1))
    return tile_x, tile_y


def tile_to_quadkey(tile_x: int, tile_y: int, zoom: int) -> str:
    """Convert tile indices to a Bing quadkey.

    Args:
        tile_x: Zero-based tile column.
        tile_y: Zero-based tile row.
        zoom: Tile zoom level.

    Returns:
        Quadkey string of length ``zoom``.

    Raises:
        ValueError: If the zoom or tile indices are outside the tile grid.
    """
    _validate_zoom(zoom)
    tiles = 1 << zoom
    if not (0 <= tile_x < tiles and 0 <= tile_y < tiles):
        raise ValueError(f"tile ({tile_x}, {tile_y}) is outside the zoom {zoom} grid")
    digits = []
    for level in range(zoom, 0, -1):
        mask = 1 << (level - 1)
        digit = 0
        if tile_x & mask:
            digit += 1
        if tile_y & mask:
            digit += 2
        digits.append(str(digit))
    return "".join(digits)


def quadkey_to_tile(quadkey: str) -> tuple[int, int, int]:
    """Convert a Bing quadkey back to tile indices and zoom.

    Args:
        quadkey: Quadkey string containing only the digits ``0``-``3``.

    Returns:
        ``(tile_x, tile_y, zoom)``.

    Raises:
        ValueError: If the quadkey is empty, too long, or malformed.
    """
    validate_quadkey(quadkey)
    tile_x = tile_y = 0
    zoom = len(quadkey)
    for index, digit in enumerate(quadkey):
        mask = 1 << (zoom - index - 1)
        value = int(digit)
        if value & 1:
            tile_x |= mask
        if value & 2:
            tile_y |= mask
    return tile_x, tile_y, zoom


def tile_polygon(tile_x: int, tile_y: int, zoom: int) -> Polygon:
    """Return the WGS84 footprint of one tile.

    Args:
        tile_x: Zero-based tile column.
        tile_y: Zero-based tile row.
        zoom: Tile zoom level.

    Returns:
        Axis-aligned WGS84 polygon covering the tile.
    """
    tile_to_quadkey(tile_x, tile_y, zoom)
    tiles = 1 << zoom
    west = tile_x / tiles * 360.0 - 180.0
    east = (tile_x + 1) / tiles * 360.0 - 180.0
    north = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * tile_y / tiles))))
    south = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (tile_y + 1) / tiles))))
    return Polygon(
        [(west, south), (east, south), (east, north), (west, north), (west, south)]
    )


def tiles_for_geometry(
    geometry: BaseGeometry,
    zoom: int,
    *,
    max_tiles: int = 20_000,
) -> Iterator[tuple[int, int]]:
    """Enumerate the tiles that actually intersect a WGS84 geometry.

    Tiles are tested against the geometry itself rather than its bounding box,
    so a task grid with holes does not generate probes over ground the caller
    never selected.

    Args:
        geometry: WGS84 polygon or multipolygon.
        zoom: Tile zoom level.
        max_tiles: Safety limit on the bounding-box tile count.

    Returns:
        Iterator over intersecting ``(tile_x, tile_y)`` pairs, in column-major
        order.

    Raises:
        ValueError: If the geometry is empty or the bounding box exceeds
            ``max_tiles``.
    """
    if geometry is None or geometry.is_empty:
        raise ValueError("geometry must be non-empty")
    if max_tiles <= 0:
        raise ValueError("max_tiles must be greater than zero")
    west, south, east, north = geometry.bounds
    min_x, min_y = lonlat_to_tile(west, north, zoom)
    max_x, max_y = lonlat_to_tile(east, south, zoom)
    total = (max_x - min_x + 1) * (max_y - min_y + 1)
    if total > max_tiles:
        raise ValueError(
            f"zoom {zoom} needs {total} tiles for this area, above max_tiles={max_tiles}"
        )
    covered = prep(geometry)
    for tile_x in range(min_x, max_x + 1):
        for tile_y in range(min_y, max_y + 1):
            if covered.intersects(tile_polygon(tile_x, tile_y, zoom)):
                yield tile_x, tile_y


def validate_quadkey(quadkey: str) -> str:
    """Check that a string is a usable Bing quadkey.

    Args:
        quadkey: Candidate quadkey.

    Returns:
        The quadkey unchanged.

    Raises:
        ValueError: If it is empty, too long, or contains other characters.
    """
    if not isinstance(quadkey, str) or not quadkey:
        raise ValueError("quadkey must be a non-empty string")
    if len(quadkey) > MAX_TILE_ZOOM:
        raise ValueError(f"quadkey is longer than zoom {MAX_TILE_ZOOM}: {quadkey!r}")
    if any(character not in "0123" for character in quadkey):
        raise ValueError(f"quadkey may only contain the digits 0-3: {quadkey!r}")
    return quadkey


def _validate_zoom(zoom: int) -> int:
    if not isinstance(zoom, int) or isinstance(zoom, bool):
        raise TypeError("zoom must be an integer")
    if not (0 <= zoom <= MAX_TILE_ZOOM):
        raise ValueError(f"zoom must be in [0, {MAX_TILE_ZOOM}]")
    return zoom


# ------------------------------------------------------------ header parsing


def parse_capture_range(value: str | None) -> tuple[str | None, str | None]:
    """Parse a Bing capture-date range header into ISO dates.

    Args:
        value: Header value such as ``"1/5/2016-5/16/2024"``. A single date is
            accepted and returned as a zero-width range.

    Returns:
        ``(capture_start, capture_end)`` as ISO dates, or ``(None, None)`` when
        the value contains no parseable date.
    """
    matches = _DATE.findall(value or "")
    dates = []
    for month, day, year in matches:
        try:
            dates.append(date(int(year), int(month), int(day)))
        except ValueError:
            continue
    if not dates:
        return None, None
    return min(dates).isoformat(), max(dates).isoformat()


def _iso_date(value: str, field: str) -> str:
    try:
        return pd.Timestamp(value).date().isoformat()
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be an ISO-like date such as '2026-03-11'") from error


def _cache(cache: Cache | None) -> Cache:
    return cache if cache is not None else default_cache()


# ------------------------------------------------------------ tile probing


def _head(url: str, timeout: int) -> tuple[int, dict[str, str]]:
    request = urllib.request.Request(
        url,
        method="HEAD",
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, {
            key.lower(): value for key, value in response.headers.items()
        }


def _probe_quadkey(quadkey: str, timeout: int) -> dict[str, Any]:
    """HEAD one tile and turn its headers into a metadata record."""
    # Quadkey digits are 0-3, so the last digit spreads load evenly over the
    # four subdomains while keeping each tile's URL stable and cacheable.
    subdomain = int(quadkey[-1]) % TILE_SUBDOMAINS
    failures = []
    for template in TILE_URL_TEMPLATES:
        url = template.format(subdomain=subdomain, quadkey=quadkey)
        try:
            status, headers = _head(url, timeout)
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            failures.append(f"{url}: {error}")
            continue
        if status != 200:
            failures.append(f"{url}: HTTP {status}")
            continue
        record: dict[str, Any] = {
            "quadkey": quadkey,
            "tile_url": url,
            "observed_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "capture_dates_range": None,
            "capture_start": None,
            "capture_end": None,
            "capture_date_max_month": None,
            "product_ids": None,
            "error": None,
        }
        if headers.get(TILE_INFO_HEADER, "").lower() == "no-tile":
            record["status"] = "no-tile"
            return record
        capture_range = headers.get(CAPTURE_RANGE_HEADER)
        if not capture_range:
            record["status"] = "no-metadata"
            return record
        capture_start, capture_end = parse_capture_range(capture_range)
        record.update(
            status="ok" if capture_start else "unparsed-metadata",
            capture_dates_range=capture_range,
            capture_start=capture_start,
            capture_end=capture_end,
            capture_date_max_month=headers.get(CAPTURE_MAX_MONTH_HEADER),
            product_ids=headers.get(PRODUCT_IDS_HEADER),
        )
        return record
    raise BingMetadataError("; ".join(failures) or f"no response for quadkey {quadkey}")


def get_tile_metadata(
    quadkey: str,
    *,
    cache: Cache | None = None,
    max_age: timedelta | None = timedelta(days=7),
    refresh: bool = False,
    timeout: int = 30,
) -> dict[str, Any]:
    """Read the published capture-date metadata for one Bing tile.

    Args:
        quadkey: Bing quadkey identifying the tile.
        cache: Shared project cache. Responses are stored under ``cache/bing``.
        max_age: Maximum age of an acceptable cached response. ``None`` accepts
            any cached entry.
        refresh: Probe even when a fresh cached response exists.
        timeout: Per-request network timeout in seconds.

    Returns:
        Record with ``status``, the raw ``capture_dates_range`` header, parsed
        ``capture_start``/``capture_end`` ISO dates, ``product_ids``, the exact
        ``tile_url`` used and the ``observed_at`` time of the response the dates
        came from. ``status`` is ``"ok"``, ``"no-tile"`` where Bing publishes no
        imagery at that zoom, ``"no-metadata"``, or ``"unparsed-metadata"``.

    Raises:
        ValueError: If the quadkey is malformed.
        BingMetadataError: If no tile host returned a usable response. Transport
            failures are never cached.
    """
    validate_quadkey(quadkey)
    store = _cache(cache)
    key = store.key({"quadkey": quadkey, "templates": list(TILE_URL_TEMPLATES)})
    return store.get_json(
        SOURCE,
        key,
        lambda: _probe_quadkey(quadkey, timeout),
        max_age=None if store.offline else max_age,
        refresh=refresh,
    )


def _select_tiles(
    geometry: BaseGeometry,
    zoom: int,
    *,
    sample: int | None,
    max_tiles: int,
    area_id: str,
) -> list[tuple[int, int]]:
    tiles = list(tiles_for_geometry(geometry, zoom, max_tiles=max_tiles))
    if sample is not None and 0 < sample < len(tiles):
        # Seeded on the area and zoom so a repeated run probes the same tiles.
        tiles = random.Random(f"{area_id}:{zoom}").sample(tiles, sample)
        tiles.sort()
    return tiles


def find_tile_metadata(
    areas: gpd.GeoDataFrame,
    *,
    zoom: int = 17,
    area_id_column: str = "area_id",
    sample: int | None = None,
    max_tiles: int = 20_000,
    workers: int = 8,
    cache: Cache | None = None,
    max_age: timedelta | None = timedelta(days=7),
    refresh: bool = False,
    timeout: int = 30,
) -> gpd.GeoDataFrame:
    """Read Bing capture-date metadata for the tiles covering selected areas.

    Each distinct quadkey is probed once even when several areas share it. No
    imagery is downloaded: every request is a ``HEAD``.

    Args:
        areas: Selected polygon areas with stable identifiers.
        zoom: Tile zoom to probe. Bing's vintage can differ between zooms
            because they can be served from different imagery products.
        area_id_column: Input column containing stable area identifiers.
        sample: Probe this many tiles per area instead of all of them. The
            selection is seeded on the area and zoom, so it is reproducible.
        max_tiles: Safety limit on the bounding-box tile count for one area.
        workers: Maximum concurrent tile requests. Kept modest deliberately.
        cache: Shared project cache for tile responses.
        max_age: Maximum age of an acceptable cached response.
        refresh: Re-probe even when fresh cached responses exist.
        timeout: Per-request network timeout in seconds.

    Returns:
        WGS84 GeoDataFrame with one row per area and probed tile. Geometry is
        the tile footprint. ``capture_date`` is always null and
        ``capture_date_semantics`` is ``"product-region-date-range"``: the
        header describes the imagery product covering the tile, and a range
        must not be collapsed into a capture date. Tiles that failed carry
        ``status="error"`` and the error text rather than being dropped.

    Raises:
        ValueError: If the areas, zoom, sample, or tile limits are invalid.
    """
    _validate_zoom(zoom)
    if workers <= 0:
        raise ValueError("workers must be greater than zero")
    if sample is not None and sample <= 0:
        raise ValueError("sample must be greater than zero when given")
    selected_areas = prepare_areas(areas, area_id_column=area_id_column)

    tiles_by_area: dict[str, list[tuple[int, int]]] = {}
    for area in selected_areas.itertuples(index=False):
        tiles_by_area[str(area.area_id)] = _select_tiles(
            area.geometry,
            zoom,
            sample=sample,
            max_tiles=max_tiles,
            area_id=str(area.area_id),
        )
    quadkeys = sorted({
        tile_to_quadkey(tile_x, tile_y, zoom)
        for tiles in tiles_by_area.values()
        for tile_x, tile_y in tiles
    })

    def probe(quadkey: str) -> dict[str, Any]:
        try:
            return get_tile_metadata(
                quadkey,
                cache=cache,
                max_age=max_age,
                refresh=refresh,
                timeout=timeout,
            )
        except (BingMetadataError, FileNotFoundError) as error:
            return {"quadkey": quadkey, "status": "error", "error": str(error)}

    metadata: dict[str, dict[str, Any]] = {}
    if quadkeys:
        with ThreadPoolExecutor(max_workers=min(workers, len(quadkeys))) as pool:
            for record in pool.map(probe, quadkeys):
                metadata[record["quadkey"]] = record

    rows = []
    for area_id, tiles in tiles_by_area.items():
        for tile_x, tile_y in tiles:
            quadkey = tile_to_quadkey(tile_x, tile_y, zoom)
            record = metadata[quadkey]
            rows.append({
                "area_id": area_id,
                "quadkey": quadkey,
                "tile_x": tile_x,
                "tile_y": tile_y,
                "zoom": zoom,
                "status": record.get("status"),
                "capture_dates_range": record.get("capture_dates_range"),
                "capture_start": record.get("capture_start"),
                "capture_end": record.get("capture_end"),
                "capture_date": None,
                "capture_date_semantics": CAPTURE_DATE_SEMANTICS,
                "capture_date_max_month": record.get("capture_date_max_month"),
                "product_ids": record.get("product_ids"),
                "source": SOURCE,
                "product": PRODUCT,
                "tile_url": record.get("tile_url"),
                "observed_at": record.get("observed_at"),
                "error": record.get("error"),
                "source_uri": SOURCE_URI,
                "license": DEFAULT_LICENSE_NOTE,
                "geometry": tile_polygon(tile_x, tile_y, zoom),
            })
    return _tile_frame(rows)


def _tile_frame(rows: list[dict[str, Any]]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        rows if rows else {column: [] for column in TILE_COLUMNS},
        columns=TILE_COLUMNS,
        geometry="geometry",
        crs=4326,
    )


def get_point_metadata(
    longitude: float,
    latitude: float,
    *,
    zoom: int = 17,
    cache: Cache | None = None,
    max_age: timedelta | None = timedelta(days=7),
    refresh: bool = False,
    timeout: int = 30,
) -> dict[str, Any]:
    """Read Bing capture-date metadata for the tile covering one position.

    Args:
        longitude: WGS84 longitude in degrees.
        latitude: WGS84 latitude in degrees.
        zoom: Tile zoom to probe.
        cache: Shared project cache for tile responses.
        max_age: Maximum age of an acceptable cached response.
        refresh: Probe even when a fresh cached response exists.
        timeout: Per-request network timeout in seconds.

    Returns:
        The :func:`get_tile_metadata` record, with ``tile_x``, ``tile_y`` and
        ``zoom`` added.
    """
    tile_x, tile_y = lonlat_to_tile(longitude, latitude, zoom)
    record = dict(
        get_tile_metadata(
            tile_to_quadkey(tile_x, tile_y, zoom),
            cache=cache,
            max_age=max_age,
            refresh=refresh,
            timeout=timeout,
        )
    )
    record.update(tile_x=tile_x, tile_y=tile_y, zoom=zoom)
    return record


def summarize_capture_ranges(tile_metadata: gpd.GeoDataFrame) -> pd.DataFrame:
    """Collapse per-tile rows to the distinct imagery products behind them.

    Bing's header is per imagery product, not per tile, so this is usually the
    honest unit of reporting: a handful of rows rather than thousands.

    Args:
        tile_metadata: Frame returned by :func:`find_tile_metadata`.

    Returns:
        One row per area, status, capture range and product ID set, with the
        tile count and the merged tile footprint.
    """
    if tile_metadata.empty:
        return pd.DataFrame(
            columns=[
                "area_id",
                "status",
                "capture_dates_range",
                "product_ids",
                "capture_start",
                "capture_end",
                "tiles",
                "area_fraction",
                "geometry",
            ]
        )
    grouped = tile_metadata.dissolve(
        by=["area_id", "status", "capture_dates_range", "product_ids"],
        aggfunc={"capture_start": "min", "capture_end": "max", "quadkey": "count"},
        dropna=False,
    ).reset_index()
    grouped = grouped.rename(columns={"quadkey": "tiles"})
    totals = grouped.groupby("area_id")["tiles"].transform("sum")
    grouped["area_fraction"] = grouped["tiles"] / totals
    return grouped.sort_values(["area_id", "tiles"], ascending=[True, False]).reset_index(
        drop=True
    )


# ------------------------------------------------------- displayed-as-of


def find_imagery_as_of(
    areas: gpd.GeoDataFrame,
    *,
    displayed_at: str,
    zoom: int = 17,
    area_id_column: str = "area_id",
    sample: int | None = None,
    max_tiles: int = 20_000,
    workers: int = 8,
    cache: Cache | None = None,
    max_age: timedelta | None = timedelta(days=7),
    refresh: bool = False,
    timeout: int = 30,
) -> gpd.GeoDataFrame:
    """Classify what Bing could have been showing on a past date.

    Bing keeps no historical layer, so this is inference, not lookup, and every
    row says so in ``displayed_state_method``. The reasoning is one-directional:
    Bing replaces imagery forward in time and does not restore older frames.

    ``displayed_state`` is:

    - ``"replaced-since"``: the current frame includes imagery captured on or
      after ``displayed_at``, so it is definitively *not* what was displayed
      then. What was displayed then is unknown from this source.
    - ``"consistent-with-current"``: the current frame's capture range ends
      before ``displayed_at``, so it could already have been live then. This is
      the likely case but not proof — Bing could have swapped one old product
      for another old product in the interval.
    - ``"unknown"``: no usable header, no imagery, or a failed request.

    Args:
        areas: Selected polygon areas with stable identifiers.
        displayed_at: Past date whose displayed imagery is in question.
        zoom: Tile zoom to probe.
        area_id_column: Input column containing stable area identifiers.
        sample: Probe this many tiles per area instead of all of them.
        max_tiles: Safety limit on the bounding-box tile count for one area.
        workers: Maximum concurrent tile requests.
        cache: Shared project cache for tile responses.
        max_age: Maximum age of an acceptable cached response.
        refresh: Re-probe even when fresh cached responses exist.
        timeout: Per-request network timeout in seconds.

    Returns:
        The :func:`find_tile_metadata` frame with ``displayed_at``,
        ``displayed_state`` and ``displayed_state_method`` added.

    Raises:
        ValueError: If ``displayed_at`` is not an ISO-like date or is in the
            future relative to the observation.
    """
    display_date = _iso_date(displayed_at, "displayed_at")
    if display_date > datetime.now(UTC).date().isoformat():
        raise ValueError("displayed_at must not be in the future")
    tile_metadata = find_tile_metadata(
        areas,
        zoom=zoom,
        area_id_column=area_id_column,
        sample=sample,
        max_tiles=max_tiles,
        workers=workers,
        cache=cache,
        max_age=max_age,
        refresh=refresh,
        timeout=timeout,
    )
    result = tile_metadata.copy()
    result["displayed_at"] = display_date
    result["displayed_state"] = [
        _displayed_state(status, capture_end, display_date)
        for status, capture_end in zip(result["status"], result["capture_end"])
    ]
    result["displayed_state_method"] = DISPLAYED_STATE_METHOD
    return result


def _displayed_state(status: object, capture_end: object, display_date: str) -> str:
    if status != "ok" or not isinstance(capture_end, str):
        return "unknown"
    return "consistent-with-current" if capture_end < display_date else "replaced-since"


# ------------------------------------------------------------ archived probe


def _archive_captures(quadkey: str, to_date: str | None, timeout: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for host in ARCHIVE_TILE_HOSTS:
        query = {
            "url": f"{host}/tiles/a{quadkey}.jpeg",
            "matchType": "prefix",
            "output": "json",
            "filter": "statuscode:200",
            "collapse": "digest",
            "limit": "50",
        }
        if to_date:
            query["to"] = to_date.replace("-", "")
        url = f"{ARCHIVE_CDX_URL}?{urllib.parse.urlencode(query)}"
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode())
        except (urllib.error.URLError, OSError, TimeoutError, ValueError):
            continue
        if isinstance(payload, list) and len(payload) > 1:
            columns = payload[0]
            rows.extend(dict(zip(columns, row)) for row in payload[1:])
    rows.sort(key=lambda row: row.get("timestamp", ""))
    return rows


def find_archived_tile_metadata(
    quadkeys: Sequence[str] | Iterable[str],
    *,
    displayed_at: str | None = None,
    captures_per_tile: int = 3,
    timeout: int = 60,
) -> gpd.GeoDataFrame:
    """Measure historical Bing vintage from Internet Archive replays.

    This is the only *measured* answer to "what was Bing showing then". The
    Wayback Machine re-emits the original response headers with an
    ``X-Archive-Orig-`` prefix, so an archived tile still carries the capture
    range that was live at archive time. Coverage is the limit, not the
    mechanism: archived Bing tiles are concentrated at very low zooms and are
    close to nonexistent over most of the world. An empty result is a real
    measured absence and must be reported as such, not filled in by inference.

    Requests go to ``web.archive.org``, not to Bing.

    Args:
        quadkeys: Quadkeys to look for in the archive.
        displayed_at: Only consider captures archived on or before this date.
        captures_per_tile: How many of the latest matching captures to replay
            per tile.
        timeout: Per-request network timeout in seconds.

    Returns:
        WGS84 GeoDataFrame with one row per replayed capture, plus a
        ``status="no-archive"`` row for each quadkey with no captures.
        ``archived_at`` is when the archive fetched the tile;
        ``capture_start``/``capture_end`` are the vintage Bing reported *at
        that time*.

    Raises:
        ValueError: If a quadkey is malformed or ``captures_per_tile`` is not
            positive.
    """
    if captures_per_tile <= 0:
        raise ValueError("captures_per_tile must be greater than zero")
    to_date = _iso_date(displayed_at, "displayed_at") if displayed_at else None
    rows: list[dict[str, Any]] = []
    for quadkey in quadkeys:
        validate_quadkey(quadkey)
        tile_x, tile_y, zoom = quadkey_to_tile(quadkey)
        geometry = tile_polygon(tile_x, tile_y, zoom)
        captures = _archive_captures(quadkey, to_date, timeout)
        if not captures:
            rows.append({
                "quadkey": quadkey,
                "zoom": zoom,
                "status": "no-archive",
                "capture_date_semantics": CAPTURE_DATE_SEMANTICS,
                "method": ARCHIVE_STATE_METHOD,
                "geometry": geometry,
            })
            continue
        for capture in captures[-captures_per_tile:]:
            timestamp = capture.get("timestamp", "")
            original = capture.get("original", "")
            archive_url = ARCHIVE_REPLAY_URL.format(timestamp=timestamp, url=original)
            row: dict[str, Any] = {
                "quadkey": quadkey,
                "zoom": zoom,
                "archived_at": _archive_timestamp(timestamp),
                "capture_date_semantics": CAPTURE_DATE_SEMANTICS,
                "method": ARCHIVE_STATE_METHOD,
                "original_url": original,
                "archive_url": archive_url,
                "geometry": geometry,
            }
            try:
                _, headers = _head(archive_url, timeout)
            except (urllib.error.URLError, OSError, TimeoutError) as error:
                rows.append({**row, "status": "error", "error": str(error)})
                continue
            capture_range = headers.get(f"x-archive-orig-{CAPTURE_RANGE_HEADER}")
            if not capture_range:
                rows.append({**row, "status": "no-metadata"})
                continue
            capture_start, capture_end = parse_capture_range(capture_range)
            rows.append({
                **row,
                "status": "ok" if capture_start else "unparsed-metadata",
                "capture_dates_range": capture_range,
                "capture_start": capture_start,
                "capture_end": capture_end,
                "capture_date_max_month": headers.get(
                    f"x-archive-orig-{CAPTURE_MAX_MONTH_HEADER}"
                ),
                "product_ids": headers.get(f"x-archive-orig-{PRODUCT_IDS_HEADER}"),
            })
    return gpd.GeoDataFrame(
        rows if rows else {column: [] for column in ARCHIVE_COLUMNS},
        columns=ARCHIVE_COLUMNS,
        geometry="geometry",
        crs=4326,
    )


def _archive_timestamp(timestamp: str) -> str | None:
    """Convert a Wayback timestamp, which is always UTC, to an ISO datetime."""
    try:
        return datetime.strptime(f"{timestamp}+0000", "%Y%m%d%H%M%S%z").isoformat()
    except ValueError:
        return None
