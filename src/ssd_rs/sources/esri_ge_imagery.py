"""Google Earth and Esri Wayback imagery through :mod:`old_imagery`.

This module adapts ``old_imagery.availability`` and
``old_imagery.download`` to the GeoDataFrame-in, asset-manifest-out source
contract used by this project. Google Earth and Esri Wayback remain separate
providers. Capture dates, requested visible dates, and Esri release catalogue
dates remain separate fields.
"""

from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal, cast

import geopandas as gpd
import numpy as np
import old_imagery
import pandas as pd
import rasterio
import rasterio.shutil as rio_shutil
from PIL import Image
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely.geometry import box
from shapely.ops import unary_union

from ssd_rs.assets import asset_frame, output_path, prepare_areas
from ssd_rs.cache import Cache, default_cache

Provider = Literal["google", "esri"]
OutputFormat = Literal["GTiff", "COG"]

SOURCE_URI = "https://github.com/angusmcb/old-imagery"
SUPPORTED_PROVIDERS = frozenset({"google", "esri"})
SUPPORTED_OUTPUT_FORMATS = frozenset({"GTiff", "COG"})
PROVIDER_NATIVE_CRS: dict[Provider, str] = {
    "google": "EPSG:4326",
    "esri": "EPSG:3857",
}
PROVIDER_MAX_ZOOM: dict[Provider, int] = dict(
    old_imagery.MAX_IMAGERY_ZOOM
)
OLD_IMAGERY_REVISION = "988f24ca19e9a5489f2539296915d0d475ad1414"
DEFAULT_LICENSE_NOTE = (
    "Imagery-provider terms apply; old-imagery retrieves but does not license "
    "Google Earth or Esri Wayback imagery. Verify that the intended storage, "
    "analysis, training, and publication are permitted."
)
DISPLAYED_AS_OF = "displayed-as-of"
TILE_PIXELS = 256
WEB_MERCATOR_LIMIT = 20037508.342789244
_RELEASE_DATE = re.compile(r"Wayback\s+(\d{4}-\d{2}-\d{2})")


def release_date_from_label(label: str) -> str:
    """Extract an ISO release date from a pinned HOT Wayback label.

    Args:
        label: Label containing ``"Wayback YYYY-MM-DD"``.

    Returns:
        ISO Wayback release date.

    Raises:
        ValueError: If the label contains no pinned release.
    """
    match = _RELEASE_DATE.search(label or "")
    if not match:
        raise ValueError(f"Esri task has no pinned Wayback release: {label!r}")
    return match.group(1)


def _source_metadata(tags: dict[str, str]) -> list[dict[str, object]]:
    """Parse the source records written by an Esri old-imagery download."""
    raw = tags.get("esri_source_metadata", "")
    if not raw:
        return []
    try:
        records = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RuntimeError("invalid esri_source_metadata raster tag") from error
    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise RuntimeError("esri_source_metadata must contain a JSON list")
    return records


def _metadata_summary(
    records: list[dict[str, object]],
) -> dict[str, object]:
    """Return conservative scalar conveniences without discarding full metadata."""
    providers = sorted({
        str(record["provider"])
        for record in records
        if record.get("provider") not in (None, "")
    })
    descriptions = sorted({
        str(record["description"])
        for record in records
        if record.get("description") not in (None, "")
    })
    resolutions = [
        float(record["resolution_m"])
        for record in records
        if record.get("resolution_m") is not None
    ]
    accuracies = [
        float(record["accuracy_m"])
        for record in records
        if record.get("accuracy_m") is not None
    ]
    min_levels = [
        int(record["min_map_level"])
        for record in records
        if record.get("min_map_level") is not None
    ]
    max_levels = [
        int(record["max_map_level"])
        for record in records
        if record.get("max_map_level") is not None
    ]
    return {
        "source_metadata": json.dumps(records, separators=(",", ":")),
        "source_provider": " | ".join(providers),
        "source_description": " | ".join(descriptions),
        "source_resolution_m": min(resolutions) if resolutions else None,
        "source_accuracy_m": max(accuracies) if accuracies else None,
        "source_min_map_level": min(min_levels) if min_levels else None,
        "source_max_map_level": max(max_levels) if max_levels else None,
    }


def _validate_provider(provider: str) -> Provider:
    if provider not in SUPPORTED_PROVIDERS:
        choices = ", ".join(sorted(SUPPORTED_PROVIDERS))
        raise ValueError(f"provider must be one of: {choices}")
    return cast(Provider, provider)


def _capture_date(value: str) -> str:
    try:
        return pd.Timestamp(value).date().isoformat()
    except (TypeError, ValueError) as error:
        raise ValueError(
            "dates must be ISO-like values such as '2023-01-01'"
        ) from error


def _cache_directory(cache: Cache | None) -> Path:
    store = cache if cache is not None else default_cache()
    return store.namespace("old-imagery")


def _empty_captures(crs: object) -> gpd.GeoDataFrame:
    result = gpd.GeoDataFrame(
        columns=[
            "area_id",
            "capture_date",
            "zoom",
            "provider",
            "coverage",
            "n_aoi_tiles",
            "imagery_providers",
            "source_providers",
            "source_descriptions",
            "source_resolutions_m",
            "source_accuracies_m",
            "min_map_levels",
            "max_map_levels",
            "availability_method",
            "coverage_geometry",
            "geometry",
        ],
        geometry="geometry",
        crs=crs,
    )
    result["coverage_geometry"] = gpd.GeoSeries([], crs=crs)
    return result


def _raster_is_valid(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with rasterio.open(path) as source:
            return (
                source.count == 3
                and source.width > 0
                and source.height > 0
                and source.crs is not None
            )
    except (OSError, rasterio.errors.RasterioError):
        return False


def _original_esri_jpeg_is_valid(path: Path) -> bool:
    """Return whether ``path`` is one complete native 256 px Esri JPEG."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as image:
            valid = (
                str(image.format or "").lower() == "jpeg"
                and image.size == (TILE_PIXELS, TILE_PIXELS)
                and image.mode == "RGB"
            )
            image.verify()
            return valid
    except (OSError, ValueError):
        return False


def _write_original_esri_jpeg(destination: Path, payload: bytes) -> None:
    """Atomically retain an unchanged provider JPEG response."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    work_path = destination.with_suffix(".work.jpg")
    work_path.unlink(missing_ok=True)
    work_path.write_bytes(payload)
    if not _original_esri_jpeg_is_valid(work_path):
        work_path.unlink(missing_ok=True)
        raise RuntimeError("old-imagery returned an invalid native Esri JPEG")
    work_path.replace(destination)


def _write_dataset(
    source: rasterio.DatasetReader,
    destination: Path,
    *,
    target_crs: str | None,
    output_format: OutputFormat,
) -> None:
    """Write one old-imagery in-memory mosaic atomically."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    work_path = destination.with_suffix(".work.tif")
    partial_path = destination.with_suffix(".part.tif")
    work_path.unlink(missing_ok=True)
    partial_path.unlink(missing_ok=True)

    transform = source.transform
    width = source.width
    height = source.height
    crs = source.crs
    if target_crs is not None:
        transform, width, height = calculate_default_transform(
            source.crs,
            target_crs,
            source.width,
            source.height,
            *source.bounds,
        )
        crs = target_crs

    profile = source.profile.copy()
    profile.update(
        driver="GTiff",
        width=width,
        height=height,
        transform=transform,
        crs=crs,
        tiled=True,
        compress="ZSTD",
        photometric="RGB",
        BIGTIFF="IF_SAFER",
    )
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    with rasterio.open(work_path, "w", **profile) as output:
        if target_crs is None:
            output.write(source.read())
            output.write_mask(source.dataset_mask())
        else:
            for band in range(1, source.count + 1):
                reproject(
                    source=rasterio.band(source, band),
                    destination=rasterio.band(output, band),
                    src_transform=source.transform,
                    src_crs=source.crs,
                    dst_transform=transform,
                    dst_crs=target_crs,
                    resampling=Resampling.bilinear,
                )
            output_mask = np.zeros((height, width), dtype=np.uint8)
            reproject(
                source.dataset_mask(),
                output_mask,
                src_transform=source.transform,
                src_crs=source.crs,
                dst_transform=transform,
                dst_crs=target_crs,
                src_nodata=0,
                dst_nodata=0,
                resampling=Resampling.nearest,
            )
            output.write_mask(output_mask)
        output.update_tags(**source.tags())

    if output_format == "COG":
        rio_shutil.copy(
            work_path,
            partial_path,
            driver="COG",
            compress="ZSTD",
        )
        work_path.unlink(missing_ok=True)
        if not _raster_is_valid(partial_path):
            partial_path.unlink(missing_ok=True)
            raise RuntimeError(f"temporary COG failed validation: {partial_path}")
        partial_path.replace(destination)
        return

    if not _raster_is_valid(work_path):
        work_path.unlink(missing_ok=True)
        raise RuntimeError(f"temporary GeoTIFF failed validation: {work_path}")
    work_path.replace(destination)


def find_captures(
    areas: gpd.GeoDataFrame,
    *,
    start: str,
    end: str,
    min_zoom: int = 18,
    max_zoom: int = 21,
    area_id_column: str = "area_id",
    provider: Provider = "google",
    max_tiles: int = 10_000,
    cache: Cache | None = None,
) -> gpd.GeoDataFrame:
    """Find capture dates that completely cover selected areas.

    Each zoom from ``min_zoom`` through ``max_zoom`` is inspected. A capture is
    retained only when old-imagery reports the whole selected area covered; its
    row records the deepest zoom at which coverage remains complete.

    Args:
        areas: Selected polygon areas with stable identifiers.
        start: Inclusive capture-date lower bound.
        end: Inclusive capture-date upper bound.
        min_zoom: Coarsest tile zoom to inspect.
        max_zoom: Deepest tile zoom to inspect.
        area_id_column: Input column containing stable area identifiers.
        provider: ``"google"`` for Google Earth historical imagery or
            ``"esri"`` for Esri World Imagery Wayback.
        max_tiles: Safety limit for the number of tiles in one area/zoom query.
        cache: Shared project cache. old-imagery responses are stored below
            ``cache/old-imagery``.

    Returns:
        WGS84 GeoDataFrame with one row per area and complete capture date.
        Rows include capture date, deepest complete zoom, provider, coverage
        metadata, availability method, and the selected-area geometry.

    Raises:
        ValueError: If dates, zooms, tile limits, provider, or areas are invalid.
    """
    provider = _validate_provider(provider)
    if max_tiles <= 0:
        raise ValueError("max_tiles must be greater than zero")
    provider_max_zoom = PROVIDER_MAX_ZOOM[provider]
    if min_zoom < 0 or max_zoom < min_zoom or max_zoom > provider_max_zoom:
        raise ValueError(
            f"expected 0 <= min_zoom <= max_zoom <= {provider_max_zoom} "
            f"for provider {provider!r}"
        )
    start_date = _capture_date(start)
    end_date = _capture_date(end)
    if start_date > end_date:
        raise ValueError("start must not be after end")

    selected_areas = prepare_areas(
        areas,
        area_id_column=area_id_column,
    )
    cache_dir = _cache_directory(cache)
    rows: list[dict[str, object]] = []
    for area in selected_areas.itertuples(index=False):
        deepest: dict[str, dict[str, object]] = {}
        for zoom in range(min_zoom, max_zoom + 1):
            availability = old_imagery.availability(
                area.geometry,
                zoom,
                min_date=start_date,
                max_date=end_date,
                provider=provider,
                cache_dir=cache_dir,
                max_tiles=max_tiles,
            )
            complete = availability[availability.complete.astype(bool)]
            for capture in complete.itertuples(index=False):
                capture_date = pd.Timestamp(capture.date).date().isoformat()
                deepest[capture_date] = {
                    "area_id": str(area.area_id),
                    "capture_date": capture_date,
                    "zoom": zoom,
                    "provider": provider,
                    "coverage": float(capture.coverage),
                    "n_aoi_tiles": int(
                        availability.attrs.get("n_aoi_tiles", 0)
                    ),
                    "imagery_providers": str(capture.providers or ""),
                    "source_providers": tuple(
                        getattr(capture, "source_providers", ()) or ()
                    ),
                    "source_descriptions": tuple(
                        getattr(capture, "source_descriptions", ()) or ()
                    ),
                    "source_resolutions_m": tuple(
                        getattr(capture, "source_resolutions_m", ()) or ()
                    ),
                    "source_accuracies_m": tuple(
                        getattr(capture, "source_accuracies_m", ()) or ()
                    ),
                    "min_map_levels": tuple(
                        getattr(capture, "min_map_levels", ()) or ()
                    ),
                    "max_map_levels": tuple(
                        getattr(capture, "max_map_levels", ()) or ()
                    ),
                    "availability_method": str(
                        availability.attrs.get("method", "")
                    ),
                    "coverage_geometry": capture.geometry,
                    "geometry": area.geometry,
                }
        rows.extend(deepest[date] for date in sorted(deepest))

    if not rows:
        return _empty_captures(selected_areas.crs)
    result = gpd.GeoDataFrame(
        rows,
        geometry="geometry",
        crs=selected_areas.crs,
    )
    result["coverage_geometry"] = gpd.GeoSeries(
        result["coverage_geometry"],
        index=result.index,
        crs=selected_areas.crs,
    )
    result["capture_date"] = pd.to_datetime(result.capture_date)
    return result.reset_index(drop=True)


def download_captures(
    captures: gpd.GeoDataFrame,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    target_crs: str | None = None,
    output_format: OutputFormat = "GTiff",
    license_name: str = DEFAULT_LICENSE_NOTE,
    provider: Provider | None = None,
    max_tiles: int = 10_000,
    cache: Cache | None = None,
) -> gpd.GeoDataFrame:
    """Download previously selected complete historical captures.

    old-imagery downloads and mosaics native provider tiles in memory. This
    wrapper writes each mosaic atomically as a GeoTIFF or COG and returns the
    common project asset manifest. Exact date matching prevents mixed-date
    mosaics for captures returned by :func:`find_captures`.

    Args:
        captures: Rows returned by :func:`find_captures`, optionally filtered
            to a smaller set of dates.
        output_dir: Caller-owned root directory for downloaded imagery.
        overwrite: Redownload and replace valid existing outputs when true.
        target_crs: Optional output CRS. Without it, Google remains in
            EPSG:4326 and Esri remains in EPSG:3857.
        output_format: ``"GTiff"`` or ``"COG"``.
        license_name: Imagery-provider terms note recorded in the manifest.
        provider: Provider override. When omitted, infer it from the captures
            table and otherwise default to ``"google"``.
        max_tiles: Safety limit for tiles in one mosaic.
        cache: Shared project cache for old-imagery HTTP responses.

    Returns:
        Asset GeoDataFrame containing local image paths, capture provenance,
        provider metadata, zoom, and actual dates used.

    Raises:
        ValueError: If captures or options are invalid.
        RuntimeError: If an exact-date mosaic cannot be downloaded or written.
    """
    if max_tiles <= 0:
        raise ValueError("max_tiles must be greater than zero")
    if output_format not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError("output_format must be 'GTiff' or 'COG'")
    required = {"area_id", "capture_date", "zoom", "geometry"}
    missing = sorted(required.difference(captures.columns))
    if missing:
        raise ValueError(f"capture table lacks columns: {missing}")
    if captures.empty:
        raise ValueError("captures must contain at least one row")
    if captures.crs is None:
        raise ValueError("captures must have a CRS")

    capture_providers: set[str] = set()
    if "provider" in captures.columns:
        capture_providers = set(
            captures.provider.dropna().astype(str).unique()
        )
        if len(capture_providers) > 1:
            raise ValueError(
                "captures contains multiple providers; download each provider "
                "separately"
            )
    if provider is None:
        provider = cast(
            Provider,
            next(iter(capture_providers))
            if capture_providers
            else "google",
        )
    provider = _validate_provider(provider)
    if capture_providers and capture_providers != {provider}:
        recorded = next(iter(capture_providers))
        raise ValueError(
            f"provider {provider!r} conflicts with captures provider "
            f"{recorded!r}"
        )

    cache_dir = _cache_directory(cache)
    captures_wgs84 = captures.to_crs(4326)
    records = []
    for capture in captures_wgs84.itertuples(index=False):
        capture_date = pd.Timestamp(capture.capture_date).date().isoformat()
        zoom = int(capture.zoom)
        if zoom < 0 or zoom > PROVIDER_MAX_ZOOM[provider]:
            raise ValueError(
                f"invalid zoom {zoom} for provider {provider!r}"
            )
        geometry_fingerprint = Cache.key(
            {"geometry_wkb": capture.geometry.normalize().wkb_hex}
        )[:16]
        output_crs = target_crs or PROVIDER_NATIVE_CRS[provider]
        crs_token = (
            output_crs.replace(":", "").replace("/", "_").lower()
        )
        format_token = output_format.lower()
        destination = output_path(
            output_dir,
            "old-imagery",
            str(capture.area_id),
            (
                f"{capture_date}_{provider}_{crs_token}_{format_token}_z{zoom}_"
                f"aoi-{geometry_fingerprint}.tif"
            ),
        )

        actual_dates = capture_date
        tiles_total: int | None = None
        tiles_missing: int | None = None
        source_records: list[dict[str, object]] = []
        if overwrite or not _raster_is_valid(destination):
            try:
                with old_imagery.download(
                    capture.geometry,
                    zoom,
                    capture_date,
                    date_match="exact",
                    provider=provider,
                    cache_dir=cache_dir,
                    max_tiles=max_tiles,
                ) as source:
                    tags = source.tags()
                    actual_dates = str(tags.get("dates", ""))
                    if set(filter(None, actual_dates.split(","))) != {
                        capture_date
                    }:
                        raise RuntimeError(
                            f"expected only {capture_date}, got "
                            f"{actual_dates or 'no dated tiles'}"
                        )
                    tiles_total = int(tags.get("tiles_total", 0))
                    tiles_missing = int(tags.get("tiles_missing", 0))
                    source_records = _source_metadata(tags)
                    if tiles_missing:
                        raise RuntimeError(
                            f"{tiles_missing} of {tiles_total} tiles were "
                            "missing despite complete availability"
                        )
                    _write_dataset(
                        source,
                        destination,
                        target_crs=target_crs,
                        output_format=output_format,
                    )
            except Exception as error:
                raise RuntimeError(
                    f"old-imagery failed for {capture.area_id} "
                    f"{capture_date} z{zoom} ({provider})"
                ) from error
        else:
            with rasterio.open(destination) as existing:
                tags = existing.tags()
            actual_dates = str(tags.get("dates", capture_date))
            tiles_total = (
                int(tags["tiles_total"]) if "tiles_total" in tags else None
            )
            tiles_missing = (
                int(tags["tiles_missing"]) if "tiles_missing" in tags else None
            )
            source_records = _source_metadata(tags)
        if not _raster_is_valid(destination):
            raise RuntimeError(f"downloaded imagery is invalid: {destination}")

        imagery_providers = str(
            getattr(capture, "imagery_providers", "") or ""
        )
        record = {
            "area_id": str(capture.area_id),
            "source": "old-imagery",
            "product": "historical-optical-imagery",
            "data_kind": "optical-imagery",
            "time_label": capture_date,
            "time_start": capture_date,
            "time_end": capture_date,
            "time_semantics": "capture-date",
            "native": target_crs is None,
            "path": destination,
            "source_uri": SOURCE_URI,
            "license": license_name,
            "size_bytes": destination.stat().st_size,
            "notes": (
                f"old-imagery {provider} provider; complete coverage at zoom "
                f"{zoom}; exact capture-date matching."
            ),
            "geometry": capture.geometry,
            "zoom": zoom,
            "provider": provider,
            "imagery_providers": imagery_providers,
            "crs": output_crs,
            "target_crs": target_crs,
            "output_format": output_format,
            "actual_dates": actual_dates,
            "tiles_total": tiles_total,
            "tiles_missing": tiles_missing,
            "client_version": old_imagery.__version__,
            "client_revision": OLD_IMAGERY_REVISION,
            "client_license": "GPL-3.0-only",
        }
        record.update(_metadata_summary(source_records))
        records.append(record)
    return asset_frame(records)


def find_esri_imagery_as_of(
    areas: gpd.GeoDataFrame,
    *,
    displayed_at: str,
    area_id_column: str = "area_id",
    zoom: int = 17,
    max_footprints: int = 500,
    cache: Cache | None = None,
) -> gpd.GeoDataFrame:
    """Resolve the Esri Wayback release visible on a requested date.

    Release resolution is delegated to :func:`old_imagery.esri_mosaic_as_of`.
    The stable release identifier returned upstream is retained so later
    downloads do not depend on potentially inconsistent catalogue date labels.

    Args:
        areas: Polygon areas with stable identifiers.
        displayed_at: Date whose visible Esri basemap state should be used.
        area_id_column: Input column containing stable area identifiers.
        zoom: Esri mosaic zoom whose scale-dependent snapshot is selected.
        max_footprints: Maximum Esri capture footprints accepted by the probe.
        cache: Shared project cache for old-imagery responses.

    Returns:
        WGS84 GeoDataFrame with one release-pinned selection per area.
    """
    if max_footprints <= 0:
        raise ValueError("max_footprints must be greater than zero")
    if not (0 <= zoom <= PROVIDER_MAX_ZOOM["esri"]):
        raise ValueError(
            f"zoom must be in [0, {PROVIDER_MAX_ZOOM['esri']}]"
        )
    display_date = _capture_date(displayed_at)
    selected_areas = prepare_areas(
        areas,
        area_id_column=area_id_column,
    )
    mosaic = old_imagery.esri_mosaic_as_of(
        selected_areas.geometry.iloc[0],
        zoom,
        as_of=display_date,
        cache_dir=_cache_directory(cache),
        max_footprints=max_footprints,
    )
    release_id = str(mosaic.attrs["release_id"])
    release_date = pd.Timestamp(
        mosaic.attrs["release_date"]
    ).date().isoformat()
    release_title = str(mosaic.attrs["release_title"])
    rows = [
        {
            "area_id": str(area.area_id),
            "selection_semantics": DISPLAYED_AS_OF,
            "displayed_at": display_date,
            "release_date": release_date,
            "publication_date": release_date,
            "wayback_release": release_title,
            "layer_identifier": release_id,
            "source_uri": SOURCE_URI,
            "capture_date": None,
            "capture_date_semantics": "mixed-or-unknown",
            "zoom": zoom,
            "old_imagery_revision": OLD_IMAGERY_REVISION,
            "geometry": area.geometry,
        }
        for area in selected_areas.itertuples(index=False)
    ]
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=4326)


def _buffer_query_geometry(geometry, padding_m: float):
    """Buffer one WGS84 polygon in its local UTM CRS."""
    if padding_m == 0:
        return geometry
    frame = gpd.GeoDataFrame(
        {"geometry": [geometry]},
        geometry="geometry",
        crs=4326,
    )
    metric_crs = frame.estimate_utm_crs()
    if metric_crs is None:
        raise ValueError("could not determine a local UTM CRS for query padding")
    buffered = frame.to_crs(metric_crs).geometry.iloc[0].buffer(padding_m)
    return gpd.GeoSeries([buffered], crs=metric_crs).to_crs(4326).iloc[0]


def find_esri_mosaic_footprints(
    areas: gpd.GeoDataFrame,
    *,
    displayed_at: str,
    zoom: int = 17,
    area_id_column: str = "area_id",
    query_padding_m: float = 40.0,
    max_footprints: int = 500,
    cache: Cache | None = None,
) -> gpd.GeoDataFrame:
    """Map capture-date footprints in one visible Esri snapshot per area.

    Each input polygon is buffered in a local UTM CRS before querying. This
    prevents clipping at the selected-area edge from hiding a nearby source
    imagery seam. Returned geometries remain clipped to the padded query area;
    callers must intersect them with their authoritative project coverage.

    Args:
        areas: Polygon areas with stable identifiers.
        displayed_at: Date whose visible Esri basemap state should be mapped.
        zoom: Scale-dependent Esri mosaic zoom.
        area_id_column: Input column containing stable area identifiers.
        query_padding_m: Outward metric padding applied only to the query.
        max_footprints: Maximum source footprints accepted for one area.
        cache: Shared project cache for old-imagery responses.

    Returns:
        WGS84 rows keyed by area, capture date, release and zoom. Geometry is
        the real Esri capture footprint clipped to the padded query area.
    """
    if query_padding_m < 0:
        raise ValueError("query_padding_m must be non-negative")
    if max_footprints <= 0:
        raise ValueError("max_footprints must be greater than zero")
    if not (0 <= zoom <= PROVIDER_MAX_ZOOM["esri"]):
        raise ValueError(
            f"zoom must be in [0, {PROVIDER_MAX_ZOOM['esri']}]"
        )
    display_date = _capture_date(displayed_at)
    selected_areas = prepare_areas(
        areas,
        area_id_column=area_id_column,
    )
    rows: list[dict[str, object]] = []
    cache_dir = _cache_directory(cache)
    for area in selected_areas.itertuples(index=False):
        query_geometry = _buffer_query_geometry(
            area.geometry,
            query_padding_m,
        )
        mosaic = old_imagery.esri_mosaic_as_of(
            query_geometry,
            zoom,
            as_of=display_date,
            cache_dir=cache_dir,
            max_footprints=max_footprints,
        )
        release_id = str(mosaic.attrs["release_id"])
        release_date = pd.Timestamp(
            mosaic.attrs["release_date"]
        ).date().isoformat()
        release_title = str(mosaic.attrs["release_title"])
        for footprint in mosaic.itertuples(index=False):
            rows.append({
                "area_id": str(area.area_id),
                "displayed_at": display_date,
                "capture_date": pd.Timestamp(footprint.capture_date).normalize(),
                "release_id": release_id,
                "release_date": release_date,
                "release_title": release_title,
                "imagery_zoom": int(footprint.zoom),
                "area_fraction": float(footprint.area_fraction),
                "source_provider": getattr(footprint, "source_provider", None),
                "source_description": getattr(
                    footprint, "source_description", None
                ),
                "source_resolution_m": getattr(
                    footprint, "source_resolution_m", None
                ),
                "source_accuracy_m": getattr(
                    footprint, "source_accuracy_m", None
                ),
                "source_min_map_level": getattr(
                    footprint, "min_map_level", None
                ),
                "source_max_map_level": getattr(
                    footprint, "max_map_level", None
                ),
                "query_padding_m": float(query_padding_m),
                "old_imagery_version": old_imagery.__version__,
                "old_imagery_revision": OLD_IMAGERY_REVISION,
                "geometry": footprint.geometry,
            })
    columns = [
        "area_id",
        "displayed_at",
        "capture_date",
        "release_id",
        "release_date",
        "release_title",
        "imagery_zoom",
        "area_fraction",
        "source_provider",
        "source_description",
        "source_resolution_m",
        "source_accuracy_m",
        "source_min_map_level",
        "source_max_map_level",
        "query_padding_m",
        "old_imagery_version",
        "old_imagery_revision",
        "geometry",
    ]
    result = gpd.GeoDataFrame(
        rows if rows else {column: [] for column in columns},
        columns=columns,
        geometry="geometry",
        crs=4326,
    )
    result["capture_date"] = pd.to_datetime(
        result["capture_date"], errors="coerce"
    ).astype("datetime64[ns]")
    return result


def esri_release_metadata(
    release_id: str,
    *,
    cache: Cache | None = None,
) -> dict[str, str]:
    """Resolve one exact Wayback release ID from the catalogue.

    Args:
        release_id: Stable Wayback release identifier such as ``WB_2024_R05``.
        cache: Shared project cache for the Wayback release catalogue.

    Returns:
        Release ID, publication date, and catalogue title.
    """
    requested = str(release_id).strip()
    if not requested:
        raise ValueError("release_id must not be empty")
    releases = old_imagery.esri_wayback_releases(
        cache_dir=_cache_directory(cache)
    )
    matched = releases.loc[releases.release_id.astype(str).eq(requested)]
    if len(matched) != 1:
        raise ValueError(
            f"Wayback catalogue contains {len(matched)} rows for exact release "
            f"{requested!r}"
        )
    row = matched.iloc[0]
    return {
        "release_id": requested,
        "release_date": pd.Timestamp(row.release_date).date().isoformat(),
        "release_title": str(row.release_title),
    }


def find_esri_mosaic_footprints_for_release(
    areas: gpd.GeoDataFrame,
    *,
    release_id: str,
    zoom: int = 17,
    area_id_column: str = "area_id",
    query_padding_m: float = 40.0,
    max_footprints: int = 500,
    cache: Cache | None = None,
) -> gpd.GeoDataFrame:
    """Map capture footprints for one explicitly pinned Wayback release.

    ``old-imagery`` selects mosaics by visible date, so the exact release is
    first resolved from the Wayback catalogue. The returned mosaic must match
    the requested stable ID; catalogue or as-of ambiguity is a hard error.

    Args:
        areas: Polygon areas with stable identifiers.
        release_id: Exact stable Wayback release identifier.
        zoom: Scale-dependent Esri mosaic zoom.
        area_id_column: Input column containing stable area identifiers.
        query_padding_m: Outward metric padding applied only to the query.
        max_footprints: Maximum source footprints accepted for one area.
        cache: Shared project cache for old-imagery responses.

    Returns:
        WGS84 capture-date footprint rows for the exact requested release.
    """
    release = esri_release_metadata(release_id, cache=cache)
    footprints = find_esri_mosaic_footprints(
        areas,
        displayed_at=release["release_date"],
        zoom=zoom,
        area_id_column=area_id_column,
        query_padding_m=query_padding_m,
        max_footprints=max_footprints,
        cache=cache,
    )
    actual = sorted(set(footprints.release_id.astype(str)))
    if actual != [release["release_id"]]:
        raise RuntimeError(
            f"Wayback exact-release mismatch: requested {release['release_id']!r} "
            f"but resolved {actual!r}"
        )
    return footprints


def resolve_task_metadata(
    tasks: gpd.GeoDataFrame,
    *,
    zoom: int = 19,
    workers: int = 8,
    max_footprints: int = 500,
    cache: Cache | None = None,
) -> gpd.GeoDataFrame:
    """Resolve pinned-release Esri metadata for dated HOT tasks.

    ``zoom`` is the requested imagery zoom. Esri's min/max map levels are
    retained as provenance and never change it.

    Args:
        tasks: HOT task rows containing imagery, image date, project ID, task
            ID, pinned Wayback release label, and geometry.
        zoom: Requested old-imagery download zoom.
        workers: Maximum concurrent release-footprint queries.
        max_footprints: Safety limit passed to ``esri_mosaic_as_of``.
        cache: Shared project cache for old-imagery responses.

    Returns:
        WGS84 copy enriched with release ID and source metadata.

    Raises:
        ValueError: If tasks are invalid, non-Esri, or cannot be matched to
            their recorded capture date in the pinned release.
    """
    required = {
        "project_id",
        "task_id",
        "image_date",
        "imagery",
        "wayback_release",
        "geometry",
    }
    missing = sorted(required.difference(tasks.columns))
    if missing:
        raise ValueError(f"task table lacks columns: {missing}")
    if tasks.empty:
        raise ValueError("tasks must contain at least one row")
    if tasks.crs is None:
        raise ValueError("tasks must have a CRS")
    if not tasks.imagery.astype(str).str.startswith("Esri").all():
        raise ValueError(
            "only Esri HOT imagery is supported; custom TMS acquisition was removed"
        )
    if pd.to_datetime(tasks.image_date, errors="coerce").isna().any():
        raise ValueError("undated Esri tasks are not accepted")
    if not (0 <= int(zoom) <= PROVIDER_MAX_ZOOM["esri"]):
        raise ValueError(
            f"zoom must be in [0, {PROVIDER_MAX_ZOOM['esri']}]"
        )
    if workers <= 0 or max_footprints <= 0:
        raise ValueError("workers and max_footprints must be greater than zero")

    result = tasks.to_crs(4326).copy()
    result["source_zoom"] = int(zoom)
    result["source_zoom_method"] = "old-imagery-requested"
    result["source_resolution_m"] = np.nan
    result["source_accuracy_m"] = np.nan
    result["source_provider"] = ""
    result["source_description"] = ""
    result["source_min_map_level"] = pd.array([None] * len(result), dtype="Int64")
    result["source_max_map_level"] = pd.array([None] * len(result), dtype="Int64")
    result["release_id"] = ""
    groups = []
    for (project_id, release_label), group in result.groupby(
        ["project_id", "wayback_release"], sort=True
    ):
        groups.append((
            int(project_id),
            str(release_label),
            group.index.tolist(),
            unary_union(group.geometry.tolist()),
        ))
    cache_dir = _cache_directory(cache)

    def query(item):
        project_id, release_label, indices, geometry = item
        requested_release_date = release_date_from_label(release_label)
        mosaic = old_imagery.esri_mosaic_as_of(
            geometry,
            int(zoom),
            as_of=requested_release_date,
            cache_dir=cache_dir,
            max_footprints=max_footprints,
        )
        resolved_release_date = pd.Timestamp(
            mosaic.attrs["release_date"]
        ).date().isoformat()
        if resolved_release_date != requested_release_date:
            raise ValueError(
                f"Wayback catalogue lacks exact release {requested_release_date} "
                f"for project {project_id}; old-imagery resolved "
                f"{resolved_release_date}"
            )
        return indices, str(mosaic.attrs["release_id"]), mosaic

    resolved = []
    with ThreadPoolExecutor(max_workers=min(workers, len(groups))) as pool:
        resolved.extend(pool.map(query, groups))

    unmatched = []
    for indices, release_id, mosaic in resolved:
        for index in indices:
            task = result.loc[index]
            capture_date = pd.Timestamp(task.image_date).normalize()
            same_date = mosaic[
                pd.to_datetime(mosaic.capture_date).dt.normalize().eq(capture_date)
            ]
            center = task.geometry.centroid
            matches = same_date[same_date.geometry.covers(center)]
            method = "old-imagery-footprint"
            if matches.empty:
                distances = same_date.geometry.distance(center)
                if distances.empty or float(distances.min()) > 0.05:
                    unmatched.append((
                        int(task.project_id),
                        int(task.task_id),
                        capture_date.date().isoformat(),
                    ))
                    continue
                selected = same_date.loc[distances.idxmin()]
                method = "old-imagery-nearest-same-capture"
            else:
                selected = matches.sort_values(
                    "area_fraction", ascending=False
                ).iloc[0]
            result.at[index, "source_zoom_method"] = method
            result.at[index, "source_resolution_m"] = selected.get(
                "source_resolution_m"
            )
            result.at[index, "source_accuracy_m"] = selected.get(
                "source_accuracy_m"
            )
            provider = selected.get("source_provider")
            description = selected.get("source_description")
            min_level = selected.get("min_map_level")
            max_level = selected.get("max_map_level")
            result.at[index, "source_provider"] = (
                "" if pd.isna(provider) else str(provider)
            )
            result.at[index, "source_description"] = (
                "" if pd.isna(description) else str(description)
            )
            result.at[index, "source_min_map_level"] = (
                None if pd.isna(min_level) else int(min_level)
            )
            result.at[index, "source_max_map_level"] = (
                None if pd.isna(max_level) else int(max_level)
            )
            result.at[index, "release_id"] = release_id
    if unmatched:
        raise ValueError(
            "could not verify old-imagery metadata at the recorded capture "
            f"date (examples: {unmatched[:5]})"
        )
    return result


def _tile_bounds_3857(x: int, y: int, zoom: int) -> tuple[float, float, float, float]:
    width = 2.0 * WEB_MERCATOR_LIMIT / (1 << zoom)
    left = -WEB_MERCATOR_LIMIT + x * width
    right = left + width
    top = WEB_MERCATOR_LIMIT - y * width
    bottom = top - width
    return left, bottom, right, top


def download_tile_records(
    records: gpd.GeoDataFrame,
    *,
    cache: Cache | None = None,
    workers: int = 8,
) -> tuple[gpd.GeoDataFrame, list[dict]]:
    """Download unchanged release-pinned Esri JPEG tile records.

    Args:
        records: Web Mercator tile rows produced from metadata-resolved Esri
            tasks. Each row must include a stable ``release_id``.
        cache: Shared project cache for old-imagery responses and source JPEGs.
        workers: Maximum concurrent old-imagery calls.

    Returns:
        Successful records enriched with package provenance, local original-JPEG
        path, checksum, image format, and Esri source metadata, plus structured
        failures.

    Raises:
        ValueError: If the input schema, CRS, provider, or options are invalid.
    """
    required = {
        "imagery",
        "release_id",
        "zoom",
        "tile_x",
        "tile_y",
        "geometry",
    }
    missing = sorted(required.difference(records.columns))
    if missing:
        raise ValueError(f"tile record table lacks columns: {missing}")
    if records.crs is None:
        raise ValueError("tile records must have a CRS")
    if workers <= 0:
        raise ValueError("workers must be greater than zero")
    if not records.empty and not records.imagery.astype(str).str.startswith(
        "Esri"
    ).all():
        raise ValueError(
            "only Esri tile records are supported; custom TMS acquisition was removed"
        )

    cache_dir = _cache_directory(cache)
    root = (cache if cache is not None else default_cache()).namespace(
        "old-imagery-tiles"
    )

    def acquire(index_and_record):
        index, record = index_and_record
        zoom = int(record.zoom)
        tile_x = int(record.tile_x)
        tile_y = int(record.tile_y)
        release_id = str(record.release_id)
        if not release_id:
            raise ValueError(f"record {index} has no old-imagery release ID")
        destination = root / release_id / f"z{zoom}" / str(tile_x) / f"{tile_y}.jpg"
        metadata_path = destination.with_suffix(".metadata.json")

        if _original_esri_jpeg_is_valid(destination) and metadata_path.is_file():
            try:
                cached = json.loads(metadata_path.read_text())
                if (
                    cached["old_imagery_revision"] == OLD_IMAGERY_REVISION
                    and cached["release_id"] == release_id
                    and int(cached["zoom"]) == zoom
                    and int(cached["tile_x"]) == tile_x
                    and int(cached["tile_y"]) == tile_y
                    and cached["image_sha256"]
                    == hashlib.sha256(destination.read_bytes()).hexdigest()
                ):
                    return index, cached["record_metadata"]
            except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
                pass

        # A sub-pixel inset prevents a shared boundary from selecting the
        # neighbouring tile while retaining the complete provider tile.
        tile_geometry = gpd.GeoSeries(
            [box(*_tile_bounds_3857(tile_x, tile_y, zoom))],
            crs=3857,
        ).to_crs(4326).iloc[0].buffer(-1e-10)
        downloaded = old_imagery.download_tiles(
            tile_geometry,
            zoom,
            None,
            provider="esri",
            esri_wayback_release_id=release_id,
            cache_dir=cache_dir,
            max_tiles=1,
            include_metadata=True,
        )
        if len(downloaded) != 1:
            raise RuntimeError(
                f"old-imagery returned {len(downloaded)} tiles for "
                f"z{zoom}/{tile_x}/{tile_y}, expected one"
            )
        source_tile = downloaded[0]
        if (
            source_tile.tile_scheme != "WebMercatorQuad"
            or int(source_tile.zoom) != zoom
            or int(source_tile.column) != tile_x
            or int(source_tile.row) != tile_y
            or source_tile.release_id != release_id
        ):
            raise RuntimeError(
                "old-imagery returned a different source tile than requested: "
                f"{source_tile!r}"
            )
        if (
            source_tile.image_format.lower() != "jpeg"
            or source_tile.media_type.lower() != "image/jpeg"
        ):
            raise RuntimeError(
                "release-pinned Esri tile is not an original JPEG: "
                f"{source_tile.image_format!r} / {source_tile.media_type!r}"
            )
        _write_original_esri_jpeg(destination, source_tile.content)

        source = source_tile.source_metadata_at_center
        source_records = [] if source is None else [{
            "provider": source.provider,
            "description": source.description,
            "resolution_m": source.resolution_m,
            "accuracy_m": source.accuracy_m,
            "min_map_level": source.min_map_level,
            "max_map_level": source.max_map_level,
        }]
        digest = hashlib.sha256(source_tile.content).hexdigest()
        record_metadata = {
            "source_url": SOURCE_URI,
            "source_id": f"old-imagery-esri-{release_id}",
            "image_path": str(destination),
            "image_sha256": digest,
            "image_format": "jpeg",
            "image_media_type": "image/jpeg",
            "image_byte_size": len(source_tile.content),
            "actual_dates": (
                source_tile.capture_date_at_center.isoformat()
                if source_tile.capture_date_at_center is not None
                else ""
            ),
            "old_imagery_version": old_imagery.__version__,
            "old_imagery_revision": OLD_IMAGERY_REVISION,
            **_metadata_summary(source_records),
        }
        metadata_payload = {
            "old_imagery_revision": OLD_IMAGERY_REVISION,
            "release_id": release_id,
            "zoom": zoom,
            "tile_x": tile_x,
            "tile_y": tile_y,
            "image_sha256": digest,
            "record_metadata": record_metadata,
        }
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_work = metadata_path.with_suffix(".work.json")
        metadata_work.write_text(json.dumps(metadata_payload, sort_keys=True))
        metadata_work.replace(metadata_path)
        return index, record_metadata

    tile_keys = ["release_id", "zoom", "tile_x", "tile_y"]
    unique_records = records.drop_duplicates(tile_keys, keep="first")
    successes: dict[tuple[str, int, int, int], dict[str, object]] = {}
    failures: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(acquire, item): item[0]
            for item in unique_records.iterrows()
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                resolved_index, metadata = future.result()
                row = records.loc[resolved_index]
                key = (
                    str(row.release_id), int(row.zoom),
                    int(row.tile_x), int(row.tile_y),
                )
                successes[key] = metadata
            # A failed source tile is a structured omitted record; other tiles
            # should still complete and the caller receives the failure text.
            except Exception as error:  # noqa: BLE001
                row = records.loc[index]
                key = (
                    str(row.release_id), int(row.zoom),
                    int(row.tile_x), int(row.tile_y),
                )
                omitted = int((
                    records.release_id.astype(str).eq(key[0])
                    & records.zoom.astype(int).eq(key[1])
                    & records.tile_x.astype(int).eq(key[2])
                    & records.tile_y.astype(int).eq(key[3])
                ).sum())
                failures.append({
                    "record_index": int(index),
                    "records_omitted": omitted,
                    "error": str(error),
                })

    record_keys = [
        (str(row.release_id), int(row.zoom), int(row.tile_x), int(row.tile_y))
        for row in records.itertuples(index=False)
    ]
    keep = [key in successes for key in record_keys]
    kept = records.loc[keep].copy()
    kept_keys = [key for key, include in zip(record_keys, keep) if include]
    for column in (
        "source_url",
        "source_id",
        "image_path",
        "image_sha256",
        "image_format",
        "image_media_type",
        "image_byte_size",
        "actual_dates",
        "old_imagery_version",
        "old_imagery_revision",
        "source_metadata",
        "source_provider",
        "source_description",
        "source_resolution_m",
        "source_accuracy_m",
        "source_min_map_level",
        "source_max_map_level",
    ):
        kept[column] = [successes[key][column] for key in kept_keys]
    return kept.reset_index(drop=True), failures


def download_esri_imagery(
    selections: gpd.GeoDataFrame,
    output_dir: str | Path,
    *,
    confirm_displayed_as_of: bool = False,
    zoom: int = 17,
    overwrite: bool = False,
    target_crs: str | None = None,
    output_format: OutputFormat = "GTiff",
    license_name: str = DEFAULT_LICENSE_NOTE,
    max_tiles: int = 10_000,
    cache: Cache | None = None,
) -> gpd.GeoDataFrame:
    """Download Esri Wayback imagery selected by visible date.

    Selections from :func:`find_esri_imagery_as_of` are downloaded by stable
    upstream release ID. A release date is never treated as an imagery capture
    date.

    Args:
        selections: Displayed-as-of rows containing at least ``area_id``,
            ``displayed_at``, and ``geometry``.
        output_dir: Caller-owned root directory for downloaded imagery.
        confirm_displayed_as_of: Must be true to acknowledge that selection is
            by published Esri basemap state rather than one capture date.
        zoom: Native Web Mercator tile zoom.
        overwrite: Redownload and replace valid existing outputs when true.
        target_crs: Optional output CRS. Omit to retain EPSG:3857.
        output_format: ``"GTiff"`` or ``"COG"``.
        license_name: Imagery-provider terms note for the manifest.
        max_tiles: Safety limit for one mosaic.
        cache: Shared project cache for old-imagery responses.

    Returns:
        Asset manifest with one complete visible-date mosaic per selection.

    Raises:
        ValueError: If confirmation, selections, or options are invalid.
        RuntimeError: If old-imagery cannot produce a complete mosaic.
    """
    if not confirm_displayed_as_of:
        raise ValueError(
            "displayed-as-of download requires "
            "confirm_displayed_as_of=True; use download_captures for "
            "capture-date imagery"
        )
    if max_tiles <= 0:
        raise ValueError("max_tiles must be greater than zero")
    if not (0 <= zoom <= PROVIDER_MAX_ZOOM["esri"]):
        raise ValueError(
            f"zoom must be in [0, {PROVIDER_MAX_ZOOM['esri']}]"
        )
    if output_format not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError("output_format must be 'GTiff' or 'COG'")
    required = {
        "area_id",
        "selection_semantics",
        "displayed_at",
        "layer_identifier",
        "geometry",
    }
    missing = sorted(required.difference(selections.columns))
    if missing:
        raise ValueError(f"display selections lack columns: {missing}")
    if selections.empty:
        raise ValueError("display selections must contain at least one row")
    if selections.crs is None:
        raise ValueError("display selections must have a CRS")
    if not selections.selection_semantics.eq(DISPLAYED_AS_OF).all():
        raise ValueError(
            "download_esri_imagery accepts only displayed-as-of selections"
        )

    cache_dir = _cache_directory(cache)
    output_crs = target_crs or PROVIDER_NATIVE_CRS["esri"]
    crs_token = output_crs.replace(":", "").replace("/", "_").lower()
    format_token = output_format.lower()
    records: list[dict[str, object]] = []
    for selection in selections.to_crs(4326).itertuples(index=False):
        displayed_at = pd.Timestamp(selection.displayed_at).date().isoformat()
        requested_release_id = str(
            getattr(selection, "layer_identifier", "") or ""
        )
        if not requested_release_id:
            raise ValueError(
                f"display selection {selection.area_id!r} has no stable "
                "layer_identifier"
            )
        recorded_selection_date = getattr(selection, "release_date", None)
        release_date = (
            pd.Timestamp(recorded_selection_date).date().isoformat()
            if recorded_selection_date is not None
            and not pd.isna(recorded_selection_date)
            else displayed_at
        )
        release_title = str(
            getattr(selection, "wayback_release", "") or ""
        )
        geometry_fingerprint = Cache.key(
            {"geometry_wkb": selection.geometry.normalize().wkb_hex}
        )[:16]
        destination = output_path(
            output_dir,
            "old-imagery",
            str(selection.area_id),
            (
                f"displayed-{displayed_at}_release-{release_date}_esri_"
                f"{crs_token}_{format_token}_z{zoom}_"
                f"aoi-{geometry_fingerprint}.tif"
            ),
        )

        actual_dates = ""
        tiles_total: int | None = None
        tiles_missing: int | None = None
        tiles_capture_date_unknown: int | None = None
        source_records: list[dict[str, object]] = []
        release_id = requested_release_id
        if overwrite or not _raster_is_valid(destination):
            try:
                with old_imagery.download(
                    selection.geometry,
                    zoom,
                    None,
                    provider="esri",
                    cache_dir=cache_dir,
                    max_tiles=max_tiles,
                    esri_wayback_release_id=requested_release_id,
                ) as source:
                    tags = source.tags()
                    release_id = str(
                        tags.get("esri_wayback_release_id", "")
                    )
                    if (
                        requested_release_id
                        and release_id != requested_release_id
                    ):
                        raise RuntimeError(
                            f"expected Esri release ID "
                            f"{requested_release_id}, got "
                            f"{release_id or 'no release ID tag'}"
                        )
                    release_date = str(
                        tags.get("esri_wayback_catalogue_date", "")
                    )
                    release_title = str(
                        tags.get("esri_wayback_release_title", "")
                    )
                    tiles_total = int(tags.get("tiles_total", 0))
                    tiles_missing = int(tags.get("tiles_missing", 0))
                    tiles_capture_date_unknown = int(
                        tags.get("tiles_capture_date_unknown", 0)
                    )
                    source_records = _source_metadata(tags)
                    if tiles_missing:
                        raise RuntimeError(
                            f"{tiles_missing} of {tiles_total} release tiles "
                            "were missing"
                        )
                    actual_dates = str(tags.get("dates", ""))
                    _write_dataset(
                        source,
                        destination,
                        target_crs=target_crs,
                        output_format=output_format,
                    )
                with rasterio.open(destination, "r+") as output:
                    output.update_tags(
                        DISPLAYED_AT=displayed_at,
                        SELECTION_SEMANTICS=DISPLAYED_AS_OF,
                        WAYBACK_RELEASE=release_title,
                        WAYBACK_RELEASE_DATE=release_date,
                        WAYBACK_RELEASE_ID=release_id,
                    )
            except Exception as error:
                raise RuntimeError(
                    f"old-imagery failed for {selection.area_id} Esri "
                    f"imagery visible on {displayed_at} z{zoom}"
                ) from error
        else:
            with rasterio.open(destination) as existing:
                tags = existing.tags()
            existing_release_id = (
                tags.get("esri_wayback_release_id")
                or tags.get("WAYBACK_RELEASE_ID")
            )
            if (
                requested_release_id
                and existing_release_id
                and existing_release_id != requested_release_id
            ):
                raise RuntimeError(
                    f"existing imagery has release ID "
                    f"{existing_release_id!r}, expected "
                    f"{requested_release_id!r}"
                )
            release_id = str(existing_release_id or requested_release_id)
            release_date = str(
                tags.get("esri_wayback_catalogue_date")
                or tags.get("WAYBACK_RELEASE_DATE")
                or release_date
            )
            release_title = str(
                tags.get("esri_wayback_release_title")
                or tags.get("WAYBACK_RELEASE")
                or release_title
            )
            actual_dates = str(tags.get("dates", ""))
            tiles_total = (
                int(tags["tiles_total"]) if "tiles_total" in tags else None
            )
            tiles_missing = (
                int(tags["tiles_missing"]) if "tiles_missing" in tags else None
            )
            tiles_capture_date_unknown = (
                int(tags["tiles_capture_date_unknown"])
                if "tiles_capture_date_unknown" in tags
                else None
            )
            source_records = _source_metadata(tags)

        record = {
            "area_id": str(selection.area_id),
            "source": "old-imagery",
            "product": "esri-wayback-release-mosaic",
            "data_kind": "optical-imagery",
            "time_label": displayed_at,
            "time_start": displayed_at,
            "time_end": displayed_at,
            "time_semantics": DISPLAYED_AS_OF,
            "publication_date": release_date,
            "native": target_crs is None,
            "path": destination,
            "source_uri": SOURCE_URI,
            "license": license_name,
            "size_bytes": destination.stat().st_size,
            "notes": (
                "Exact Esri Wayback publication selected by visible date; "
                "capture dates may be mixed or unknown."
            ),
            "geometry": selection.geometry,
            "selection_semantics": DISPLAYED_AS_OF,
            "displayed_at": displayed_at,
            "release_date": release_date,
            "wayback_release": release_title,
            "layer_identifier": release_id,
            "capture_date": None,
            "capture_date_semantics": "mixed-or-unknown",
            "actual_dates": actual_dates,
            "zoom": zoom,
            "provider": "esri",
            "crs": output_crs,
            "target_crs": target_crs,
            "output_format": output_format,
            "tiles_total": tiles_total,
            "tiles_missing": tiles_missing,
            "tiles_capture_date_unknown": tiles_capture_date_unknown,
            "client_version": old_imagery.__version__,
            "client_revision": OLD_IMAGERY_REVISION,
            "client_license": "GPL-3.0-only",
        }
        record.update(_metadata_summary(source_records))
        records.append(record)
    return asset_frame(records)


def download(
    areas: gpd.GeoDataFrame,
    output_dir: str | Path,
    *,
    start: str,
    end: str,
    min_zoom: int = 18,
    max_zoom: int = 21,
    area_id_column: str = "area_id",
    overwrite: bool = False,
    target_crs: str | None = None,
    output_format: OutputFormat = "GTiff",
    license_name: str = DEFAULT_LICENSE_NOTE,
    provider: Provider = "google",
    max_tiles: int = 10_000,
    cache: Cache | None = None,
) -> gpd.GeoDataFrame:
    """Find and download all complete captures in a date interval.

    Args:
        areas: Selected polygon areas with stable identifiers.
        output_dir: Caller-owned root directory for downloaded imagery.
        start: Inclusive capture-date lower bound.
        end: Inclusive capture-date upper bound.
        min_zoom: Coarsest tile zoom to inspect.
        max_zoom: Deepest tile zoom to inspect.
        area_id_column: Input column containing stable area identifiers.
        overwrite: Redownload and replace valid existing outputs when true.
        target_crs: Optional output CRS; omit to preserve the provider grid.
        output_format: ``"GTiff"`` or ``"COG"``.
        license_name: Imagery-provider terms note recorded in the manifest.
        provider: ``"google"`` or ``"esri"``.
        max_tiles: Safety limit for one availability or mosaic operation.
        cache: Shared project cache for old-imagery responses.

    Returns:
        Asset GeoDataFrame containing every complete capture in the interval.

    Raises:
        ValueError: If no complete capture is found or options are invalid.
        RuntimeError: If an exact-date mosaic cannot be downloaded or written.
    """
    captures = find_captures(
        areas,
        start=start,
        end=end,
        min_zoom=min_zoom,
        max_zoom=max_zoom,
        area_id_column=area_id_column,
        provider=provider,
        max_tiles=max_tiles,
        cache=cache,
    )
    if captures.empty:
        raise ValueError(
            f"no complete {provider} historical capture found from "
            f"{start} through {end}"
        )
    return download_captures(
        captures,
        output_dir,
        overwrite=overwrite,
        target_crs=target_crs,
        output_format=output_format,
        license_name=license_name,
        provider=provider,
        max_tiles=max_tiles,
        cache=cache,
    )


__all__ = [
    "DEFAULT_LICENSE_NOTE",
    "OLD_IMAGERY_REVISION",
    "SOURCE_URI",
    "TILE_PIXELS",
    "OutputFormat",
    "Provider",
    "download",
    "download_captures",
    "download_esri_imagery",
    "download_tile_records",
    "find_captures",
    "find_esri_imagery_as_of",
    "find_esri_mosaic_footprints",
    "release_date_from_label",
    "resolve_task_metadata",
]
