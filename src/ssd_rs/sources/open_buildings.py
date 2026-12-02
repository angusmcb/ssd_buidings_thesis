"""Google Open Buildings polygon and Temporal products."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import geopandas as gpd
import pandas as pd
import pyproj
import rasterio
from google.auth import credentials
from google.cloud import storage
from rasterio.mask import mask
from rasterio.features import geometry_mask
from rasterio.merge import merge
from rasterio.transform import Affine
from s2sphere import LatLng, LatLngRect, RegionCoverer
from shapely.geometry import Polygon, mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform

from ssd_rs.cache import Cache, default_cache
from ssd_rs.assets import (
    asset_frame,
    file_metadata,
    output_path,
    prepare_areas,
)

TEMPORAL_BUCKET = "open-buildings-temporal-data"
TEMPORAL_VERSION = "v1"
POLYGON_BUCKET = "open-buildings-data"
POLYGON_VERSION = "v3"
GCS_HTTPS_ROOT = "https://storage.googleapis.com"
TemporalJob = tuple[str, BaseGeometry, dict[str, Any] | list[dict[str, Any]]]


def _anonymous_storage_client() -> storage.Client:
    return storage.Client(credentials=credentials.AnonymousCredentials())


def _s2_covering_tokens(
    geometry: BaseGeometry,
    level: int,
) -> list[str]:
    minx, miny, maxx, maxy = geometry.bounds
    region = LatLngRect.from_point_pair(
        LatLng.from_degrees(miny, minx),
        LatLng.from_degrees(maxy, maxx),
    )
    coverer = RegionCoverer()
    coverer.min_level = coverer.max_level = level
    coverer.max_cells = 1_000_000
    return sorted(cell.to_token() for cell in coverer.get_covering(region))


def _gs_to_https(uri: str) -> str:
    if not uri.startswith("gs://"):
        return uri
    parsed = urlparse(uri)
    return f"{GCS_HTTPS_ROOT}/{parsed.netloc}/{parsed.path.lstrip('/')}"


def raster_is_valid(path: Path) -> bool:
    """Check whether an existing raster can safely be reused.

    Args:
        path: Candidate raster path.

    Returns:
        ``True`` when the file is non-empty, readable, georeferenced, and has
        positive dimensions and at least one band.
    """
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with rasterio.open(path) as dataset:
            return (
                dataset.width > 0
                and dataset.height > 0
                and dataset.count > 0
                and dataset.crs is not None
            )
    except (OSError, rasterio.errors.RasterioError):
        return False


def _temporal_crop_name(
    source_name: str,
    geometry: BaseGeometry,
) -> tuple[str, str]:
    """Return an AOI-addressed crop filename and its geometry fingerprint."""
    fingerprint = hashlib.sha256(
        geometry.normalize().wkb
    ).hexdigest()[:16]
    source_path = Path(source_name)
    filename = (
        f"{source_path.stem}--aoi-{fingerprint}"
        f"{source_path.suffix}"
    )
    return filename, fingerprint


def _manifest_sources(
    blob: storage.Blob,
    cache: Cache,
) -> list[dict[str, Any]]:
    key = cache.key({"bucket": blob.bucket.name, "name": blob.name})
    manifest = cache.get_json(
        "open-buildings",
        f"temporal-manifest-{key}",
        lambda: json.loads(blob.download_as_bytes()),
    )
    records = []
    for tileset in manifest["tilesets"]:
        for source in tileset["sources"]:
            affine = source["affineTransform"]
            source_transform = (
                Affine.translation(affine["translateX"], affine["translateY"])
                * Affine.scale(affine["scaleX"], affine["scaleY"])
            )
            width = source["dimensions"]["width"]
            height = source["dimensions"]["height"]
            corners = [
                source_transform * point
                for point in [(0, 0), (width, 0), (width, height), (0, height)]
            ]
            records.append({
                "uri": manifest["uriPrefix"] + source["uris"][0],
                "crs": tileset["crs"],
                "footprint": Polygon(corners),
            })
    return records


def _temporal_sources(
    geometry: BaseGeometry,
    years: list[int],
    cache: Cache,
) -> list[dict[str, Any]]:
    bucket = _anonymous_storage_client().bucket(TEMPORAL_BUCKET)
    matches = []
    for token in _s2_covering_tokens(geometry, 2):
        prefix = f"{TEMPORAL_VERSION}/manifests/{token}_"
        for blob in bucket.list_blobs(prefix=prefix):
            year = next(
                (year for year in years if f"_{year}_" in blob.name),
                None,
            )
            if year is None:
                continue
            for record in _manifest_sources(blob, cache):
                to_native = pyproj.Transformer.from_crs(
                    4326,
                    record["crs"],
                    always_xy=True,
                ).transform
                if record["footprint"].intersects(
                    transform(to_native, geometry)
                ):
                    matches.append({**record, "year": year})
    unique = {record["uri"]: record for record in matches}
    return sorted(
        unique.values(),
        key=lambda record: (record["year"], record["uri"]),
    )


def download_temporal(
    areas: gpd.GeoDataFrame,
    output_dir: str | Path,
    *,
    years: Iterable[int] = range(2016, 2024),
    workers: int = 4,
    area_id_column: str = "area_id",
    cache: Cache | None = None,
    flat_output: bool = False,
) -> gpd.GeoDataFrame:
    """Window-read native stored-resolution OBT COGs for selected locations.

    Crops follow the source pixel grid and are never reprojected or resampled.
    Their filenames include an AOI-geometry fingerprint, so a completed crop
    is reused only when the selected geometry is unchanged. Temporary
    ``.part`` files and raster validation make interruption safe.

    Args:
        areas: Selected polygon download areas with stable identifiers.
        output_dir: Caller-owned root directory for downloaded artifacts.
        years: OBT v1 epochs to acquire, from 2016 through 2023.
        workers: Maximum concurrent source-window reads.
        area_id_column: Input column containing stable area identifiers.
        cache: Shared source cache for manifests and discovery metadata.
        flat_output: Write directly to output_dir as <area_id>_<year>.tif,
            preserving the input identifier's case. Multiple source tiles on the
            same pixel grid are mosaicked without interpolation.

    Returns:
        Asset GeoDataFrame with one row per native-grid raster fragment, area,
        and year.

    Raises:
        ValueError: If any requested year is outside 2016 through 2023.
        RuntimeError: If a completed temporary raster fails validation.
    """
    store = cache if cache is not None else default_cache()
    if workers <= 0:
        raise ValueError("workers must be greater than zero")
    selected_areas = prepare_areas(areas, area_id_column=area_id_column)
    years = sorted(set(int(year) for year in years))
    if not set(years).issubset(range(2016, 2024)):
        raise ValueError("Open Buildings Temporal v1 years are 2016 through 2023")
    jobs = []
    area_names = dict(zip(selected_areas.area_id, areas[
        area_id_column if area_id_column in areas else "location_id"
    ].astype(str)))
    for area in selected_areas.itertuples(index=False):
        for source in _temporal_sources(area.geometry, years, store):
            jobs.append((area.area_id, area.geometry, source))
    if flat_output:
        grouped = {}
        for area_id, geometry, source in jobs:
            grouped.setdefault((area_id, source["year"]), (area_id, geometry, []))[2].append(source)
        jobs = list(grouped.values())
        if any(Path(name).name != name or name in {".", ".."} for name in area_names.values()):
            raise ValueError("Flat output area identifiers must be plain filenames")

    def fetch(job: TemporalJob) -> dict[str, object]:
        area_id, geometry, source_records = job
        source_records = source_records if flat_output else [source_records]
        source_record = source_records[0]
        url = _gs_to_https(source_record["uri"])
        source_name = Path(urlparse(url).path).name
        crop_name, area_fingerprint = _temporal_crop_name(
            source_name,
            geometry,
        )
        if flat_output:
            destination_path = Path(output_dir).expanduser().resolve() / (
                f"{area_names[area_id]}_{source_record['year']}.tif"
            )
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            if raster_is_valid(destination_path):
                with rasterio.open(destination_path) as existing:
                    if existing.tags().get("SSD_RS_AOI_FINGERPRINT") != area_fingerprint:
                        raise ValueError(f"Existing crop has different bounds: {destination_path}")
        else:
            destination_path = output_path(
                output_dir,
                "open-buildings-temporal-v1",
                area_id,
                str(source_record["year"]),
                crop_name,
            )
        partial_path = destination_path.with_suffix(
            destination_path.suffix + ".part"
        )
        if not raster_is_valid(destination_path):
            destination_path.unlink(missing_ok=True)
            partial_path.unlink(missing_ok=True)
            with rasterio.Env(
                GDAL_HTTP_MULTIRANGE="YES",
                GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
            ):
                with ExitStack() as stack:
                    sources = [
                        stack.enter_context(rasterio.open(_gs_to_https(record["uri"])))
                        for record in source_records
                    ]
                    source = sources[0]
                    to_native = pyproj.Transformer.from_crs(
                        4326,
                        source.crs,
                        always_xy=True,
                    ).transform
                    native_geometry = transform(to_native, geometry)
                    if len(sources) == 1:
                        data, output_transform = mask(
                            source, [mapping(native_geometry)], crop=True, filled=True,
                        )
                    else:
                        for fragment in sources[1:]:
                            column, row = ~source.transform * (
                                fragment.transform.c, fragment.transform.f
                            )
                            if (
                                fragment.crs != source.crs
                                or fragment.transform.a != source.transform.a
                                or fragment.transform.e != source.transform.e
                                or fragment.transform.b != 0 or fragment.transform.d != 0
                                or abs(column - round(column)) > 1e-6
                                or abs(row - round(row)) > 1e-6
                            ):
                                raise ValueError("Source tiles must share a native pixel grid for flat output")
                        data, output_transform = merge(
                            sources, bounds=native_geometry.bounds,
                            target_aligned_pixels=True,
                            nodata=source.nodata if source.nodata is not None else float("nan"),
                        )
                        outside = geometry_mask(
                            [mapping(native_geometry)], out_shape=data.shape[1:],
                            transform=output_transform,
                        )
                        data[:, outside] = source.nodata if source.nodata is not None else 0
                    profile = source.profile.copy()
                    if len(sources) > 1 and source.nodata is None:
                        profile["nodata"] = float("nan")
                        data[:, outside] = float("nan")
                    # Source block dimensions may be invalid for a small crop
                    # (GeoTIFF tiled blocks must be multiples of 16). Let GDAL
                    # choose suitable output block sizes.
                    profile.pop("blockxsize", None)
                    profile.pop("blockysize", None)
                    profile.update(
                        driver="GTiff",
                        width=data.shape[2],
                        height=data.shape[1],
                        transform=output_transform,
                        tiled=True,
                        compress="ZSTD",
                        predictor=3 if data.dtype.kind == "f" else 2,
                        BIGTIFF="IF_SAFER",
                    )
                    with rasterio.open(
                        partial_path,
                        "w",
                        **profile,
                    ) as output:
                        output.write(data)
                        output.update_tags(
                            **source.tags(),
                            SSD_RS_AOI_FINGERPRINT=area_fingerprint,
                        )
                        for band in range(1, source.count + 1):
                            if source.descriptions[band - 1]:
                                output.set_band_description(
                                    band,
                                    source.descriptions[band - 1],
                                )
                    if not raster_is_valid(partial_path):
                        raise RuntimeError(
                            f"temporary raster failed validation: {partial_path}"
                        )
                    partial_path.replace(destination_path)
        return {
            "area_id": area_id,
            "source": "open-buildings-temporal-v1",
            "product": "building-signals",
            "data_kind": "probability-raster",
            "time_label": str(source_record["year"]),
            "time_start": f"{source_record['year']}-01-01",
            "time_end": f"{source_record['year']}-12-31",
            "time_semantics": "annual-composite",
            "native": True,
            "path": destination_path,
            "source_uri": ";".join(record["uri"] for record in source_records),
            "license": "CC-BY-4.0 or ODbL-1.0",
            "size_bytes": destination_path.stat().st_size,
            "area_fingerprint": area_fingerprint,
            "notes": (
                "Stored 0.5 m pixels; effective model resolution about 4 m."
            ),
            "geometry": geometry,
        }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        records = list(executor.map(fetch, jobs))
    return asset_frame(records)


def _read_polygon_tile(
    token: str,
    cache: Cache,
) -> gpd.GeoDataFrame:
    url = (
        f"{GCS_HTTPS_ROOT}/{POLYGON_BUCKET}/{POLYGON_VERSION}/"
        f"polygons_s2_level_4_gzip/{token}_buildings.csv.gz"
    )
    path = cache.download(
        "open-buildings",
        f"v3-polygons-{token}",
        url,
        suffix=".csv.gz",
    )
    frame = pd.read_csv(path, compression="gzip")
    geometry_column = "geometry" if "geometry" in frame else "geometry_wkt"
    geometry = gpd.GeoSeries.from_wkt(frame.pop(geometry_column), crs=4326)
    return gpd.GeoDataFrame(frame, geometry=geometry, crs=4326)


def download_polygons(
    areas: gpd.GeoDataFrame,
    output_dir: str | Path,
    *,
    workers: int = 4,
    area_id_column: str = "area_id",
    cache: Cache | None = None,
) -> gpd.GeoDataFrame:
    """Download Open Buildings v3 polygons intersecting selected locations.

    Source S2 partitions are cached once. Selected geometries retain their
    original vertices and attributes; they are filtered but not clipped.

    Args:
        areas: Selected polygon download areas with stable identifiers.
        output_dir: Caller-owned root directory for downloaded artifacts.
        workers: Maximum concurrent partition downloads.
        area_id_column: Input column containing stable area identifiers.
        cache: Shared source cache for source partitions.

    Returns:
        Asset GeoDataFrame with one native polygon file per selected area.
    """
    store = cache if cache is not None else default_cache()
    if workers <= 0:
        raise ValueError("workers must be greater than zero")
    selected_areas = prepare_areas(areas, area_id_column=area_id_column)
    tokens = sorted({
        token
        for geometry in selected_areas.geometry
        for token in _s2_covering_tokens(geometry, 4)
    })
    with ThreadPoolExecutor(max_workers=workers) as executor:
        frames = list(executor.map(
            lambda token: _read_polygon_tile(token, store),
            tokens,
        ))
    candidates = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True),
        crs=4326,
    )
    records = []
    for area in selected_areas.itertuples(index=False):
        selected = candidates[candidates.intersects(area.geometry)].copy()
        destination = output_path(
            output_dir,
            "open-buildings-v3",
            area.area_id,
            "features.parquet",
        )
        selected.to_parquet(destination, index=False)
        records.append({
            "area_id": area.area_id,
            "source": "open-buildings-v3",
            "product": "building-polygons",
            "data_kind": "building-polygons",
            "time_label": "release-2023-05-30",
            "time_start": None,
            "time_end": None,
            "time_semantics": "imagery-date-varies",
            "publication_date": "2023-05-30",
            "native": True,
            "path": destination,
            "source_uri": (
                "gs://open-buildings-data/v3/polygons_s2_level_4_gzip/"
            ),
            "license": "CC-BY-4.0",
            "feature_count": len(selected),
            "notes": "Inference date is known; underlying imagery date varies.",
            "geometry": area.geometry,
            **file_metadata(destination),
        })
    return asset_frame(records)


__all__ = ["download_polygons", "download_temporal", "raster_is_valid"]
