"""Private, versioned archive of dated Esri Wayback tiles used by HOT tasks.

The archive is intentionally filesystem-only. Esri pixels must not be copied
to the project's potentially public GCS bucket unless redistribution and model
training rights are separately confirmed. Package-produced GeoTIFFs are content-addressed;
the GeoParquet record index retains the task coverage and full Wayback
provenance needed to reproduce or audit each use.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
from PIL import Image

from ssd_rs.cache import Cache, default_cache
from ssd_rs.sources import esri_ge_imagery

from . import hot_hr


FORMAT = "ssd-rs-private-esri-wayback-archive"
SCHEMA_VERSION = 2
TERMS_URL = "https://www.esri.com/en-us/legal/terms/full-master-agreement"


def _inspect_image(path: Path) -> tuple[str, int, int]:
    with Image.open(path) as image:
        image.verify()
        image_format = str(image.format or "binary").lower()
        width, height = image.size
    return image_format, int(width), int(height)


def _suffix(image_format: str) -> str:
    return {
        "jpeg": ".jpg",
        "png": ".png",
        "webp": ".webp",
        "tiff": ".tif",
    }.get(image_format, ".img")


def materialize_archive(
    acquired: gpd.GeoDataFrame,
    output_dir: Path,
    *,
    archive_name: str,
    failures: list[dict] | None = None,
) -> dict:
    """Copy successful source bytes into an atomic content-addressed archive."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"archive output already exists: {output_dir}")
    if acquired.empty:
        raise ValueError("no Esri Wayback records were acquired")
    if not acquired.imagery.astype(str).str.startswith("Esri").all():
        raise ValueError("private Esri archive received a non-Esri record")
    if pd.to_datetime(acquired.capture_date, errors="coerce").isna().any():
        raise ValueError("private Esri archive received an undated record")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(
        prefix=f".{archive_name}.part-", dir=output_dir.parent))
    rows = acquired.copy()
    object_metadata: dict[str, dict] = {}
    try:
        relative_paths = []
        byte_sizes = []
        formats = []
        widths = []
        heights = []
        for record in rows.itertuples():
            source = Path(record.image_path)
            payload_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            if payload_hash != str(record.image_sha256):
                raise ValueError(
                    f"source checksum changed for {record.record_id}: "
                    f"{payload_hash} != {record.image_sha256}")
            image_format, width, height = _inspect_image(source)
            relative = (
                Path("objects") / payload_hash[:2]
                / f"{payload_hash}{_suffix(image_format)}")
            destination = temporary / relative
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
            size = destination.stat().st_size
            object_metadata.setdefault(payload_hash, {
                "image_sha256": payload_hash,
                "object_path": relative.as_posix(),
                "byte_size": int(size),
                "image_format": image_format,
                "width": width,
                "height": height,
            })
            relative_paths.append(relative.as_posix())
            byte_sizes.append(int(size))
            formats.append(image_format)
            widths.append(width)
            heights.append(height)

        rows["object_path"] = relative_paths
        rows["byte_size"] = byte_sizes
        rows["image_format"] = formats
        rows["width"] = widths
        rows["height"] = heights
        rows = rows.drop(columns=["image_path"], errors="ignore")
        rows.to_parquet(temporary / "records.parquet", index=False)
        objects = pd.DataFrame(object_metadata.values()).sort_values(
            "image_sha256").reset_index(drop=True)
        objects.to_parquet(temporary / "objects.parquet", index=False)

        resolutions = pd.to_numeric(
            rows.source_resolution_m, errors="coerce").dropna()
        accuracies = pd.to_numeric(
            rows.source_accuracy_m, errors="coerce").dropna()
        manifest = {
            "format": FORMAT,
            "schema_version": SCHEMA_VERSION,
            "archive_name": archive_name,
            "private_imagery": True,
            "redistribution": "not-cleared",
            "model_training_rights": "confirm-with-esri-administrator",
            "terms_url": TERMS_URL,
            "native_tile_grid": "WebMercatorQuad",
            "tile_pixels": esri_ge_imagery.TILE_PIXELS,
            "record_uses": int(len(rows)),
            "unique_objects": int(len(objects)),
            "object_bytes": int(objects.byte_size.sum()),
            "projects": sorted(rows.project_id.unique().astype(int).tolist()),
            "capture_date_min": pd.Timestamp(
                rows.capture_date.min()).date().isoformat(),
            "capture_date_max": pd.Timestamp(
                rows.capture_date.max()).date().isoformat(),
            "wayback_releases": sorted(
                str(value) for value in rows.wayback_release.unique()),
            "source_providers": sorted(
                value for value in rows.source_provider.astype(str).unique()
                if value),
            "source_resolution_m_min": (
                float(resolutions.min()) if len(resolutions) else None),
            "source_resolution_m_max": (
                float(resolutions.max()) if len(resolutions) else None),
            "source_accuracy_m_min": (
                float(accuracies.min()) if len(accuracies) else None),
            "source_accuracy_m_max": (
                float(accuracies.max()) if len(accuracies) else None),
            "failed_records": sum(
                int(value.get("records_omitted", 1))
                for value in (failures or [])),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2))
        (temporary / "failures.json").write_text(
            json.dumps(failures or [], indent=2))
        temporary.replace(output_dir)
        return manifest
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def build_archive(
    tasks: gpd.GeoDataFrame,
    output_dir: Path,
    *,
    cache: Cache | None = None,
    archive_name: str = "esri-wayback-hot-v1",
    zoom: int = 19,
    edge_buffer_m: float = 1.0,
    metadata_workers: int = 12,
    download_workers: int = 16,
) -> dict:
    """Resolve, acquire and archive every dated Esri record in ``tasks``."""
    store = cache if cache is not None else default_cache()
    esri_tasks = tasks[
        tasks.imagery.astype(str).str.startswith("Esri")].copy()
    if esri_tasks.empty:
        raise ValueError("no Esri tasks found")
    if esri_tasks.image_date.isna().any():
        raise ValueError("undated Esri tasks are not accepted")
    esri_tasks = esri_ge_imagery.resolve_task_metadata(
        esri_tasks,
        zoom=zoom,
        workers=metadata_workers,
        cache=store,
    )
    records = hot_hr.build_tile_records(
        esri_tasks,
        zoom=zoom,
        edge_buffer_m=edge_buffer_m,
    )
    acquired, failures = esri_ge_imagery.download_tile_records(
        records,
        cache=store,
        workers=download_workers,
    )
    return materialize_archive(
        acquired, output_dir, archive_name=archive_name, failures=failures)


def verify_archive(path: Path) -> dict:
    """Verify schema, indexes, object hashes, image decoding and references."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if (manifest.get("format") != FORMAT
            or manifest.get("schema_version") != SCHEMA_VERSION):
        raise ValueError(f"unsupported Esri archive at {path}")
    records = gpd.read_parquet(path / "records.parquet")
    objects = pd.read_parquet(path / "objects.parquet")
    if len(records) != int(manifest["record_uses"]):
        raise ValueError("record count differs from manifest")
    if len(objects) != int(manifest["unique_objects"]):
        raise ValueError("object count differs from manifest")

    verified_bytes = 0
    known_paths = set()
    for record in objects.itertuples():
        object_path = path / record.object_path
        digest = hashlib.sha256(object_path.read_bytes()).hexdigest()
        if digest != record.image_sha256:
            raise ValueError(f"checksum mismatch: {record.object_path}")
        image_format, width, height = _inspect_image(object_path)
        if (image_format != record.image_format
                or width != record.width or height != record.height):
            raise ValueError(f"image metadata mismatch: {record.object_path}")
        verified_bytes += object_path.stat().st_size
        known_paths.add(record.object_path)
    missing = set(records.object_path) - known_paths
    if missing:
        raise ValueError(
            f"record index references missing objects: {sorted(missing)[:3]}")
    if verified_bytes != int(manifest["object_bytes"]):
        raise ValueError("verified object bytes differ from manifest")
    return {
        "record_uses": len(records),
        "unique_objects": len(objects),
        "verified_bytes": verified_bytes,
        "projects": sorted(records.project_id.unique().astype(int).tolist()),
        "capture_dates": sorted(
            pd.to_datetime(records.capture_date).dt.date.astype(str).unique()),
    }
