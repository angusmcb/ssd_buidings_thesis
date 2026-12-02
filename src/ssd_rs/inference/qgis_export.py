"""Build a spatially indexed GeoPackage for interactive HR prediction review."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import geopandas as gpd
import pyarrow.parquet as pq
import pyogrio

from ssd_rs.inference.hr_hot import sha256

BUILDING_LAYER = "building_polygons_regularized"
PATCH_LAYER = "patch_predictions"
CAPTURE_LAYER = "capture_date_polygons"
QGIS_EXPORT_VERSION = 1


def _read_geoparquet_row_group(
    parquet_file: pq.ParquetFile, row_group: int, crs: int
) -> gpd.GeoDataFrame:
    frame = parquet_file.read_row_group(row_group).to_pandas()
    geometry = gpd.GeoSeries.from_wkb(frame.pop("geometry"), crs=crs)
    return gpd.GeoDataFrame(frame, geometry=geometry, crs=crs)


def export_qgis_geopackage(
    building_path: Path,
    patch_path: Path,
    source_geopackage: Path,
    output_path: Path,
) -> dict:
    """Stream predictions and source dates into an indexed QGIS GeoPackage."""
    building_path = building_path.resolve()
    patch_path = patch_path.resolve()
    source_geopackage = source_geopackage.resolve()
    capture_footprints = source_geopackage.with_name(
        f"{source_geopackage.stem}-capture-footprints.gpkg"
    )
    if not capture_footprints.is_file():
        raise FileNotFoundError(f"capture-date footprints not found: {capture_footprints}")
    output_path = output_path.resolve()
    manifest_path = output_path.with_suffix(".manifest.json")
    source_hashes = {
        "building_polygons_sha256": sha256(building_path),
        "patch_predictions_sha256": sha256(patch_path),
        "source_geopackage_sha256": sha256(source_geopackage),
        "capture_footprints_sha256": sha256(capture_footprints),
    }
    if output_path.is_file() and manifest_path.is_file():
        completed = json.loads(manifest_path.read_text())
        if (
            completed.get("version") == QGIS_EXPORT_VERSION
            and all(completed.get(key) == value for key, value in source_hashes.items())
        ):
            return completed
        raise ValueError("existing QGIS export has different provenance")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".part.gpkg")
    temporary.unlink(missing_ok=True)
    parquet_file = pq.ParquetFile(building_path)
    building_rows = 0
    try:
        for row_group in range(parquet_file.num_row_groups):
            frame = _read_geoparquet_row_group(parquet_file, row_group, 32636)
            pyogrio.write_dataframe(
                frame,
                temporary,
                layer=BUILDING_LAYER,
                driver="GPKG",
                append=row_group > 0,
                use_arrow=True,
                layer_options={"SPATIAL_INDEX": "YES"},
            )
            building_rows += len(frame)
            print(f"wrote {building_rows:,} indexed building features", flush=True)

        patches = gpd.read_parquet(patch_path)
        pyogrio.write_dataframe(
            patches,
            temporary,
            layer=PATCH_LAYER,
            driver="GPKG",
            use_arrow=True,
            layer_options={"SPATIAL_INDEX": "YES"},
        )
        capture_dates = gpd.read_file(
            capture_footprints, layer=CAPTURE_LAYER, engine="pyogrio"
        ).to_crs(32636)
        pyogrio.write_dataframe(
            capture_dates,
            temporary,
            layer=CAPTURE_LAYER,
            driver="GPKG",
            use_arrow=True,
            layer_options={"SPATIAL_INDEX": "YES"},
        )
        internal_config = {
            "format": "ssd-rs-hr-hot-qgis-geopackage",
            "version": QGIS_EXPORT_VERSION,
            "building_layer": BUILDING_LAYER,
            "patch_layer": PATCH_LAYER,
            "capture_date_layer": CAPTURE_LAYER,
            "building_rows": building_rows,
            "patch_rows": len(patches),
            "capture_date_rows": len(capture_dates),
            **source_hashes,
        }
        with sqlite3.connect(temporary) as connection:
            connection.execute(
                "CREATE TABLE ssd_rs_manifest (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            connection.execute(
                "INSERT INTO ssd_rs_manifest VALUES ('config', ?)",
                (json.dumps(internal_config, sort_keys=True),),
            )
            connection.execute(
                f"CREATE INDEX idx_{BUILDING_LAYER}_key "
                f"ON {BUILDING_LAYER}(patch_name, component_index)"
            )
            connection.execute("ANALYZE")
            connection.execute("PRAGMA optimize")
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)

    result = {
        **internal_config,
        "output": str(output_path),
        "output_sha256": sha256(output_path),
        "crs": "EPSG:32636",
        "spatial_indexes": {
            BUILDING_LAYER: f"rtree_{BUILDING_LAYER}_geom",
            PATCH_LAYER: f"rtree_{PATCH_LAYER}_geom",
            CAPTURE_LAYER: f"rtree_{CAPTURE_LAYER}_geom",
        },
    }
    temporary_manifest = manifest_path.with_suffix(".part.json")
    temporary_manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary_manifest.replace(manifest_path)
    return result
