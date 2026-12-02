"""ssd_rs: tukul-aware settlement & displacement monitoring for South Sudan.

Submodules are imported explicitly (e.g. ``from ssd_rs import s2_export``)
rather than eagerly here, so importing one does not pull in heavy or optional
dependencies (``ee``, ``geemap``, ``rasterio``) that a given environment may
not have installed.

Module map:
  config     — frozen grid + project constants (pure Python)
  gcs        — Cloud Storage client + parquet/bytes IO
  ee_setup   — Earth Engine + GCS setup, rate limiter, computePixels client
  eeutils    — general Earth Engine / Open Buildings helpers
  patches    — sample selection: the shared 1200 m rectangle grid
  s2_export  — Sentinel-2 imagery archive
  ob_export  — Open Buildings label archive
  sources    — selected-sample downloads, including historical imagery through
               the cross-platform old-imagery library

Subpackages:
  datasets   — portable Arrow datasets derived from the archive (incl. HOT/OSM
               and the HR imagery teacher)
  training   — the OBT student: config, sampling, data, model, loop, report
  inference  — national multi-year inference from raw public-GCS Sentinel-2
  viewer     — compact web products for the public displacement viewer
"""
__version__ = "0.1.0"
