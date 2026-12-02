"""Server-side Earth Engine capture screening and one bounded spectral read."""
from datetime import date, timedelta
from functools import lru_cache
import json
import os

import ee
import numpy as np

from .l2a_demo import quality_bounds
from .mpc_l2a import L2A_BANDS, parse_product_identity

COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
SCOPES = ["https://www.googleapis.com/auth/earthengine"]
EE_BANDS = ["B" + band[1:].lstrip("0") if band != "B8A" else band for band in L2A_BANDS]


@lru_cache(maxsize=1)
def initialize():
    project = os.environ.get("EE_PROJECT", "earthengine-experiment")
    secret = os.environ.get("EE_CREDENTIALS_JSON")
    if secret:
        info = json.loads(secret)
        if info.get("type") == "service_account":
            from google.oauth2.service_account import Credentials
            credentials = Credentials.from_service_account_info(info, scopes=SCOPES)
        else:
            from google.oauth2.credentials import Credentials
            credentials = Credentials.from_authorized_user_info(info, scopes=SCOPES)
        ee.Initialize(credentials=credentials, project=project)
    else:
        # Local development can use the existing EE login or application defaults.
        try:
            ee.Initialize(project=project)
        except Exception:
            import google.auth
            credentials, _ = google.auth.default(scopes=SCOPES)
            ee.Initialize(credentials=credentials, project=project)
    ee.data.setDeadline(60000)


def spectral_validity(image):
    """Use the same all-band mask for selection and downloaded validity pixels."""
    return (image.select(EE_BANDS).mask().reduce(ee.Reducer.min()).toUint8()
            .unmask(0, sameFootprint=False).rename("valid"))


def select_captures(area, cutoff, progress):
    west, south, east, north = quality_bounds(area.read_bounds)
    cells = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Rectangle([x, y, x+1000, y+1000],
                                         proj=f"EPSG:{area.epsg}", geodesic=False))
        for x in range(west, east, 1000) for y in range(south, north, 1000)
    ])
    left, bottom, right, top = area.read_bounds
    read_region = ee.Geometry.Rectangle([left, bottom, right, top],
                                        proj=f"EPSG:{area.epsg}", geodesic=False)

    def quality(image):
        scl = image.select("SCL").unmask(0)
        bad = scl.remap([3, 8, 9, 10], [1, 1, 1, 1], 0).rename("bad")
        statistics = bad.addBands(scl.eq(0).rename("invalid")).reduceRegions(
            collection=cells, reducer=ee.Reducer.sum(),
            crs=f"EPSG:{area.epsg}", crsTransform=[20, 0, 0, 0, -20, 0])
        # 2500 native samples/cell: 12 bad samples round to 0%, 13 to 1%.
        clear = ee.Number(statistics.aggregate_max("bad")).lte(12).And(
            ee.Number(statistics.aggregate_max("invalid")).eq(0))
        return image.set("clear", clear)

    def coverage(image):
        minimum = spectral_validity(image).reduceRegion(
            reducer=ee.Reducer.min(), geometry=read_region,
            crs=f"EPSG:{area.epsg}", crsTransform=[10, 0, left, 0, -10, top])
        return image.set("complete", ee.Number(minimum.get("valid")).eq(1))

    collection = (ee.ImageCollection(COLLECTION)
                  .filterDate((cutoff-timedelta(days=365)).isoformat(), cutoff.isoformat())
                  # Published granules overlap their nominal 100 km cells.
                  # Let actual coverage choose the source, including neighbours.
                  .filterBounds(read_region)
                  .filter(ee.Filter.contains(leftField=".geo", rightValue=read_region))
                  .filter(ee.Filter.notNull(["PRODUCT_ID", "system:index"]))
                  .map(lambda image: image.set("capture_key",
                       ee.String(image.get("PRODUCT_ID")).slice(0, 26))))
    collection = collection.sort("PRODUCT_ID", False).sort("system:time_start", False)
    for prefix in (16, 32, 64, 128, 256, 512, 1024):
        progress(0.15, f"Earth Engine: screening the newest {prefix} captures…")
        complete = (collection.limit(prefix).map(quality).filter(ee.Filter.eq("clear", 1))
                    .map(coverage).filter(ee.Filter.eq("complete", 1)))
        # Deduplicate only AFTER coverage screening: an adjacent granule from
        # the same acquisition may cover the window when the first does not.
        selected = (ee.ImageCollection(complete.sort("PRODUCT_ID", False)
                                      .distinct(["capture_key"]))
                    .sort("system:time_start", False).limit(4))
        rows = selected.reduceColumns(ee.Reducer.toList(2),
                                      ["system:index", "PRODUCT_ID"]).get("list").getInfo()
        if len(rows) == 4:
            return sorted(rows, key=lambda row: parse_product_identity(row[1]).key.sensing,
                          reverse=True)
    raise ValueError(f"Found {len(rows)}/4 suitable captures in the previous year. "
                     "Try a smaller area, another location or another date.")


def prepare_imagery(area, target_day, progress=lambda fraction, description: None):
    cutoff = date.fromisoformat(target_day)
    if cutoff > date.today():
        raise ValueError("Choose today or an earlier target date.")
    progress(0, "Connecting to Earth Engine…")
    initialize()
    rows = select_captures(area, cutoff, progress)
    progress(0.65, "Downloading four harmonized captures from Earth Engine…")
    images = []
    for index, (asset, _) in enumerate(rows):
        image = ee.Image(f"{COLLECTION}/{asset}").select(EE_BANDS)
        bands = image.rename([f"capture_{index}_{band}" for band in L2A_BANDS]).toUint16()
        # Check masks separately: zero is a valid harmonized reflectance value.
        valid = spectral_validity(image).rename(f"valid_{index}")
        images.append(bands.addBands(valid))
    left, bottom, right, top = area.read_bounds
    values = ee.data.computePixels({
        "expression": ee.Image.cat(images).unmask(0), "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": (right-left)//10, "height": (top-bottom)//10},
            "affineTransform": {"scaleX": 10, "shearX": 0, "translateX": left,
                                "shearY": 0, "scaleY": -10, "translateY": top},
            "crsCode": f"EPSG:{area.epsg}",
        },
    })
    if any(np.any(values[f"valid_{index}"] == 0) for index in range(4)):
        raise ValueError("A selected capture has incomplete spectral coverage. "
                         "Try another location or date.")
    arrays = np.stack([np.stack([values[f"capture_{index}_{band}"] for band in L2A_BANDS])
                       for index in range(4)])
    captures = [{"item_id": f"{COLLECTION}/{asset}",
                 "sensing_start": parse_product_identity(product).key.sensing,
                 "product": product} for asset, product in rows]
    progress(1, "Earth Engine imagery ready.")
    return {"area": area, "target_day": target_day, "values": arrays,
            "captures": captures, "source": f"Google Earth Engine / {COLLECTION}"}
