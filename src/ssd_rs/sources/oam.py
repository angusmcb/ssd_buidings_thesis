"""Retrieve original OAM map-tile bytes without image conversion or georeferencing."""
from __future__ import annotations

import io
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import rasterio
import urllib3
from PIL import Image
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from requests.certs import where
from urllib3.util import Retry, Timeout


class OamTileUnavailable(RuntimeError):
    """The tile service explicitly reports that an image is unavailable."""


class OamTileDownloader:
    """Download a fixed project's XYZ tiles, caching the original JPEG/PNG responses."""

    def __init__(self, cache_dir: Path, workers: int = 8):
        self.cache_dir = cache_dir
        self.executor = ThreadPoolExecutor(max_workers=workers)
        # Preloading makes urllib3 retry failures while reading the response body too.
        self.http = urllib3.PoolManager(
            maxsize=workers, block=True, cert_reqs="CERT_REQUIRED", ca_certs=where(),
            timeout=Timeout(connect=15, read=45),
            retries=Retry(total=3, backoff_factor=1,
                          status_forcelist=[429, 500, 502, 503, 504],
                          respect_retry_after_header=True),
            headers={"User-Agent": "ssd-rs/0.1", "Accept": "image/jpeg,image/png"},
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.http.clear()

    def _fetch(self, tile):
        path = self.cache_dir / str(tile["project_id"]) / (
            f"{tile['tile_z']}-{tile['tile_x']}-{tile['tile_y']}.tile"
        )
        if path.exists():
            return path.read_bytes()
        url = tile["imagery_url"].format(
            z=tile["tile_z"], x=tile["tile_x"], y=tile["tile_y"]
        )
        response = self.http.request("GET", url, preload_content=True)
        if response.status in (404, 410):
            raise OamTileUnavailable(f"OAM returned HTTP {response.status}: {url}")
        if response.status >= 400:
            raise RuntimeError(f"OAM returned HTTP {response.status}: {url}")
        content = response.data
        with Image.open(io.BytesIO(content)) as image:
            if image.format not in ("JPEG", "PNG") or image.size != (256, 256):
                raise ValueError(f"Expected a native 256×256 JPEG/PNG tile: {url}")
            image.verify()
        # Cache only complete, verified responses. Reruns reuse these immutable image URLs.
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        temporary.write_bytes(content)
        temporary.replace(path)
        return content

    def _fetch_optional(self, tile):
        try:
            return self._fetch(tile)
        except OamTileUnavailable:
            return None

    def map(self, tiles, *, allow_missing=False):
        return self.executor.map(self._fetch_optional if allow_missing else self._fetch, tiles)


class OamCoverage:
    """Read only the source validity mask on the native z18 XYZ grid.

    The virtual source exposes GDAL's mask band, not RGB bands. Mask reprojection
    uses nearest-neighbour sampling in memory; the downloaded image pixels are
    never reprojected or interpolated.
    """

    def __init__(self, source_url, addresses):
        self.stack = ExitStack()
        self.min_x = min(x for x, y in addresses)
        self.min_y = min(y for x, y in addresses)
        max_x = max(x for x, y in addresses)
        max_y = max(y for x, y in addresses)
        try:
            self.stack.enter_context(rasterio.Env(
                GDAL_DISABLE_READDIR_ON_OPEN="TRUE",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.msk,.ovr",
                GDAL_HTTP_CONNECTTIMEOUT="15", GDAL_HTTP_TIMEOUT="60",
                GDAL_CACHEMAX=128 * 1024 * 1024,
            ))
            self.source = self.stack.enter_context(rasterio.open(source_url))
            source = self.source
            root = ElementTree.Element("VRTDataset", rasterXSize=str(source.width),
                                       rasterYSize=str(source.height))
            ElementTree.SubElement(root, "SRS").text = source.crs.to_wkt()
            ElementTree.SubElement(root, "GeoTransform").text = ",".join(map(str, source.transform.to_gdal()))
            band = ElementTree.SubElement(root, "VRTRasterBand", dataType="Byte", band="1")
            ElementTree.SubElement(band, "NoDataValue").text = "0"
            simple = ElementTree.SubElement(band, "SimpleSource")
            # Rasterio wraps HTTP URLs in /vsicurl/ when opening them. A VRT
            # filename needs that prefix explicitly, or GDAL's HTTP driver may
            # try to download the entire source instead of making range reads.
            mask_path = "/vsicurl/" + source.name if source.name.startswith(("http://", "https://")) else source.name
            ElementTree.SubElement(simple, "SourceFilename", relativeToVRT="0").text = mask_path
            ElementTree.SubElement(simple, "SourceBand").text = "mask,1"
            overviews = source.overviews(1)
            if overviews:
                ElementTree.SubElement(root, "OverviewList", resampling="nearest").text = " ".join(map(str, overviews))
            memory = self.stack.enter_context(MemoryFile(ElementTree.tostring(root), ext=".vrt"))
            mask_source = self.stack.enter_context(memory.open())
            origin = 20037508.342789244
            span = 2 * origin / 2**18
            self.virtual = self.stack.enter_context(WarpedVRT(
                mask_source, crs="EPSG:3857", resampling=Resampling.nearest, nodata=0,
                transform=from_origin(-origin + self.min_x * span, origin - self.min_y * span,
                                      span / 256, span / 256),
                width=(max_x - self.min_x + 1) * 256,
                height=(max_y - self.min_y + 1) * 256,
            ))
        except BaseException:
            self.stack.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stack.close()

    def mask(self, column, row):
        return self.virtual.read(1, window=Window((column - self.min_x) * 256,
                                                  (row - self.min_y) * 256, 256, 256))


def apply_coverage(content, coverage):
    """Keep interior bytes; add alpha to boundary tiles without changing RGB pixels."""
    with Image.open(io.BytesIO(content)) as image:
        rgba = np.array(image.convert("RGBA"))
        alpha = np.minimum(rgba[:, :, 3], coverage)
        if np.array_equal(alpha, rgba[:, :, 3]):
            return content, float((alpha > 0).mean()), image.format
        rgba[:, :, 3] = alpha
    stream = io.BytesIO()
    Image.fromarray(rgba).save(stream, format="PNG")
    return stream.getvalue(), float((alpha > 0).mean()), "PNG"
