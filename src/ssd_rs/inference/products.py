"""Sentinel-2 L1C product identity and the public GCS SAFE mirror.

The spectral pixels come from Google's public mirror
``gs://gcp-public-data-sentinel-2`` (docs/inference_methodology.md §3), laid
out as original SAFE products under
``tiles/{utm_zone}/{latitude_band}/{grid_square}/{PRODUCT_ID}.SAFE/``. Band
images are per-granule JPEG2000 objects; radiometric metadata lives in the
product XML (``MTD_MSIL1C.xml``) and per-granule tile XML (``MTD_TL.xml``).

Two format eras matter: products before 2016-12-06 use long ``S2A_OPER_…``
names (and can hold several granules per SAFE), later ones the compact
single-granule naming. Object names are therefore **discovered by listing**
— filtered by suffix — rather than constructed, and the resolved names plus
GCS generations are frozen into the inference manifest (§7) so a rerun reads
byte-identical inputs even if the mirror is reprocessed. The mirror can hold
the SAME acquisition twice — the original product and a Collection-1
reprocessing with a different baseline and radiometric offsets (verified
empirically for 2016 scenes) — so which product Earth Engine actually served
must come from its ``PRODUCT_ID`` property at planning time, never from name
construction.

Radiometric offsets (``RADIO_ADD_OFFSET``, Processing Baseline >= 04.00) only
exist in the new-format product XML, so old products harmonize with offset 0
automatically (§5.1). No Earth Engine imports here: everything is anonymous
public-bucket access plus stdlib XML.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from xml.etree import ElementTree

from ..config import BANDS

if TYPE_CHECKING:
    from google.cloud.storage import Bucket

PUBLIC_BUCKET = "gcp-public-data-sentinel-2"

# ESA band codes as they appear in file names, in ssd_rs band order.
BAND_FILE_CODES = {
    "B1": "B01", "B2": "B02", "B3": "B03", "B4": "B04", "B5": "B05",
    "B6": "B06", "B7": "B07", "B8": "B08", "B8A": "B8A", "B9": "B09",
    "B10": "B10", "B11": "B11", "B12": "B12",
}
BAND_RESOLUTION_M = {
    "B1": 60, "B2": 10, "B3": 10, "B4": 10, "B5": 20, "B6": 20, "B7": 20,
    "B8": 10, "B8A": 20, "B9": 60, "B10": 60, "B11": 20, "B12": 20,
}
# MTD_MSIL1C band ids 0..12 follow the physical band order, which is exactly
# the ssd_rs BANDS order.
MTD_BAND_ORDER = tuple(BANDS)

_PRODUCT_ID_PATTERN = re.compile(
    r"^(S2[A-D])_MSIL1C_(\d{8}T\d{6})_(N\d{4})_R(\d{3})_T(\d{2}[A-Z]{3})_(\d{8}T\d{6})$"
)


@dataclass(frozen=True)
class ProductId:
    platform: str            # "S2A" / "S2B" / ...
    sensing_time: str        # datatake sensing start, e.g. "20230704T083531"
    baseline: str            # "N0509"
    relative_orbit: str      # "064"
    tile: str                # "36NXF"
    discriminator: str

    @property
    def datatake_key(self) -> str:
        """Matches :func:`ssd_rs.s2_export.datatake_key` and the archive's
        per-acquisition file naming: ``20230704T083531_S2B``."""
        return f"{self.sensing_time}_{self.platform}"


def parse_product_id(product_id: str) -> ProductId:
    match = _PRODUCT_ID_PATTERN.match(product_id)
    if match is None:
        raise ValueError(f"unrecognized L1C PRODUCT_ID: {product_id!r}")
    return ProductId(*match.groups())


def safe_prefix(product_id: str) -> str:
    parsed = parse_product_id(product_id)
    zone, latitude_band, square = parsed.tile[:2], parsed.tile[2], parsed.tile[3:]
    return f"tiles/{int(zone)}/{latitude_band}/{square}/{product_id}.SAFE"


def parse_ee_granule(ee_granule: str) -> tuple[str, str, str]:
    """``(datatake_sensing, granule_sensing, tile)`` from an Earth Engine S2
    ``system:index`` such as ``20240615T080609_20240615T082515_T36NUM``. The
    second timestamp is the granule sensing time, which names the on-mirror
    GRANULE folder."""
    parts = ee_granule.split("_")
    if not parts[-1].startswith("T"):
        raise ValueError(f"unexpected EE granule id {ee_granule!r}")
    granule_sensing = parts[1] if len(parts) >= 3 else parts[0]
    return parts[0], granule_sensing, parts[-1][1:]


def resolve_product_for_granule(bucket: "Bucket", platform: str,
                                ee_granule: str) -> tuple[str, str]:
    """Find one EE granule's SAFE ``(PRODUCT_ID, GRANULE_ID)`` on the public
    mirror, without Earth Engine.

    Legacy discovery helper for callers that do not have Earth Engine's exact
    ``PRODUCT_ID``. Inference planning must instead call
    :func:`resolve_granule_in_product`: selecting the newest mirror baseline
    is not guaranteed to reproduce the product Earth Engine served.
    """
    sensing, granule_sensing, tile = parse_ee_granule(ee_granule)
    zone, latitude_band, square = int(tile[:2]), tile[2], tile[3:]
    prefix = (f"tiles/{zone}/{latitude_band}/{square}/"
              f"{platform}_MSIL1C_{sensing}_")
    iterator = bucket.list_blobs(prefix=prefix, delimiter="/")
    list(iterator)  # populate .prefixes
    candidates = [p.rstrip("/").rsplit("/", 1)[-1].removesuffix(".SAFE")
                  for p in iterator.prefixes]
    if not candidates:
        raise FileNotFoundError(
            f"no SAFE on mirror for {ee_granule} (prefix {prefix}*)")
    # newest baseline first: the Nxxxx token is the 4th field of the PRODUCT_ID
    for product_id in sorted(candidates, reverse=True,
                             key=lambda name: name.split("_")[3]):
        granule_iterator = bucket.list_blobs(
            prefix=f"{safe_prefix(product_id)}/GRANULE/", delimiter="/")
        list(granule_iterator)
        matches = [p.rstrip("/").rsplit("/", 1)[-1]
                   for p in granule_iterator.prefixes if granule_sensing in p]
        if matches:
            return product_id, matches[0]
    raise FileNotFoundError(
        f"no GRANULE folder matching {granule_sensing} for {ee_granule} "
        f"among {candidates}")


def resolve_granule_in_product(bucket: "Bucket", product_id: str,
                               ee_granule: str) -> str:
    """Resolve the GRANULE folder inside EE's exact ``PRODUCT_ID``.

    The product identity comes from the Sentinel-2 image property captured in
    the granule index. Only the folder name remains to be discovered because
    SAFE granule identifiers vary across naming eras.
    """
    _, granule_sensing, tile = parse_ee_granule(ee_granule)
    parsed = parse_product_id(product_id)
    if parsed.tile != tile:
        raise ValueError(
            f"PRODUCT_ID tile {parsed.tile} does not match {ee_granule} tile {tile}")
    granule_iterator = bucket.list_blobs(
        prefix=f"{safe_prefix(product_id)}/GRANULE/", delimiter="/")
    list(granule_iterator)
    matches = sorted(
        prefix.rstrip("/").rsplit("/", 1)[-1]
        for prefix in granule_iterator.prefixes
        if granule_sensing in prefix
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected one GRANULE folder matching {granule_sensing} for "
            f"{ee_granule} in {product_id}, found {matches}")
    return matches[0]


def https_url(object_name: str) -> str:
    """Unauthenticated read URL for remote (GDAL /vsicurl/) window reads."""
    return f"https://storage.googleapis.com/{PUBLIC_BUCKET}/{object_name}"


def public_bucket(pool_size: int = 32) -> "Bucket":
    """The mirror is world-readable: an anonymous client keeps inference
    workers independent of project credentials for the spectral bytes."""
    from google.cloud import storage

    from .. import gcs

    client = storage.Client.create_anonymous_client()
    gcs.widen_pool(client._http, pool_size)
    return client.bucket(PUBLIC_BUCKET)


# ------------------------------------------------------------ object listing

@dataclass
class ProductObjects:
    """Resolved (name, generation, size) for everything one granule needs."""

    product_id: str
    granule_id: str
    product_metadata: tuple[str, int, int]           # (name, generation, size)
    tile_metadata: tuple[str, int, int]
    bands: dict[str, tuple[str, int, int]] = field(default_factory=dict)

    def rows(self) -> list[dict]:
        """Flat manifest rows (§7: exact object names and generations)."""
        records = [
            {"product_id": self.product_id, "granule_id": self.granule_id,
             "kind": "product_metadata", "band": "",
             "object_name": self.product_metadata[0],
             "generation": self.product_metadata[1], "size": self.product_metadata[2]},
            {"product_id": self.product_id, "granule_id": self.granule_id,
             "kind": "tile_metadata", "band": "",
             "object_name": self.tile_metadata[0],
             "generation": self.tile_metadata[1], "size": self.tile_metadata[2]},
        ]
        records.extend(
            {"product_id": self.product_id, "granule_id": self.granule_id,
             "kind": "band", "band": band, "object_name": name,
             "generation": generation, "size": size}
            for band, (name, generation, size) in sorted(self.bands.items())
        )
        return records


def list_product_objects(bucket: "Bucket", product_id: str,
                         granule_id: str) -> ProductObjects:
    """Resolve one granule's objects by listing (two list requests).

    The shallow SAFE-root listing finds the product metadata XML under either
    naming era; the recursive granule listing finds ``MTD_TL`` and the 13 band
    JPEG2000s by suffix. Missing pieces raise — a partially mirrored product
    must fail at planning time, not during GPU work.
    """
    root = safe_prefix(product_id)
    top_level = list(bucket.list_blobs(prefix=f"{root}/", delimiter="/"))
    product_xmls = [blob for blob in top_level
                    if blob.name.endswith(".xml") and "INSPIRE" not in blob.name]
    if len(product_xmls) != 1:
        raise FileNotFoundError(
            f"expected one product metadata XML under {root}/, found "
            f"{[blob.name for blob in product_xmls]}")

    granule_root = f"{root}/GRANULE/{granule_id}/"
    granule_blobs = list(bucket.list_blobs(prefix=granule_root))
    if not granule_blobs:
        raise FileNotFoundError(f"no objects under {granule_root}")

    tile_xmls = [blob for blob in granule_blobs
                 if blob.name.endswith(".xml")
                 and blob.name.count("/") == granule_root.count("/")]
    if len(tile_xmls) != 1:
        raise FileNotFoundError(
            f"expected one tile metadata XML under {granule_root}, found "
            f"{[blob.name for blob in tile_xmls]}")

    objects = ProductObjects(
        product_id=product_id, granule_id=granule_id,
        product_metadata=(product_xmls[0].name, product_xmls[0].generation,
                          product_xmls[0].size),
        tile_metadata=(tile_xmls[0].name, tile_xmls[0].generation,
                       tile_xmls[0].size),
    )
    for band, code in BAND_FILE_CODES.items():
        matches = [blob for blob in granule_blobs
                   if blob.name.endswith(f"_{code}.jp2")
                   and "/IMG_DATA/" in blob.name]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"expected one {code} image under {granule_root}IMG_DATA/, "
                f"found {[blob.name for blob in matches]}")
        objects.bands[band] = (matches[0].name, matches[0].generation,
                               matches[0].size)
    return objects


# ------------------------------------------------------------- XML metadata

def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _iter_by_local_name(root: ElementTree.Element, name: str):
    for element in root.iter():
        if _local_name(element.tag) == name:
            yield element


@dataclass(frozen=True)
class ProductMetadata:
    quantification: float                    # DN -> reflectance divisor (10000)
    radio_offsets: dict[str, int]            # per band, 0 where absent (§5.1)
    nodata_dn: int                           # SPECIAL_VALUE NODATA (0)
    processing_baseline: str | None


def parse_product_metadata(xml_bytes: bytes) -> ProductMetadata:
    root = ElementTree.fromstring(xml_bytes)
    quantification_elements = list(_iter_by_local_name(root, "QUANTIFICATION_VALUE"))
    if len(quantification_elements) != 1:
        raise ValueError("product metadata does not contain exactly one "
                         "QUANTIFICATION_VALUE")
    quantification = float(quantification_elements[0].text)

    offsets = dict.fromkeys(BANDS, 0)
    for element in _iter_by_local_name(root, "RADIO_ADD_OFFSET"):
        band_index = int(element.attrib["band_id"])
        offsets[MTD_BAND_ORDER[band_index]] = int(element.text)

    nodata_dn = 0
    for special in _iter_by_local_name(root, "Special_Values"):
        text = {_local_name(child.tag): (child.text or "").strip()
                for child in special}
        if text.get("SPECIAL_VALUE_TEXT") == "NODATA":
            nodata_dn = int(text["SPECIAL_VALUE_INDEX"])

    baseline = None
    for element in _iter_by_local_name(root, "PROCESSING_BASELINE"):
        baseline = (element.text or "").strip()
    return ProductMetadata(quantification, offsets, nodata_dn, baseline)


@dataclass(frozen=True)
class TileMetadata:
    sensing_time: str
    epsg: int
    upper_left: dict[int, tuple[int, int]]   # resolution m -> (ULX, ULY)
    incidence_azimuth_b8: float | None       # mean viewing incidence (§5.3)
    incidence_zenith_b8: float | None


def parse_tile_metadata(xml_bytes: bytes) -> TileMetadata:
    root = ElementTree.fromstring(xml_bytes)
    sensing_elements = list(_iter_by_local_name(root, "SENSING_TIME"))
    if not sensing_elements:
        raise ValueError("tile metadata has no SENSING_TIME")
    sensing_time = sensing_elements[0].text.strip()

    epsg_elements = list(_iter_by_local_name(root, "HORIZONTAL_CS_CODE"))
    if not epsg_elements:
        raise ValueError("tile metadata has no HORIZONTAL_CS_CODE")
    epsg = int(epsg_elements[0].text.strip().split(":")[1])

    upper_left: dict[int, tuple[int, int]] = {}
    for geoposition in _iter_by_local_name(root, "Geoposition"):
        resolution = int(geoposition.attrib["resolution"])
        values = {_local_name(child.tag): int(float(child.text))
                  for child in geoposition}
        upper_left[resolution] = (values["ULX"], values["ULY"])
    if not upper_left:
        raise ValueError("tile metadata has no Geoposition entries")

    azimuth = zenith = None
    for angle in _iter_by_local_name(root, "Mean_Viewing_Incidence_Angle"):
        if angle.attrib.get("bandId") == "7":  # bandId 7 = B8
            values = {_local_name(child.tag): float(child.text) for child in angle}
            zenith = values.get("ZENITH_ANGLE")
            azimuth = values.get("AZIMUTH_ANGLE")
    return TileMetadata(sensing_time, epsg, upper_left, azimuth, zenith)
