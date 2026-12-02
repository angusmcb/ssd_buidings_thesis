"""Raw Sentinel-2 window reader: JP2 objects -> harmonized-DN block windows.

Reproduces the training exporter's pixel semantics from the public SAFE
mirror (docs/inference_methodology.md §5):

- window reads are **integer-aligned** on the zone's 60 m lattice and native
  10/20/60 m bands are placed on the 10 m grid by pure 2x2 / 6x6 block
  replication — no resampling kernel anywhere, and a misaligned window is a
  hard failure;
- granules of one datatake are mosaicked in sorted Earth Engine granule-id
  order (later granules overwrite where valid), matching the archive's
  ``ImageCollection.fromImages(sorted(...)).mosaic()``;
- each granule is harmonized with its own product's ``RADIO_ADD_OFFSET``
  before compositing, reproducing ``COPERNICUS/S2_HARMONIZED`` DN; DN 0 stays
  nodata. The clamp policy for valid-but-dark pixels is configurable and
  recorded in the run manifest (§5.1 known unknown — pinned down by
  ``verify.compare_archive_pairs``).

Objects are fetched at their manifest-frozen GCS **generation**, either as
whole objects into a bounded local cache (``fetch_mode="object"``) or as
remote GDAL range reads (``"window"``). Decoded per-granule windows are
cached with consumer refcounts so an acquisition serving several blocks and
target years is decoded once and evicted after its last consumer (§6).
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import BANDS
from .config import LATTICE_M, InferenceConfig
from .grid import Bounds, assert_lattice_aligned
from .products import (
    BAND_RESOLUTION_M,
    ProductMetadata,
    https_url,
    parse_product_metadata,
)

# GDAL settings for both local and remote reads: answer sidecar probes
# locally (a lesson from the archive: ~9 x 404 round-trips per remote file
# otherwise) and never write .aux.xml next to cached objects.
_GDAL_ENVIRONMENT = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_PAM_ENABLED": "NO",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".jp2",
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "2",
}


class BoundedCache:
    """Byte-bounded cache with consumer refcounts and LRU fallback.

    Entries whose remaining-consumer count reaches zero are evicted first;
    entries still awaited stay unless the budget forces LRU eviction. Values
    carry an optional ``on_evict`` (deleting a cached file). Thread-safe.
    """

    def __init__(self, budget_bytes: int):
        self.budget_bytes = budget_bytes
        self._lock = threading.Lock()
        self._entries: OrderedDict[object, dict] = OrderedDict()
        self._creating: dict[object, threading.Event] = {}
        self._total = 0

    def get_or_create(self, key, factory: Callable[[], tuple[object, int]],
                      remaining: int | None = None,
                      on_evict: Callable[[object], None] | None = None):
        """Return the cached value, creating it outside the lock if absent.

        ``remaining`` sets the expected consumer count on creation;
        :meth:`consume` decrements it. Concurrent misses are single-flight:
        one caller runs the expensive factory while the others wait for and
        then pin its result.
        """
        while True:
            with self._lock:
                entry = self._entries.get(key)
                if entry is not None:
                    self._entries.move_to_end(key)
                    entry["pins"] += 1
                    return entry["value"]
                ready = self._creating.get(key)
                if ready is None:
                    ready = threading.Event()
                    self._creating[key] = ready
                    break
            # One expensive factory owns this key. Wait without the cache lock,
            # then retry the lookup; a failed owner also wakes us to retry.
            ready.wait()

        try:
            value, nbytes = factory()
        except BaseException:
            with self._lock:
                self._creating.pop(key).set()
            raise
        with self._lock:
            entry = {"value": value, "bytes": nbytes, "pins": 1,
                     "remaining": remaining, "on_evict": on_evict}
            self._entries[key] = entry
            self._total += nbytes
            self._creating.pop(key).set()
            self._evict_over_budget()
            return value

    def unpin(self, key) -> None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry["pins"] > 0:
                entry["pins"] -= 1
            self._evict_over_budget()

    def consume(self, key) -> None:
        """One expected consumer is done with the entry."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry["remaining"] is not None:
                entry["remaining"] = max(entry["remaining"] - 1, 0)
            self._evict_over_budget()

    def _evict_over_budget(self) -> None:
        # already holding the lock
        def evictable(finished_only: bool):
            for key, entry in self._entries.items():
                if entry["pins"]:
                    continue
                if finished_only and entry["remaining"] not in (0,):
                    continue
                return key
            return None

        while self._total > self.budget_bytes:
            key = evictable(finished_only=True)
            if key is None:
                key = evictable(finished_only=False)
            if key is None:
                return  # everything pinned; caller keeps working over budget
            entry = self._entries.pop(key)
            self._total -= entry["bytes"]
            if entry["on_evict"] is not None:
                entry["on_evict"](entry["value"])

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total


def harmonize_dn(raw: np.ndarray, offset: int, policy: str) -> np.ndarray:
    """Apply the harmonized-DN convention to one raw band window (§5.1).

    ``offset`` is the product's ``RADIO_ADD_OFFSET`` (0 before Processing
    Baseline 04.00, usually -1000 after). DN 0 stays nodata. ``clamp0`` maps
    valid-but-dark pixels to 0 (merging them with nodata), ``clamp1`` keeps
    them barely valid at 1; which matches Earth Engine is settled empirically
    by the §11 pixel-equivalence gate, and the choice is frozen in run.json.
    """
    if policy not in {"clamp0", "clamp1"}:
        raise ValueError("dark_dn_policy must be 'clamp0' or 'clamp1'")
    if offset == 0:
        return raw.astype(np.uint16, copy=True)
    valid = raw > 0
    floor = 0 if policy == "clamp0" else 1
    shifted = np.clip(raw.astype(np.int32) + offset, floor, 65535)
    return np.where(valid, shifted, 0).astype(np.uint16)


def replicate_to_10m(native: np.ndarray, resolution: int) -> np.ndarray:
    """Pure block replication onto the 10 m grid (2x2 or 6x6); the archive's
    never-resample invariant applies to inference tensors too (§5.2)."""
    factor = resolution // 10
    if factor == 1:
        return native
    return np.repeat(np.repeat(native, factor, axis=0), factor, axis=1)


@dataclass(frozen=True)
class GranuleSource:
    """Everything needed to read one granule's bands, from the manifest."""

    ee_granule: str          # Earth Engine granule index — the mosaic sort key
    product_id: str
    granule_id: str
    band_objects: dict[str, tuple[str, int]]      # band -> (object_name, generation)
    product_metadata_object: tuple[str, int]      # (object_name, generation)


class RawReader:
    """Window reads over manifest-frozen objects with a shared bounded cache."""

    def __init__(self, config: InferenceConfig, bucket=None):
        self.config = config
        self.cache = BoundedCache(config.cache_bytes)
        self._bucket = bucket
        self._metadata: dict[str, ProductMetadata] = {}
        self._metadata_lock = threading.Lock()
        self._object_dir = Path(config.cache_dir) / "s2raw"
        self._object_locks: dict[str, threading.Lock] = {}
        self._object_locks_guard = threading.Lock()

    def _public_bucket(self):
        if self._bucket is None:
            from .products import public_bucket
            self._bucket = public_bucket(self.config.producer_workers * 4 + 8)
        return self._bucket

    # ------------------------------------------------------------- fetching

    def product_metadata(self, source: GranuleSource) -> ProductMetadata:
        with self._metadata_lock:
            cached = self._metadata.get(source.product_id)
        if cached is not None:
            return cached
        name, generation = source.product_metadata_object
        blob = self._public_bucket().blob(name, generation=generation)
        parsed = parse_product_metadata(blob.download_as_bytes())
        if parsed.quantification != 10000:
            raise ValueError(f"{source.product_id}: unexpected "
                             f"QUANTIFICATION_VALUE {parsed.quantification}")
        with self._metadata_lock:
            self._metadata[source.product_id] = parsed
        return parsed

    def _local_object(self, object_name: str, generation: int) -> Path:
        """Whole-object fetch into the bounded cache directory, pinned to the
        manifest generation so a mirror reprocessing fails loudly (§7)."""
        path = self._object_dir / object_name

        with self._object_locks_guard:
            object_lock = self._object_locks.setdefault(
                object_name, threading.Lock())

        def fetch() -> tuple[Path, int]:
            with object_lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    temporary = path.with_name(
                        f"{path.name}.{threading.get_ident()}.part")
                    try:
                        blob = self._public_bucket().blob(
                            object_name, generation=generation)
                        blob.download_to_filename(temporary)
                        temporary.replace(path)
                    finally:
                        temporary.unlink(missing_ok=True)
            return path, path.stat().st_size

        def remove(value: Path) -> None:
            value.unlink(missing_ok=True)

        return self.cache.get_or_create(("object", object_name), fetch,
                                        on_evict=remove)

    def _dataset_path(self, object_name: str, generation: int) -> str:
        if self.config.fetch_mode == "object":
            return str(self._local_object(object_name, generation))
        return f"/vsicurl/{https_url(object_name)}?generation={generation}"

    def _release_dataset(self, object_name: str) -> None:
        if self.config.fetch_mode == "object":
            self.cache.unpin(("object", object_name))

    # -------------------------------------------------------------- reading

    def read_band_window(self, source: GranuleSource, band: str,
                         bounds: Bounds) -> np.ndarray:
        """One granule band on ``bounds`` at its native resolution, raw DN.
        Pixels outside the granule are 0 (nodata). Alignment is asserted —
        never corrected."""
        import rasterio
        from rasterio.windows import Window

        assert_lattice_aligned(bounds, f"{band} read window")
        resolution = BAND_RESOLUTION_M[band]
        left, bottom, right, top = bounds
        width = (right - left) // resolution
        height = (top - bottom) // resolution
        out = np.zeros((height, width), dtype=np.uint16)

        object_name, generation = source.band_objects[band]
        path = self._dataset_path(object_name, generation)
        try:
            with rasterio.Env(**_GDAL_ENVIRONMENT), rasterio.open(path) as dataset:
                transform = dataset.transform
                if (transform.b, transform.d) != (0, 0) or \
                        transform.a != resolution or transform.e != -resolution:
                    raise ValueError(
                        f"{object_name}: unexpected geotransform {transform!r} "
                        f"for a {resolution} m band")
                origin_x, origin_y = transform.c, transform.f
                if abs(origin_x - round(origin_x)) > 1e-6 or \
                        abs(origin_y - round(origin_y)) > 1e-6 or \
                        round(origin_x) % LATTICE_M or round(origin_y) % LATTICE_M:
                    raise ValueError(
                        f"{object_name}: granule origin ({origin_x}, {origin_y}) "
                        f"is off the {LATTICE_M} m lattice — refusing to read")
                origin_x, origin_y = round(origin_x), round(origin_y)

                column_offset = (left - origin_x) // resolution
                row_offset = (origin_y - top) // resolution
                read_column = max(column_offset, 0)
                read_row = max(row_offset, 0)
                stop_column = min(column_offset + width, dataset.width)
                stop_row = min(row_offset + height, dataset.height)
                if stop_column <= read_column or stop_row <= read_row:
                    return out  # window entirely outside this granule
                data = dataset.read(1, window=Window(
                    read_column, read_row,
                    stop_column - read_column, stop_row - read_row))
            out[read_row - row_offset:stop_row - row_offset,
                read_column - column_offset:stop_column - column_offset] = data
            return out
        finally:
            self._release_dataset(object_name)

    def decoded_granule_window(self, source: GranuleSource, band: str,
                               bounds: Bounds,
                               remaining: int | None = None) -> np.ndarray:
        """Cached raw window for one (granule, band) over the shard's decode
        bounds; blocks slice this instead of re-reading the JP2 (§6)."""
        key = ("decoded", source.ee_granule, band, bounds)

        def decode() -> tuple[np.ndarray, int]:
            array = self.read_band_window(source, band, bounds)
            return array, array.nbytes

        try:
            return self.cache.get_or_create(key, decode, remaining=remaining)
        finally:
            self.cache.unpin(key)

    def consume_granule_window(self, source: GranuleSource, band: str,
                               bounds: Bounds) -> None:
        self.cache.consume(("decoded", source.ee_granule, band, bounds))

    def datatake_window(self, sources: list[GranuleSource], bounds: Bounds,
                        decode_bounds: Bounds | None = None,
                        remaining_by_granule: dict[str, int] | None = None,
                        ) -> np.ndarray:
        """One acquisition's 13-band harmonized-DN stack on ``bounds`` at
        10 m: per-granule read (via the decoded cache when ``decode_bounds``
        covers the request), per-product harmonization, sorted mosaic, block
        replication. ``remaining_by_granule`` seeds each granule's expected
        consumer count for last-consumer eviction (§6). Returns
        (13, height, width) uint16."""
        assert_lattice_aligned(bounds, "datatake window")
        left, bottom, right, top = bounds
        width, height = (right - left) // 10, (top - bottom) // 10
        stack = np.zeros((len(BANDS), height, width), dtype=np.uint16)

        ordered = sorted(sources, key=lambda source: source.ee_granule)
        for band_index, band in enumerate(BANDS):
            resolution = BAND_RESOLUTION_M[band]
            mosaic = None
            for source in ordered:
                if decode_bounds is not None:
                    remaining = (remaining_by_granule or {}).get(source.ee_granule)
                    decoded = self.decoded_granule_window(
                        source, band, decode_bounds, remaining=remaining)
                    raw = _slice_window(decoded, decode_bounds, bounds, resolution)
                else:
                    raw = self.read_band_window(source, band, bounds)
                offsets = self.product_metadata(source).radio_offsets
                harmonized = harmonize_dn(raw, offsets[band],
                                          self.config.dark_dn_policy)
                if mosaic is None:
                    mosaic = harmonized
                    continue
                valid = raw > 0
                mosaic[valid] = harmonized[valid]
            stack[band_index] = replicate_to_10m(mosaic, resolution)
        return stack


def _slice_window(decoded: np.ndarray, decode_bounds: Bounds,
                  bounds: Bounds, resolution: int) -> np.ndarray:
    """Cut a sub-window out of a larger decoded window (both lattice-aligned)."""
    decode_left, _, decode_right, decode_top = decode_bounds
    left, bottom, right, top = bounds
    if left < decode_left or right > decode_right or top > decode_top \
            or bottom < decode_bounds[1]:
        raise ValueError(f"requested bounds {bounds} exceed decoded "
                         f"bounds {decode_bounds}")
    column = (left - decode_left) // resolution
    row = (decode_top - top) // resolution
    width = (right - left) // resolution
    height = (top - bottom) // resolution
    return decoded[row:row + height, column:column + width]
