"""Local file cache and the stack Dataset.

The Dataset returns native 10 m band stacks, per-frame metadata VECTORS, and
an explicit per-frame validity mask;
the 4 m upsample, metadata-plane broadcast and cropping happen on the GPU in
:class:`ssd_rs.training.loop.Assembler` — a pre-assembled
(32, 22, 300, 300) float tensor is ~250 MB per sample, which made the CPU
DataLoader the bottleneck. Pixel values are never resampled on disk.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .. import gcs
from ..config import BANDS, BUCKET, EE_PROJECT, PATCH_M, PREFIX
from .config import META_CHANNELS, TrainingConfig

if TYPE_CHECKING:
    from google.cloud.storage import Bucket


def open_bucket(workers: int = 128) -> "Bucket":
    """The archive bucket for training. Application Default Credentials first
    (GCE service account / Colab), falling back to stored Earth Engine user
    credentials (a laptop where only `earthengine authenticate` has run)."""
    try:
        client = gcs.client(EE_PROJECT)
    except Exception:
        import ee
        client = gcs.client(EE_PROJECT,
                            ee_credentials=ee.data.get_persistent_credentials())
    gcs.widen_pool(client._http, workers)
    return client.bucket(BUCKET)


def select_stack_frames(frames, anchor: pd.Timestamp, t_frames: int):
    """Select the exact base stack used for one label epoch."""
    past = sorted(
        (frame for frame in frames if frame[0] <= anchor),
        key=lambda frame: -abs((frame[0] - anchor).days),
    )
    future = sorted(
        (frame for frame in frames if frame[0] > anchor),
        key=lambda frame: abs((frame[0] - anchor).days),
    )
    take_past = past[-(t_frames // 2):]
    take_future = future[:t_frames - len(take_past)]
    if len(take_past) + len(take_future) < t_frames:
        take_past = past[-(t_frames - len(take_future)):]
    return sorted(take_past + take_future, key=lambda frame: frame[0])


def resolve_input_manifest(bucket: "Bucket", sample: pd.DataFrame,
                           config: TrainingConfig, *, allow_missing_stacks: bool = False) -> pd.DataFrame:
    """Resolve and freeze every image/label blob consumed by a new run.

    The archive is append-only while its worker runs.  A saved patch table is
    therefore insufficient for reproducible restart: newly archived frames
    could otherwise become nearer to an anchor date.  The returned manifest
    makes one exact stack per ``(patch, year)`` an immutable run input.
    """
    started = time.time()
    with ThreadPoolExecutor(24) as pool:
        listings = dict(zip(
            sample["name"],
            pool.map(lambda n: [b.name for b in bucket.list_blobs(
                prefix=f"{PREFIX}/z{config.zone}/{n}/")], sample["name"]),
        ))
    print(f"listed {len(listings)} patch folders in {time.time() - started:.0f}s")

    return _input_manifest_from_listings(sample, config, listings,
                                         allow_missing_stacks=allow_missing_stacks)


def resolve_local_input_manifest(sample: pd.DataFrame,
                                 config: TrainingConfig, *, allow_missing_stacks: bool = False) -> pd.DataFrame:
    """Resolve frame stacks solely from a completed local archive mirror."""
    started = time.time()

    def list_patch(name: str) -> list[str]:
        directory = config.cache_dir / PREFIX / f"z{config.zone}" / name
        if not directory.is_dir():
            return []
        return [str(path.relative_to(config.cache_dir))
                for path in directory.glob("*.tif") if path.is_file()]

    with ThreadPoolExecutor(24) as pool:
        listings = dict(zip(sample["name"], pool.map(list_patch, sample["name"])))
    print(f"listed {len(listings)} local patch folders in "
          f"{time.time() - started:.0f}s")
    return _input_manifest_from_listings(sample, config, listings,
                                         allow_missing_stacks=allow_missing_stacks)


def _input_manifest_from_listings(sample: pd.DataFrame, config: TrainingConfig,
                                  listings: dict[str, list[str]], *,
                                  allow_missing_stacks: bool = False) -> pd.DataFrame:
    """Select frozen stacks from either bucket or local-mirror listings."""

    records: list[dict] = []
    for patch_name, blobs in listings.items():
        frames = []
        for blob_name in blobs:
            stamp = pd.to_datetime(blob_name.rsplit("/", 1)[-1][:15],
                                   format="%Y%m%dT%H%M%S", errors="coerce")
            if not pd.isna(stamp):
                frames.append((stamp, blob_name))
        for year in config.years:
            anchor = pd.Timestamp(f"{year}-06-30")
            window = [(stamp, blob_name) for stamp, blob_name in frames
                      if abs((stamp - anchor).days) < config.half_window_days]
            stack = select_stack_frames(window, anchor, config.t_frames)
            if not stack:
                if allow_missing_stacks:
                    continue
                raise ValueError(f"no stack frames for {patch_name} / {year}")
            records.extend({
                "name": patch_name,
                "year": year,
                "kind": "frame",
                "timestamp": stamp,
                "blob_name": blob_name,
            } for stamp, blob_name in stack)
            records.append({
                "name": patch_name,
                "year": year,
                "kind": "label",
                "timestamp": pd.NaT,
                "blob_name": f"{PREFIX}/labels/z{config.zone}/{patch_name}/{year}.tif",
            })
    manifest = pd.DataFrame.from_records(
        records, columns=["name", "year", "kind", "timestamp", "blob_name"],
    )
    manifest = manifest.sort_values(
        ["name", "year", "kind", "timestamp", "blob_name"], na_position="last",
    ).reset_index(drop=True)
    stacks = manifest[manifest.kind == "label"]
    print(f"resolved {len(manifest[manifest.kind == 'frame'])} frozen frame selections "
          f"for {len(stacks)} of {len(sample) * len(config.years)} patch/year stacks")
    return manifest


def download_sample(bucket: "Bucket", inputs: pd.DataFrame,
                    config: TrainingConfig) -> None:
    """Incrementally cache the exact blobs in a saved input manifest."""
    names = input_blob_names(inputs)
    cache = config.cache_dir
    todo = missing_cached_inputs(inputs, cache)
    print(f"{len(names)} frozen input files; {len(todo)} to download "
          f"({len(names) - len(todo)} already local)")

    progress_lock, done, bytes_downloaded, started = (
        threading.Lock(), [0], [0], time.time(),
    )

    def download_one(blob_name: str) -> None:
        destination = cache / blob_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".part")
        bucket.blob(blob_name).download_to_filename(temporary)
        temporary.replace(destination)
        with progress_lock:
            done[0] += 1
            bytes_downloaded[0] += destination.stat().st_size
            if done[0] % 4000 == 0:
                elapsed = time.time() - started
                rate = done[0] / elapsed
                mib = bytes_downloaded[0] / elapsed / 2**20
                print(f"  {done[0]}/{len(todo)} "
                      f"({rate:.0f} files/s, {mib:.1f} MiB/s)", flush=True)

    with ThreadPoolExecutor(64) as pool:
        list(pool.map(download_one, todo))
    gib = sum(f.stat().st_size for f in cache.rglob("*.tif")) / 2**30
    print(f"cache ready: {gib:.2f} GiB "
          f"({len(todo)} downloaded in {time.time() - started:.0f}s)")


def input_blob_names(inputs: pd.DataFrame) -> list[str]:
    """Validate an input manifest and return its unique blobs in row order."""
    required = {"name", "year", "kind", "blob_name"}
    missing = required - set(inputs.columns)
    if missing:
        raise ValueError(f"input manifest is missing columns: {sorted(missing)}")
    return list(dict.fromkeys(str(name) for name in inputs.blob_name))


def missing_cached_inputs(inputs: pd.DataFrame, cache_dir: Path) -> list[str]:
    """Return frozen inputs absent from a local mirror, without bucket I/O."""
    return [name for name in input_blob_names(inputs)
            if not (Path(cache_dir) / name).is_file()]


def _parse_gdal_metadata(xml: str) -> dict[str, str]:
    """The GDAL_METADATA (TIFF tag 42112) items as a plain dict."""
    from xml.etree import ElementTree

    if not xml:
        return {}
    return {item.attrib["name"]: (item.text or "")
            for item in ElementTree.fromstring(xml)}


def _tiff_array_and_tags(path) -> tuple[np.ndarray, dict[str, str]]:
    """Decode one archive GeoTIFF with tifffile: (bands, height, width) array
    plus its GDAL metadata items. tifffile decodes the zstd single-strip v2
    tiles ~3x faster than a GDAL open/read, which is what lets the DataLoader
    feed the GPU without a pre-decoded .npy cache."""
    import tifffile

    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        data = page.asarray()
        gdal_metadata = page.tags.valueof(42112, "")
    if data.ndim == 3 and data.shape[0] == page.imagelength:
        data = np.moveaxis(data, -1, 0)                # pixel-interleaved
    return data, _parse_gdal_metadata(gdal_metadata)


def read_frame(path) -> tuple[np.ndarray, str]:
    """One imagery frame: ((15, 120, 120) uint16, S2_GRANULES tag)."""
    data, tags = _tiff_array_and_tags(path)
    return data, tags.get("S2_GRANULES", "")


def frame_granules(path) -> str:
    """The S2_GRANULES tag alone, without decoding pixels."""
    import tifffile

    with tifffile.TiffFile(path) as tif:
        gdal_metadata = tif.pages[0].tags.valueof(42112, "")
    return _parse_gdal_metadata(gdal_metadata).get("S2_GRANULES", "")


def read_label(path) -> np.ndarray:
    """One label tile: (3, 300, 300) uint16 (fraction, height, presence)."""
    return _tiff_array_and_tags(path)[0]


def solar_angles(ts: pd.Timestamp, lon: float, lat: float) -> tuple[float, float]:
    """Approximate solar azimuth/zenith (deg) — replaces the granule metadata
    the archive doesn't carry. NOAA-style low-precision formulas (<0.5 deg)."""
    d = (ts - pd.Timestamp("2000-01-01 12:00")).total_seconds() / 86400.0
    g = math.radians((357.529 + 0.98560028 * d) % 360)
    q = (280.459 + 0.98564736 * d) % 360
    L = math.radians((q + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g)) % 360)
    e = math.radians(23.439 - 0.00000036 * d)
    dec = math.asin(math.sin(e) * math.sin(L))
    ra = math.degrees(math.atan2(math.cos(e) * math.sin(L), math.cos(L))) % 360
    gmst = (18.697374558 + 24.06570982441908 * d) % 24
    ha = math.radians(((gmst * 15 + lon - ra) + 540) % 360 - 180)
    lat_r = math.radians(lat)
    el = math.asin(math.sin(lat_r) * math.sin(dec)
                   + math.cos(lat_r) * math.cos(dec) * math.cos(ha))
    az = math.atan2(-math.sin(ha),
                    math.tan(dec) * math.cos(lat_r) - math.sin(lat_r) * math.cos(ha))
    return (math.degrees(az) % 360, 90.0 - math.degrees(el))


def circular_mean_degrees(angles: list[float]) -> float:
    """Mean compass bearing in degrees, correctly handling the 0°/360° seam."""
    radians = np.deg2rad(angles)
    mean = float(np.rad2deg(np.arctan2(np.sin(radians).mean(),
                                       np.cos(radians).mean())) % 360)
    return 0.0 if math.isclose(mean, 360.0, abs_tol=1e-12) else mean


def azimuth_sin_cos(azimuth: float) -> tuple[float, float]:
    radians = math.radians(azimuth)
    return math.sin(radians), math.cos(radians)


@lru_cache(maxsize=None)
def _lonlat_transformer(zone: int):
    """Built lazily per process so the Dataset stays picklable for
    DataLoader workers."""
    import pyproj
    return pyproj.Transformer.from_crs(32600 + zone, 4326, always_xy=True)


def frame_metadata(stamp: pd.Timestamp, anchor: pd.Timestamp,
                   granule_angles: list[tuple[float, float]],
                   incidence_fallback: tuple[float, float],
                   lon: float, lat: float) -> np.ndarray:
    """The canonical per-frame metadata vector (META_CHANNELS values).

    This is the single definition of the model's observation-geometry input:
    relative time, sin/cos incidence azimuth and normalized incidence zenith,
    sin/cos solar azimuth and normalized solar zenith, normalized lat/lon.
    Training (:class:`StackDataset`), dataset materialization and national
    inference all call it, so the three paths cannot drift apart.

    ``granule_angles`` are the (azimuth, zenith) pairs of the granules that
    contributed to this frame; an empty list falls back to the angle index's
    mean, which is what the handful of swath-edge granules with no source
    metadata get.
    """
    if granule_angles:
        incidence_azimuth = circular_mean_degrees(
            [azimuth for azimuth, _ in granule_angles])
        incidence_zenith = (sum(zenith for _, zenith in granule_angles)
                            / len(granule_angles))
    else:
        incidence_azimuth, incidence_zenith = incidence_fallback
    solar_azimuth, solar_zenith = solar_angles(stamp, lon, lat)
    incidence_sin, incidence_cos = azimuth_sin_cos(incidence_azimuth)
    solar_sin, solar_cos = azimuth_sin_cos(solar_azimuth)
    return np.array([
        (stamp - anchor).total_seconds() / (10 * 365.25 * 86400),  # paper norm
        incidence_sin, incidence_cos, incidence_zenith / 90.0,
        solar_sin, solar_cos, solar_zenith / 90.0,
        (lat + 90) / 180.0, (lon + 180) / 360.0,
    ], dtype=np.float32)


class StackDataset(Dataset):
    """One item per (patch, label-year): frames nearest the anchor (16 past /
    16 future where available, chronological), random truncate+pad (train).
    Returns (T,13,120,120) reflectance @10 m, (T,7) metadata vectors,
    (3,300,300) labels @4 m — the GPU-side Assembler does
    upsample/crop/broadcast. The saved input manifest, rather than a cache
    glob, defines the exact frames and labels. Returns ``(x, metadata, y,
    frame_valid)``."""

    def __init__(self, rows: pd.DataFrame, inputs: pd.DataFrame,
                 config: TrainingConfig, incidence: dict,
                 incidence_fallback: tuple[float, float], train: bool = True,
                 item_keys: list[tuple[str, int]] | None = None):
        row_by_name = {row.name: row for row in rows.itertuples()}
        if item_keys is None:
            self.items = [(row, year) for row in rows.itertuples()
                          for year in config.years]
        else:
            if len(set(item_keys)) != len(item_keys):
                raise ValueError("item keys must be unique")
            unknown = {name for name, _ in item_keys} - set(row_by_name)
            if unknown:
                raise ValueError(f"item keys reference unknown patches: {sorted(unknown)[:3]}")
            self.items = [(row_by_name[name], int(year)) for name, year in item_keys]
        self.config = config
        self.incidence = incidence
        self.incidence_fallback = incidence_fallback
        self.train = train
        required = {"name", "year", "kind", "blob_name"}
        missing = required - set(inputs.columns)
        if missing:
            raise ValueError(f"input manifest is missing columns: {sorted(missing)}")
        frame_rows = inputs[inputs.kind == "frame"].copy()
        frame_rows["timestamp"] = pd.to_datetime(frame_rows.timestamp)
        self.frames = {
            (name, int(year)): tuple(
                (pd.Timestamp(frame.timestamp), config.cache_dir / frame.blob_name)
                for frame in group.sort_values(["timestamp", "blob_name"]).itertuples()
            )
            for (name, year), group in frame_rows.groupby(["name", "year"], sort=False)
        }
        label_rows = inputs[inputs.kind == "label"]
        self.labels = {
            (label.name, int(label.year)): config.cache_dir / label.blob_name
            for label in label_rows.itertuples()
        }
        expected = {(row.name, year) for row, year in self.items}
        absent_frames = expected - set(self.frames)
        absent_labels = expected - set(self.labels)
        if absent_frames or absent_labels:
            raise ValueError("input manifest does not cover every dataset item "
                             f"(missing frames={len(absent_frames)}, "
                             f"labels={len(absent_labels)})")

    def __len__(self) -> int:
        return len(self.items)

    def _decoded_dir(self, row, year: int) -> Path:
        """Content-addressed local representation of one frozen stack."""
        frame_paths = [path.relative_to(self.config.cache_dir)
                       for _, path in self.frames[(row.name, year)]]
        if not frame_paths:
            raise ValueError(f"no frozen frames for {row.name} / {year}")
        key = hashlib.sha1(json.dumps({
            "version": 1, "frames": [str(path) for path in frame_paths],
            "label": str(self.labels[(row.name, year)].relative_to(self.config.cache_dir)),
        }, sort_keys=True).encode()).hexdigest()[:16]
        return (self.config.cache_dir / PREFIX / "index"
                / "decoded_stacks_v1" / key)

    def _centre_lonlat(self, row) -> tuple[float, float]:
        centre_x, centre_y = row.minx + PATCH_M / 2, row.miny + PATCH_M / 2
        return _lonlat_transformer(self.config.zone).transform(centre_x, centre_y)

    def _granule_angles(self, granule_tag: str) -> list[tuple[float, float]]:
        return [self.incidence[granule] for granule in granule_tag.split(",")
                if granule in self.incidence]

    def _metadata(self, row, year: int, stack) -> np.ndarray:
        """Metadata for a whole stack, reading each frame's granule tag alone
        (no pixel decode) — used when materializing a portable dataset."""
        anchor = pd.Timestamp(f"{year}-06-30")
        lon, lat = self._centre_lonlat(row)
        return np.stack([
            frame_metadata(stamp, anchor, self._granule_angles(frame_granules(path)),
                           self.incidence_fallback, lon, lat)
            for stamp, path in stack
        ]) if stack else np.empty((0, META_CHANNELS), dtype=np.float32)

    def _write_decoded(self, row, year: int) -> None:
        """Create an atomic, compact local cache entry for one stack."""
        destination = self._decoded_dir(row, year)
        if (destination / "x.npy").exists():
            return
        stack = self.frames[(row.name, year)]
        x = np.empty((len(stack), 13, 120, 120), dtype=np.float16)
        for k, (_, path) in enumerate(stack):
            x[k] = read_frame(path)[0][:13].astype(np.float32) * 1e-4
        metadata = self._metadata(row, year, stack)
        label = read_label(self.labels[(row.name, year)]).astype(np.float32)
        y = np.stack([label[2] / 10000.0, label[0] / 10000.0, label[1] / 100.0])
        temporary = destination.with_name(destination.name + ".part")
        temporary.mkdir(parents=True, exist_ok=True)
        np.save(temporary / "x.npy", x)
        np.save(temporary / "m.npy", metadata)
        np.save(temporary / "y.npy", y)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            temporary.replace(destination)
        except FileExistsError:  # another process finished the same immutable key
            pass

    def _from_decoded(self, row, year: int):
        directory = self._decoded_dir(row, year)
        x = np.load(directory / "x.npy", mmap_mode="r")
        metadata = np.load(directory / "m.npy", mmap_mode="r")
        y = np.load(directory / "y.npy", mmap_mode="r")
        return x, metadata, y

    def __getitem__(self, index: int):
        config = self.config
        row, year = self.items[index]
        anchor = pd.Timestamp(f"{year}-06-30")
        full_stack = list(self.frames[(row.name, year)])
        stack = full_stack
        if self.train and len(stack) > 4:  # random truncate both ends
            start = random.randint(0, len(stack) // 4)
            end = len(stack) - random.randint(0, len(stack) // 4)
            stack = stack[start:end]
        else:
            start = 0

        x = torch.zeros(config.t_frames, 13, 120, 120)
        m = torch.zeros(config.t_frames, META_CHANNELS)
        valid = torch.zeros(config.t_frames, dtype=torch.bool)
        pad = (config.t_frames - len(stack)) // 2  # pad both ends (paper)
        window = slice(pad, pad + len(stack))

        if config.decoded_cache:
            # ``mmap_mode='r'`` arrays are read-only; copy into owning tensors
            # rather than handing PyTorch a non-writable view.
            full_x, full_m, label = self._from_decoded(row, year)
            source = slice(start, start + len(stack))
            x[window] = torch.from_numpy(
                np.array(full_x[source], dtype=np.float32, copy=True))
            m[window] = torch.from_numpy(
                np.array(full_m[source], dtype=np.float32, copy=True))
            y = torch.from_numpy(np.array(label, dtype=np.float32, copy=True))
        else:
            lon, lat = self._centre_lonlat(row)
            for offset, (stamp, path) in enumerate(stack):
                bands, granule_tag = read_frame(path)
                x[pad + offset] = torch.from_numpy(
                    bands[:13].astype(np.float32) * 1e-4)
                m[pad + offset] = torch.from_numpy(frame_metadata(
                    stamp, anchor, self._granule_angles(granule_tag),
                    self.incidence_fallback, lon, lat))
            label = read_label(self.labels[(row.name, year)]).astype(np.float32)
            y = torch.from_numpy(np.stack([
                label[2] / 10000.0,  # presence (soft score)
                label[0] / 10000.0,  # fractional count
                label[1] / 100.0,    # height, metres
            ]))
        valid[window] = True
        return x, m, y, valid


def prepare_decoded_cache(*datasets: StackDataset) -> None:
    """Materialise immutable decoded stacks once, before costly GPU training."""
    items = {(row.name, year): (dataset, row, year)
             for dataset in datasets for row, year in dataset.items}
    missing = [item for item in items.values()
               if not (item[0]._decoded_dir(item[1], item[2]) / "x.npy").exists()]
    print(f"decoded stack cache: {len(missing)} to build ({len(items) - len(missing)} already local)")
    started = time.time()
    for i, (dataset, row, year) in enumerate(missing, 1):
        dataset._write_decoded(row, year)
        if i % 100 == 0:
            print(f"  {i}/{len(missing)}", flush=True)
    print(f"decoded stack cache ready in {time.time() - started:.0f}s")


def band_statistics(train_dataset: StackDataset,
                    config: TrainingConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-band reflectance mean/std from the TRAINING frames only (Welford),
    cached under a key derived from the frozen train-frame blob paths so a
    different resolved input set never silently reuses stale statistics.
    Returns (mean, std) tensors;
    identity statistics when ``config.normalize_bands`` is off."""
    if not config.normalize_bands:
        print("spectral normalization disabled")
        return torch.zeros(13), torch.ones(13)

    paths = {
        path for row, year in train_dataset.items
        for _, path in train_dataset.frames[(row.name, year)]
    }
    sample_key = hashlib.sha1(json.dumps({
        "version": 3,
        "frames": sorted(str(path.relative_to(config.cache_dir)) for path in paths),
    }, sort_keys=True).encode()).hexdigest()[:12]
    cache_path = (config.cache_dir / PREFIX / "index"
                  / f"norm_z{config.zone}_train_{sample_key}.json")
    if cache_path.exists():
        norm = json.loads(cache_path.read_text())
        print("loaded normalization:", cache_path)
    else:
        n = np.zeros(13, dtype=np.int64)
        mean = np.zeros(13, dtype=np.float64)
        m2 = np.zeros(13, dtype=np.float64)
        for frame_path in sorted(paths):
            a = read_frame(frame_path)[0][:13].astype(np.float64) * 1e-4
            valid = a[1] > 0  # B2 is the archive nodata marker; keep valid B10 zeros
            pixels = a[:, valid]
            k = pixels.shape[1]
            if not k:
                continue
            batch_mean = pixels.mean(axis=1)
            delta = batch_mean - mean
            total = n + k
            m2 += ((pixels - batch_mean[:, None]) ** 2).sum(axis=1) \
                + delta**2 * n * k / total
            mean += delta * k / total
            n = total
        norm = {"bands": BANDS, "mean": mean.tolist(),
                "std": np.sqrt(m2 / np.maximum(n - 1, 1)).tolist(), "n": n.tolist()}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(norm, indent=2))
        print(f"computed normalization from {len(paths)} unique training frames:",
              cache_path)
    band_mean = torch.tensor(norm["mean"], dtype=torch.float32)
    band_std = torch.tensor(norm["std"], dtype=torch.float32).clamp_min(1e-6)
    return band_mean, band_std
