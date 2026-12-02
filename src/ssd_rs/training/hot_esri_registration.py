"""Offline materialization of supervised HOT/Esri registration corrections.

The registration inventory describes a displacement of the label boundary for
interpretation. Labels remain fixed in ground coordinates; this module shifts
RGB by the inverse displacement and removes newly exposed image margins from
valid supervision.  Materialization moves that work out of DataLoader workers.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Image, Value
from PIL import Image as PILImage

MATERIALIZATION_VERSION = 1
PACKED_CHANNELS = 5


def shift_array_without_wrap(array: np.ndarray, delta_y: int, delta_x: int) -> np.ndarray:
    """Translate a 2-D or HWC array, filling newly exposed pixels with zero."""
    source = np.asarray(array)
    if source.ndim not in (2, 3):
        raise ValueError(f"expected a 2-D or HWC array, got shape {source.shape}")
    height, width = source.shape[:2]
    shifted = np.zeros_like(source)
    source_y_start = max(0, -int(delta_y))
    source_y_end = min(height, height - int(delta_y))
    source_x_start = max(0, -int(delta_x))
    source_x_end = min(width, width - int(delta_x))
    destination_y_start = max(0, int(delta_y))
    destination_y_end = min(height, height + int(delta_y))
    destination_x_start = max(0, int(delta_x))
    destination_x_end = min(width, width + int(delta_x))
    if source_y_end > source_y_start and source_x_end > source_x_start:
        shifted[
            destination_y_start:destination_y_end,
            destination_x_start:destination_x_end,
            ...,
        ] = source[
            source_y_start:source_y_end,
            source_x_start:source_x_end,
            ...,
        ]
    return shifted


def corrected_image_and_valid_mask(
    image: PILImage.Image,
    valid_mask: PILImage.Image,
    label_shift_east_pixels: int,
    label_shift_north_pixels: int,
) -> tuple[PILImage.Image, PILImage.Image]:
    """Apply the inverse label displacement to RGB and its observable support."""
    image_delta_x = -int(label_shift_east_pixels)
    image_delta_y = int(label_shift_north_pixels)
    image_array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    valid_array = np.asarray(valid_mask.convert("L"), dtype=np.uint8)
    shifted_image = shift_array_without_wrap(image_array, image_delta_y, image_delta_x)
    image_support = shift_array_without_wrap(
        np.ones_like(valid_array, dtype=np.uint8), image_delta_y, image_delta_x
    )
    shifted_valid = valid_array * image_support
    return PILImage.fromarray(shifted_image), PILImage.fromarray(shifted_valid)


def _decode_image(value: dict[str, object]) -> PILImage.Image:
    payload = value.get("bytes")
    if payload is not None:
        with PILImage.open(BytesIO(bytes(payload))) as image:
            return image.copy()
    path = value.get("path")
    if path is None:
        raise ValueError("encoded Image value has neither bytes nor path")
    with PILImage.open(Path(str(path))) as image:
        return image.copy()


def _normalise_corrections(
    corrections: Mapping[str, tuple[int, int] | list[int]],
) -> dict[str, tuple[int, int]]:
    normalised = {
        str(record_id): (int(displacement[0]), int(displacement[1]))
        for record_id, displacement in corrections.items()
    }
    invalid = {
        record_id: displacement
        for record_id, displacement in normalised.items()
        if displacement == (0, 0)
    }
    if invalid:
        raise ValueError(f"correction inventory contains zero displacements: {sorted(invalid)[:3]}")
    return normalised


def correction_fingerprint(dataset: Dataset, corrections: Mapping[str, tuple[int, int]]) -> str:
    payload = {
        "version": MATERIALIZATION_VERSION,
        "source_fingerprint": dataset._fingerprint,
        "corrections": sorted((record_id, *shift) for record_id, shift in corrections.items()),
    }
    # ``datasets.map(num_proc=...)`` appends ``_00000_of_00004``. Keep the
    # base short enough for datasets' 64-character fingerprint limit.
    return sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()[:48]


def materialize_registration_corrections(
    dataset: Dataset,
    corrections: Mapping[str, tuple[int, int] | list[int]],
    *,
    batch_size: int = 256,
    num_proc: int | None = None,
    cache_file_name: str | Path | None = None,
    load_from_cache_file: bool = True,
    desc: str = "Materializing registration corrections",
) -> Dataset:
    """Return an Arrow-backed dataset with corrected RGB and valid-mask bytes.

    Unchanged encoded image values are copied without pixel decode. Corrected
    records alone are decoded, shifted and re-encoded during ``Dataset.map``.
    The returned Image columns decode normally for downstream transforms.
    """
    required = {"record_id", "image", "valid_masks"}
    missing_columns = sorted(required - set(dataset.column_names))
    if missing_columns:
        raise ValueError(f"dataset is missing required columns: {missing_columns}")
    normalised = _normalise_corrections(corrections)
    record_ids = set(dataset["record_id"])
    unknown = sorted(set(normalised) - record_ids)
    if unknown:
        raise ValueError(f"corrections reference records absent from this split: {unknown[:3]}")
    if not normalised:
        return dataset

    encoded = dataset.cast_column("image", Image(decode=False)).cast_column(
        "valid_masks", Image(decode=False)
    )

    def correct_batch(record_ids, images, valid_masks):
        output_images = []
        output_valid_masks = []
        for record_id, image, valid_mask in zip(record_ids, images, valid_masks, strict=True):
            displacement = normalised.get(str(record_id))
            if displacement is None:
                output_images.append(image)
                output_valid_masks.append(valid_mask)
                continue
            corrected_image, corrected_valid = corrected_image_and_valid_mask(
                _decode_image(image), _decode_image(valid_mask), *displacement
            )
            output_images.append(corrected_image)
            output_valid_masks.append(corrected_valid)
        return {"image": output_images, "valid_masks": output_valid_masks}

    map_options = {
        "batched": True,
        "batch_size": int(batch_size),
        "input_columns": ["record_id", "image", "valid_masks"],
        "num_proc": num_proc,
        "load_from_cache_file": load_from_cache_file,
        "new_fingerprint": correction_fingerprint(dataset, normalised),
        "desc": desc,
    }
    if cache_file_name is not None:
        cache_path = Path(cache_file_name)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        map_options["cache_file_name"] = str(cache_path)
    materialized = encoded.map(correct_batch, **map_options)
    return materialized.cast_column("image", Image(decode=True)).cast_column(
        "valid_masks", Image(decode=True)
    )


class _PackRegistrationTensors:
    def __init__(self, corrections: Mapping[str, tuple[int, int]]) -> None:
        self.corrections = dict(corrections)

    def __call__(self, record_ids, images, labels, valid_masks):
        packed = []
        shape = None
        for record_id, image, label, valid_mask in zip(
            record_ids, images, labels, valid_masks, strict=True
        ):
            displacement = self.corrections.get(str(record_id))
            if displacement is not None:
                image, valid_mask = corrected_image_and_valid_mask(
                    image, valid_mask, *displacement
                )
            image_array = np.asarray(image.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)
            label_array = np.asarray(label.convert("L"), dtype=np.uint8)[None]
            valid_array = np.asarray(valid_mask.convert("L"), dtype=np.uint8)[None]
            tensor = np.concatenate([image_array, label_array, valid_array])
            if shape is None:
                shape = tensor.shape
            elif tensor.shape != shape:
                raise ValueError(f"inconsistent tensor shapes in materialization batch: {tensor.shape}")
            packed.append(tensor.tobytes())
        return {"tensor_bytes": packed}


def materialize_packed_registration_tensors(
    dataset: Dataset,
    corrections: Mapping[str, tuple[int, int] | list[int]],
    *,
    batch_size: int = 64,
    num_proc: int | None = None,
    cache_file_name: str | Path | None = None,
    load_from_cache_file: bool = True,
    desc: str = "Packing predecoded registration-corrected tensors",
) -> Dataset:
    """Pack RGB, label and valid mask into one raw uint8 binary per record.

    This representation is intentionally training-oriented: it trades roughly
    five bytes per source pixel on disk for removal of all PIL/image decoding
    and registration work from DataLoader workers. Record order is unchanged,
    so external sampler weights remain aligned.
    """
    required = {"record_id", "image", "labels", "valid_masks"}
    missing_columns = sorted(required - set(dataset.column_names))
    if missing_columns:
        raise ValueError(f"dataset is missing required columns: {missing_columns}")
    normalised = _normalise_corrections(corrections)
    record_ids = set(dataset["record_id"])
    unknown = sorted(set(normalised) - record_ids)
    if unknown:
        raise ValueError(f"corrections reference records absent from this split: {unknown[:3]}")
    fingerprint = sha256(
        f"packed:{correction_fingerprint(dataset, normalised)}".encode()
    ).hexdigest()[:48]
    map_options = {
        "batched": True,
        "batch_size": int(batch_size),
        "input_columns": ["record_id", "image", "labels", "valid_masks"],
        "remove_columns": dataset.column_names,
        # The full train split is about 9 GiB. ``large_binary`` avoids Arrow's
        # signed 32-bit offset limit when a map worker writes >2 GiB.
        "features": Features({"tensor_bytes": Value("large_binary")}),
        "num_proc": num_proc,
        "load_from_cache_file": load_from_cache_file,
        "new_fingerprint": fingerprint,
        "desc": desc,
    }
    if cache_file_name is not None:
        cache_path = Path(cache_file_name)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        map_options["cache_file_name"] = str(cache_path)
    return dataset.map(_PackRegistrationTensors(normalised), **map_options)


def unpack_packed_tensor(value: bytes, *, height: int, width: int):
    """Return a writable uint8 CHW tensor from a packed training payload."""
    import torch

    expected_bytes = PACKED_CHANNELS * int(height) * int(width)
    if len(value) != expected_bytes:
        raise ValueError(f"packed tensor has {len(value)} bytes; expected {expected_bytes}")
    return torch.frombuffer(bytearray(value), dtype=torch.uint8).reshape(
        PACKED_CHANNELS, int(height), int(width)
    )
