"""Google imagery augmentation and native-z19 windows with aligned supervision."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def crop_logits(logits, origins, core_pixels=256, output_pixels=256):
    """Sample predictions at fixed label centres; never interpolate the labels."""
    origins = torch.as_tensor(origins)
    if torch.equal(origins, origins.round()):
        result = torch.stack([
            logits[index, :, int(top):int(top) + core_pixels,
                   int(left):int(left) + core_pixels]
            for index, (top, left) in enumerate(origins.tolist())
        ])
    else:
        # Float32 coordinates avoid AMP rounding quarter/half-pixel positions.
        origins = origins.to(device=logits.device, dtype=torch.float32)
        axis = torch.arange(core_pixels, device=logits.device, dtype=torch.float32)
        rows = origins[:, 0, None, None] + axis[None, :, None]
        columns = origins[:, 1, None, None] + axis[None, None, :]
        rows, columns = torch.broadcast_tensors(rows, columns)
        grid = torch.stack((2 * (columns + .5) / logits.shape[-1] - 1,
                            2 * (rows + .5) / logits.shape[-2] - 1), dim=-1)
        result = F.grid_sample(logits.float(), grid, mode="bilinear",
                               padding_mode="border", align_corners=False)
    if core_pixels != output_pixels:
        if core_pixels != 2 * output_pixels:
            raise ValueError("Only native z18 and z19 supervision grids are supported")
        result = F.avg_pool2d(result, 2)
    return result


def render_view(context, dy, dx, phase_y=0., phase_x=0., native_scale=1):
    """Crop a native context; reduce z19 by two only in memory at training time."""
    size = 512 * native_scale
    margin = (context.shape[0] - size) // 2
    top = margin + native_scale * (dy + phase_y)
    left = margin + native_scale * (dx + phase_x)
    if native_scale == 2:
        if top != round(top) or left != round(left):
            raise ValueError("z19 crop offsets must lie on its native pixel grid")
        image = context[int(top):int(top) + size, int(left):int(left) + size]
        if image.shape[:2] != (size, size):
            raise ValueError("Subpixel crop exceeds the stored context")
        return image.copy()
    if top == round(top) and left == round(left):
        image = context[int(top):int(top) + size, int(left):int(left) + size]
        if image.shape[:2] != (size, size):
            raise ValueError("Crop exceeds the stored context")
        return image.copy()
    matrix = np.array([[1., 0., left], [0., 1., top]], dtype=np.float32)
    return cv2.warpAffine(context, matrix, (size, size),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def jpeg_roundtrip(image, quality):
    payload = BytesIO()
    Image.fromarray(image).save(payload, format="JPEG", quality=int(quality), subsampling=2)
    return np.array(Image.open(BytesIO(payload.getvalue())).convert("RGB"))


def training_sample(context18, context19, label, valid, spatial_transform,
                    crop_generator, augmentation_generator, mode,
                    jpeg_probability=.75, jpeg_quality=(60, 95), z19_probability=.5,
                    native_label=None, native_valid=None):
    """D4 and input jitter; native z19 uses vector-rasterized quarter targets."""
    if mode not in {"z18", "z18_aug", "z19_aug", "z19_native"}:
        raise ValueError(mode)
    source_draw = augmentation_generator.random()
    phase = augmentation_generator.integers(-1, 2, size=2) * .5
    quality = int(augmentation_generator.integers(jpeg_quality[0], jpeg_quality[1] + 1))
    compress = augmentation_generator.random() < jpeg_probability
    use19 = context19 is not None and (
        mode == "z19_native" or (mode == "z19_aug" and source_draw < z19_probability))
    if use19 and isinstance(context19, dict):
        image = np.array(Image.open(BytesIO(context19["bytes"])).convert("RGB"))
    else:
        image = np.asarray(context19 if use19 else context18)
    native = mode == "z19_native"
    if native and not use19:
        # Fallback is generated in memory; original z18 pixels remain on disk.
        image = cv2.resize(image, (1088, 1088), interpolation=cv2.INTER_LINEAR)
    if native:
        # Rasterized from the reviewed vectors, not interpolated z18 masks.
        if native_label is None or native_valid is None:
            raise ValueError("Native z19 requires vector-rasterized 512px targets")
        padding = (image.shape[0] - 512) // 2
        transformed = spatial_transform(
            image=image,
            mask=np.pad(native_label, ((padding, padding), (padding, padding))),
            valid_masks=np.pad(native_valid, ((padding, padding), (padding, padding))))
        # Four equal-area quarters cover the whole reviewed z18 tile over epochs.
        quarter = augmentation_generator.integers(0, 2, size=2) * 256
        dy, dx = (int(v) for v in crop_generator.integers(-16, 17, size=2))
        top, left = padding + quarter
        core_label = transformed["mask"][top:top+256, left:left+256]
        core_valid = transformed["valid_masks"][top:top+256, left:left+256]
        image = transformed["image"][top-128+dy:top+384+dy,
                                     left-128+dx:left+384+dx].copy()
        origins = torch.tensor([128-dy, 128-dx], dtype=torch.float32)
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        labels = torch.from_numpy(core_label.copy()).unsqueeze(0)
        validity = torch.from_numpy(core_valid.copy()).unsqueeze(0)
        display = crop_logits(tensor[None], origins[None])[0]
        return {"image": tensor, "display_image": display,
                "labels": labels, "valid_masks": validity,
                "label_windows": labels, "valid_windows": validity,
                "target_origins": origins, "source_is_z19": torch.tensor(use19),
                "jpeg_applied": torch.tensor(False),
                "half_pixel_phase": torch.zeros(2)}
    scale = 2 if use19 or native else 1
    # Only D4 is used: central padding makes the arrays shape-compatible,
    # while the action on the fixed core commutes with scaling/padding.
    padding = (image.shape[0] - label.shape[0]) // 2
    padded_label = np.pad(label, ((padding, padding), (padding, padding)))
    padded_valid = np.pad(valid, ((padding, padding), (padding, padding)))
    transformed = spatial_transform(image=image, mask=padded_label, valid_masks=padded_valid)
    core_label = transformed["mask"][padding:padding + 256, padding:padding + 256]
    core_valid = transformed["valid_masks"][padding:padding + 256, padding:padding + 256]
    dy, dx = (int(value) for value in crop_generator.integers(-16, 17, size=2))
    augmented = mode in {"z18_aug", "z19_aug"}
    phase = np.clip(np.array([dy, dx]) + phase, -16, 16) - [dy, dx] if augmented else np.zeros(2)
    image = render_view(transformed["image"], dy, dx, *phase, native_scale=scale)
    if not native and scale == 2:
        image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)
    compressed = bool(augmented and compress)
    if compressed:
        image = jpeg_roundtrip(image, quality)
    output_scale = 1
    origins = torch.tensor(output_scale * (128 - np.array([dy, dx]) - phase),
                           dtype=torch.float32)
    image_tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
    label_tensor = torch.from_numpy(np.array(core_label, copy=True)).unsqueeze(0)
    valid_tensor = torch.from_numpy(np.array(core_valid, copy=True)).unsqueeze(0)
    display = crop_logits(image_tensor[None].float(), origins[None],
                          core_pixels=256 * output_scale)[0].round().to(torch.uint8)
    return {"image": image_tensor, "display_image": display,
            "labels": label_tensor, "valid_masks": valid_tensor,
            "label_windows": label_tensor, "valid_windows": valid_tensor,
            "target_origins": origins, "source_is_z19": torch.tensor(use19),
            "jpeg_applied": torch.tensor(compressed),
            "half_pixel_phase": torch.tensor(phase, dtype=torch.float32)}
