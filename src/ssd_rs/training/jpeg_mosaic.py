"""Join four native JPEGs without pixel-domain recompression.

The single output image retains source coefficients. Default RGB decoders can
interpolate chroma across the new joins; no resampling or registration occurs.
"""
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image


def join_jpeg_children(payloads, executable=None):
    """Join NW/NE/SW/SE JPEG bytes, or return None for incompatible sources.

    Require identical JPEG component/sampling/quantization settings and no color
    profiles. Every quadrant is cropped back and compared in canonical JPEG
    form to prove coefficient preservation. Tool failures stop the build.
    """
    if len(payloads) != 4:
        raise ValueError("Expected four JPEG children in NW, NE, SW, SE order")
    executable = executable or os.environ.get("JPEGTRAN_EXECUTABLE") or shutil.which("jpegtran")
    if executable is None:
        return None
    settings = []
    for payload in payloads:
        with Image.open(BytesIO(payload)) as image:
            if (image.format != "JPEG" or image.size != (256, 256)
                    or image.mode != "RGB" or image.bits != 8
                    or image.info.get("icc_profile") or image.getexif()):
                return None
            settings.append((image.layer, image.quantization, image.info.get("adobe_transform")))
    if any(setting != settings[0] for setting in settings[1:]):
        return None

    def transform(source, target, *options):
        subprocess.run([str(executable), "-copy", "none", "-optimize", *options,
                        "-outfile", str(target), str(source)], check=True, capture_output=True)

    with tempfile.TemporaryDirectory(prefix="google-jpeg-mosaic-") as directory:
        directory = Path(directory)
        sources = []
        for index, payload in enumerate(payloads):
            path = directory / f"child-{index}.jpg"
            path.write_bytes(payload)
            sources.append(path)
        current = directory / "expanded.jpg"
        transform(sources[0], current, "-perfect", "-crop", "512x512+0+0")
        positions = [(0, 0), (256, 0), (0, 256), (256, 256)]
        for index, (x, y) in enumerate(positions[1:], 1):
            target = directory / f"joined-{index}.jpg"
            transform(current, target, "-perfect", "-drop", f"+{x}+{y}", str(sources[index]))
            current = target
        for index, (x, y) in enumerate(positions):
            cropped = directory / f"cropped-{index}.jpg"
            canonical = directory / f"canonical-{index}.jpg"
            transform(current, cropped, "-perfect", "-crop", f"256x256+{x}+{y}")
            transform(sources[index], canonical)
            if cropped.read_bytes() != canonical.read_bytes():
                raise ValueError("Joined JPEG did not preserve the source coefficients")
        return current.read_bytes()
