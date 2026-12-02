"""Optional Google Cloud Storage transport for portable datasets."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

from ..config import DATASETS_PREFIX
from .materialized import FORMAT, SCHEMA_VERSION

if TYPE_CHECKING:
    from google.cloud.storage import Bucket


def dataset_prefix(name: str) -> str:
    """Return the immutable GCS prefix for one derived dataset."""
    if not name or name.startswith("/") or "/" in name or ".." in name:
        raise ValueError("dataset name must be a non-empty simple directory name")
    return f"{DATASETS_PREFIX}/{FORMAT}-v{SCHEMA_VERSION}/{name}"


def upload_dataset(bucket: "Bucket", local_dir: Path, dataset_name: str) -> int:
    """Upload a completed immutable derivative to GCS."""
    local_dir = Path(local_dir)
    prefix = dataset_prefix(dataset_name)
    files = sorted(path for path in local_dir.rglob("*") if path.is_file())
    for path in files:
        bucket.blob(f"{prefix}/{path.relative_to(local_dir)}").upload_from_filename(path)
    return len(files)


def stage_dataset(bucket: "Bucket", dataset_name: str, destination: Path,
                  workers: int = 8) -> int:
    """Incrementally copy a GCS derivative to local or HPC scratch."""
    prefix = dataset_prefix(dataset_name) + "/"
    blobs = list(bucket.list_blobs(prefix=prefix))
    if not blobs:
        raise FileNotFoundError(f"no dataset named {dataset_name!r}")
    destination = Path(destination)
    missing = [blob for blob in blobs
               if not (destination / blob.name.removeprefix(prefix)).exists()]

    def download(blob) -> None:
        path = destination / blob.name.removeprefix(prefix)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        blob.download_to_filename(partial)
        partial.replace(path)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(download, missing))
    return len(missing)
