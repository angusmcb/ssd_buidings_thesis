"""Shared write path for the project's local Arrow datasets.

Three builders materialize Hugging Face Arrow shards with embedded source
bytes — the OBT training stacks (:mod:`~ssd_rs.datasets.materialized`), the
dated HOT records (:mod:`~ssd_rs.datasets.hot`) and the HR imagery teacher
(:mod:`~ssd_rs.datasets.hot_hr`). What they build differs; how they *write* it
does not, and that write path carries the durability rules worth stating once:

- the dataset is assembled in a sibling temporary directory and moved into
  place with a single rename, so a killed build never leaves a half-written
  dataset that later looks complete;
- Hugging Face's intermediate Arrow cache is a separate temporary directory,
  removed either way — on an HPC it belongs on node-local scratch so the
  shared filesystem only receives the final large shards;
- ``index.parquet`` beside the shards is the searchable view of the records,
  and ``manifest.json`` records the format, schema version and provenance.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def staged_build(output_dir: Path, dataset_name: str,
                 working_dir: Path | None = None):
    """Yield ``(temporary, hf_cache)`` for one atomic dataset build.

    The caller fills ``temporary`` and calls :func:`finalize`, which renames it
    onto ``output_dir``. Any exception removes the partial output; the Hugging
    Face cache is always removed.
    """
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"dataset output already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    cache_root = Path(working_dir) if working_dir else output_dir.parent
    cache_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{dataset_name}.part-",
                                     dir=output_dir.parent))
    hf_cache = Path(tempfile.mkdtemp(prefix=f"{dataset_name}-hf-",
                                     dir=cache_root))
    try:
        yield temporary, hf_cache
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(hf_cache, ignore_errors=True)


def write_index(dataset, temporary: Path, columns: list[str]):
    """Write ``index.parquet`` from the payload-free columns; return it."""
    index = dataset.select_columns(columns).to_pandas()
    index.to_parquet(temporary / "index.parquet", index=False)
    return index


def shard_sizes(temporary: Path) -> tuple[int, int]:
    """``(shard count, total bytes)`` of the written Arrow shards."""
    shards = sorted((temporary / "arrow").glob("*.arrow"))
    return len(shards), sum(path.stat().st_size for path in shards)


def finalize(temporary: Path, output_dir: Path, manifest: dict,
             extra_files: dict[str, object] | None = None) -> dict:
    """Write the manifest (plus any extra JSON sidecars) and publish the build."""
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for name, payload in (extra_files or {}).items():
        (temporary / name).write_text(json.dumps(payload, indent=2))
    Path(temporary).replace(output_dir)
    return manifest
