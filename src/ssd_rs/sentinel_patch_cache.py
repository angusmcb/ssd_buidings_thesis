"""MGRS-sharded SQLite storage for the student Sentinel-2 GeoTIFF patches.

Each context stages one shard. SQLite journals stay on node-local disk;
the closed database is copied back atomically before its local copy is removed.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import islice
from pathlib import Path


PATCH_UPSERT = """
INSERT INTO patches (area_id, asset_name, geotiff) VALUES (?, ?, ?)
ON CONFLICT (area_id, asset_name) DO UPDATE SET geotiff = excluded.geotiff
"""


@contextmanager
def patch_database(path: Path, *, readonly: bool = False):
    """Open a local shard; commit successful writes and always close it."""
    if readonly:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    else:
        connection = sqlite3.connect(path)
    try:
        if not readonly:
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS patches (
                    area_id TEXT NOT NULL,
                    asset_name TEXT NOT NULL,
                    geotiff BLOB NOT NULL,
                    PRIMARY KEY (area_id, asset_name)
                ) WITHOUT ROWID
            """)
            connection.commit()
        yield connection
        if not readonly:
            connection.commit()
    except BaseException:
        if not readonly:
            connection.rollback()
        raise
    finally:
        connection.close()


def read_patch(connection: sqlite3.Connection, area_id: str, asset_id: str) -> bytes | None:
    row = connection.execute(
        "SELECT geotiff FROM patches WHERE area_id = ? AND asset_name = ?",
        (area_id, asset_id.rsplit("/", 1)[-1]),
    ).fetchone()
    return None if row is None else row[0]


@contextmanager
def _shard_lock(cache_root: Path, mgrs_tile: str):
    # Baobab disables cross-node flock; mkdir is atomic on shared BeeGFS.
    lock = cache_root / f"{mgrs_tile}.lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise RuntimeError(
            f"Sentinel shard {mgrs_tile} is already in use; see {lock}/owner.txt. "
            "After a killed allocation, remove this lock only once its owner has stopped."
        ) from error
    try:
        (lock / "owner.txt").write_text(
            f"host={socket.gethostname()}\npid={os.getpid()}\n"
            f"job={os.environ.get('SLURM_JOB_ID', '')}\n"
        )
        yield
    finally:
        (lock / "owner.txt").unlink(missing_ok=True)
        lock.rmdir()


@contextmanager
def staged_patch_shard(
    cache_root: Path, mgrs_tile: str, stage_root: Path, *, writable: bool = False
):
    """Yield a local SQLite path, holding a shard lock until copy-back finishes.

Committed batches are published even if the caller fails later. If publishing
fails, retain the local database and report its path; never replace the old
shard with an incomplete copy. Readers stage a copy but do not copy it back.
"""
    if not re.fullmatch(r"[0-9]{2}[A-Z]{3}", mgrs_tile):
        raise ValueError(f"Invalid MGRS tile: {mgrs_tile!r}")
    cache_root.mkdir(parents=True, exist_ok=True)
    stage_root.mkdir(parents=True, exist_ok=True)
    persistent = cache_root / f"{mgrs_tile}.sqlite"
    with _shard_lock(cache_root, mgrs_tile):
        if not persistent.exists() and not writable:
            raise FileNotFoundError(persistent)
        required = (persistent.stat().st_size if persistent.exists() else 0) + 64 * 1024**2
        if shutil.disk_usage(stage_root).free < required:
            raise OSError(f"Not enough node-local space to stage {persistent}")
        directory = Path(tempfile.mkdtemp(prefix=f"{mgrs_tile}-", dir=stage_root))
        local = directory / persistent.name
        try:
            if persistent.exists():
                shutil.copyfile(persistent, local)
        except BaseException:
            shutil.rmtree(directory)
            raise
        try:
            yield local
        finally:
            if writable and local.exists():
                try:
                    with patch_database(local, readonly=True) as connection:
                        result = connection.execute("PRAGMA quick_check").fetchone()[0]
                        if result != "ok":
                            raise sqlite3.DatabaseError(result)
                        connection.execute("SELECT area_id, asset_name, geotiff FROM patches LIMIT 0")
                    temporary = cache_root / f".{mgrs_tile}.sqlite.part"
                    with local.open("rb") as source, temporary.open("wb") as target:
                        shutil.copyfileobj(source, target, length=8 * 1024**2)
                        target.flush()
                        os.fsync(target.fileno())
                    os.replace(temporary, persistent)
                    descriptor = os.open(cache_root, os.O_RDONLY)
                    try:
                        os.fsync(descriptor)
                    finally:
                        os.close(descriptor)
                except BaseException as error:
                    raise RuntimeError(
                        f"Could not publish {persistent}; local recovery copy retained at {local}"
                    ) from error
            shutil.rmtree(directory)


def migrate_legacy_tile(legacy_tile: Path, cache_root: Path, stage_root: Path) -> int:
    """Move every completed TIFF in one tile, preserving its bytes and metadata.

Do not run the old TIFF writer during migration. Source files are removed only
after the complete shard has been committed, checked, fsynced and published.
An interrupted import can be rerun; already imported keys are replaced safely.
Unfinished .part files remain in the legacy tree.
"""
    paths = list(legacy_tile.glob("*/*.tif"))
    if not paths:
        return 0
    signatures = {}

    def import_row(path):
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            payload = stream.read()
            after = os.fstat(stream.fileno())
        signature = (before.st_ino, before.st_size, before.st_mtime_ns)
        if signature != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Legacy patch changed during import: {path}")
        signatures[path] = signature
        return path.parent.name, path.stem, payload

    with staged_patch_shard(
        cache_root, legacy_tile.name, stage_root, writable=True
    ) as local, patch_database(local) as connection:
        with ThreadPoolExecutor(max_workers=32) as pool:
            remaining = iter(paths)
            while batch := list(islice(remaining, 256)):
                connection.executemany(PATCH_UPSERT, pool.map(import_row, batch))
                connection.commit()
    # This boundary is deliberately outside the staging context: copy-back
    # failure must leave every original TIFF available for recovery.
    def remove_imported(path):
        current = path.stat()
        if signatures[path] != (current.st_ino, current.st_size, current.st_mtime_ns):
            raise RuntimeError(f"Legacy patch changed; retained source file: {path}")
        path.unlink()

    with ThreadPoolExecutor(max_workers=16) as pool:
        remaining = iter(paths)
        while batch := list(islice(remaining, 1024)):
            list(pool.map(remove_imported, batch))
    for area in legacy_tile.iterdir():
        if area.is_dir():
            try:
                area.rmdir()
            except OSError:
                pass  # Retain any partial or unrelated files.
    try:
        legacy_tile.rmdir()
    except OSError:
        pass
    return len(paths)
