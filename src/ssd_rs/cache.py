"""Small, source-namespaced cache shared by acquisition modules.

The default root is the repository's existing ``cache/`` directory, independent
of the process working directory. Cache writes are atomic so an interrupted
download leaves a ``.part`` file that is never mistaken for a complete result.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Callable, TypeVar

from ssd_rs.paths import cache_dir

JsonValue = TypeVar("JsonValue")

# Backwards-compatible import for callers that inspect the process's initial
# default. Cache() still resolves the environment at construction time so
# tests and multi-environment entry points can override SSD_RS_CACHE_DIR.
DEFAULT_CACHE_DIR = cache_dir()


def _safe_component(value: object) -> str:
    text = "".join(
        character.lower() if character.isalnum() or character in "._-" else "-"
        for character in str(value).strip()
    ).strip(".-")
    if not text or text in {".", ".."}:
        raise ValueError(f"invalid cache path component: {value!r}")
    return text


class Cache:
    """Filesystem cache with one directory per upstream source.

    Args:
        root: Cache root. Defaults to the repository's existing ``cache/``.
        offline: If true, cache misses raise instead of accessing the network.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        offline: bool = False,
    ) -> None:
        self.root = Path(
            root if root is not None else cache_dir()
        ).expanduser().resolve()
        self.offline = offline
        self.root.mkdir(parents=True, exist_ok=True)

    def namespace(self, source: str) -> Path:
        """Create and return the directory reserved for an upstream source.

        Args:
            source: Stable source name, such as ``"hot"`` or ``"osm"``.

        Returns:
            Absolute path to the source-specific cache directory.
        """
        path = self.root / _safe_component(source)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def path(self, source: str, *parts: object) -> Path:
        """Return a sanitized path within a source namespace.

        Args:
            source: Stable upstream-source namespace.
            *parts: Additional path components. Each component is normalized
                to prevent traversal outside the namespace.

        Returns:
            Absolute path beneath the cache root.

        Raises:
            ValueError: If a component is empty or unsafe after normalization.
        """
        path = self.namespace(source)
        for part in parts:
            path /= _safe_component(part)
        return path

    @staticmethod
    def key(value: object) -> str:
        """Return a stable SHA-256 key for request inputs.

        Args:
            value: JSON-serializable request description. Objects unsupported
                by JSON are converted to strings.

        Returns:
            Lowercase hexadecimal SHA-256 digest.
        """
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(encoded.encode()).hexdigest()

    @staticmethod
    def is_fresh(path: Path, max_age: timedelta | None) -> bool:
        """Return whether a cache entry exists and is sufficiently recent.

        Args:
            path: Cache entry to inspect.
            max_age: Maximum acceptable age. ``None`` accepts any existing
                entry regardless of modification time.

        Returns:
            ``True`` when the path exists and satisfies ``max_age``.
        """
        if not path.exists():
            return False
        if max_age is None:
            return True
        modified = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        return datetime.now(UTC) - modified <= max_age

    def get_json(
        self,
        source: str,
        key: str,
        fetch: Callable[[], JsonValue],
        *,
        max_age: timedelta | None = None,
        refresh: bool = False,
    ) -> JsonValue:
        """Read cached JSON or atomically cache the result of ``fetch``.

        Args:
            source: Upstream-source cache namespace.
            key: Stable cache key without a file extension.
            fetch: Zero-argument function that obtains a JSON-compatible value
                on a cache miss.
            max_age: Optional maximum age for an existing cache entry.
            refresh: Fetch even when a fresh entry exists.

        Returns:
            The decoded cached value or newly fetched value.

        Raises:
            FileNotFoundError: If the cache misses while offline.
            Exception: Propagates errors raised by ``fetch`` without caching a
                partial result.
        """
        path = self.path(source, f"{key}.json")
        if not refresh and self.is_fresh(path, max_age):
            return json.loads(path.read_text())
        if self.offline:
            raise FileNotFoundError(f"not cached while offline: {path}")
        value = fetch()
        self.put_json(path, value)
        return value

    def put_json(self, path: Path, value: object) -> Path:
        """Atomically serialize a JSON-compatible value.

        Args:
            path: Destination JSON path.
            value: Value to serialize. Unsupported objects are converted to
                strings.

        Returns:
            The destination path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        partial.write_text(json.dumps(value, indent=2, sort_keys=True, default=str))
        os.replace(partial, path)
        return path

    def download(
        self,
        source: str,
        key: str,
        url: str,
        *,
        suffix: str = "",
        timeout: int = 300,
        refresh: bool = False,
        headers: dict[str, str] | None = None,
    ) -> Path:
        """Download a URL once using an interruption-safe temporary file.

        Args:
            source: Upstream-source cache namespace.
            key: Stable filename stem for the cached object.
            url: HTTP or HTTPS resource URL.
            suffix: Filename suffix, including any leading dot.
            timeout: Network timeout in seconds.
            refresh: Redownload even when a non-empty destination exists.
            headers: Optional HTTP request headers.

        Returns:
            Absolute path to the completed cached file.

        Raises:
            FileNotFoundError: If the cache misses while offline.
            IOError: If the server returns an empty file.
            Exception: Propagates network and filesystem errors after removing
                the incomplete temporary file.
        """
        path = self.path(source, f"{key}{suffix}")
        if path.exists() and path.stat().st_size > 0 and not refresh:
            return path
        if self.offline:
            raise FileNotFoundError(f"not cached while offline: {path}")
        partial = path.with_suffix(path.suffix + ".part")
        partial.unlink(missing_ok=True)
        request = urllib.request.Request(url, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                with partial.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
            if partial.stat().st_size == 0:
                raise IOError(f"empty download: {url}")
            os.replace(partial, path)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        return path


def default_cache() -> Cache:
    """Construct the default project cache.

    Returns:
        Cache rooted at the repository's existing ``cache/`` directory.
    """
    return Cache(cache_dir())
