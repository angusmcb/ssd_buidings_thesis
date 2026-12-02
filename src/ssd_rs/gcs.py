"""Google Cloud Storage helpers shared by the export/label/training code.

Deliberately light: a client factory with sensible auth fallbacks, HTTP
connection-pool widening (many worker threads), and parquet/bytes IO. All
functions take an explicit bucket so there is no hidden global state.
"""
from __future__ import annotations

import io
from typing import TYPE_CHECKING

import pandas as pd
import requests.adapters

if TYPE_CHECKING:
    from google.cloud.storage import Bucket, Client


def client(project: str, ee_credentials=None) -> "Client":
    """A storage Client. Tries Application Default Credentials first (Colab
    auth, or a GCE service account), then falls back to Earth Engine's stored
    user credentials (handy on a laptop where only `earthengine authenticate`
    has run). Pass `ee_credentials=ee.data.get_persistent_credentials()` to
    enable that fallback.

    Do not probe with ``list_buckets`` here: a training VM should need only
    object access to the archive bucket, not permission to enumerate every
    bucket in the project. Client-library calls below authenticate lazily and
    report a useful error against the specific object they need.
    """
    from google.cloud import storage

    try:
        return storage.Client(project=project)
    except Exception:
        if ee_credentials is None:
            raise
        return storage.Client(project=project, credentials=ee_credentials)


def widen_pool(session, n: int) -> None:
    """urllib3 pools default to 10 connections; with many worker threads they
    thrash sockets and log 'connection pool is full'. Mount a bigger adapter."""
    ad = requests.adapters.HTTPAdapter(pool_connections=n, pool_maxsize=n)
    session.mount("https://", ad)


def blob_bytes(bkt: "Bucket", name: str) -> bytes:
    return bkt.blob(name).download_as_bytes()


def read_parquet(bkt: "Bucket", name: str) -> pd.DataFrame | None:
    """The parquet at ``name``, or None when it does not exist.

    One request, not an exists() probe followed by a download: these are
    called per patch/shard in loops where the extra round trip shows up.
    """
    from google.api_core.exceptions import NotFound

    try:
        return pd.read_parquet(io.BytesIO(bkt.blob(name).download_as_bytes()))
    except NotFound:
        return None


def write_parquet(bkt: "Bucket", df: pd.DataFrame, name: str) -> None:
    buf = io.BytesIO()
    df.to_parquet(buf)
    bkt.blob(name).upload_from_string(buf.getvalue())
