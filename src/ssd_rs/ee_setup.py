"""Earth Engine + Google Cloud Storage setup, and the shared rate-limited
``computePixels`` client used by BOTH archives.

The Sentinel-2 imagery (``s2_export``) and the Open Buildings labels
(``ob_export``) fetch pixels the same way — through :func:`compute_pixels` —
so the project-wide Earth Engine read quota (6000 reads/min = 100 requests/s)
is paced in exactly one place. Call :func:`init` once; it sets the module-level
``bucket`` and ``rate_limiter`` the other modules read.
"""
from __future__ import annotations

import random
import threading
import time
from typing import TYPE_CHECKING

import ee

from . import gcs
from .config import BUCKET, EE_PROJECT

if TYPE_CHECKING:
    from google.cloud.storage import Bucket

HIGH_VOLUME_ENDPOINT = "https://earthengine-highvolume.googleapis.com"

# set by init(); the other modules read these
bucket: "Bucket | None" = None
rate_limiter: "RateLimiter | None" = None


class RateLimiter:
    """Spaces calls to at most ``queries_per_second`` across all worker threads.
    With the read quota as the binding constraint, pacing just under it beats a
    429/retry storm."""

    def __init__(self, queries_per_second: float):
        self.interval = 1.0 / queries_per_second
        self.lock = threading.Lock()
        self.next_time = time.monotonic()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            self.next_time = max(self.next_time + self.interval, now)
            delay = self.next_time - now
        if delay > 0:
            time.sleep(delay)


def init(queries_per_second: float = 90.0, workers: int = 144, *,
         authenticate: bool = False, project: str = EE_PROJECT) -> "Bucket":
    """Initialise Earth Engine (high-volume endpoint) and Cloud Storage, widen
    the HTTP connection pools for ``workers`` threads, and arm the rate limiter.
    ``authenticate=True`` runs the interactive Colab / Earth Engine auth flow
    first; omit it where credentials already exist (a VM or laptop)."""
    global bucket, rate_limiter

    if authenticate:
        try:
            from google.colab import auth as colab_auth
            colab_auth.authenticate_user()
        except ImportError:
            pass
        ee.Authenticate()

    credentials = None
    try:
        ee.Initialize(project=project, opt_url=HIGH_VOLUME_ENDPOINT)
    except Exception:
        import google.auth
        credentials, _ = google.auth.default(scopes=[
            "https://www.googleapis.com/auth/earthengine",
            "https://www.googleapis.com/auth/cloud-platform",
        ])
        ee.Initialize(credentials=credentials, project=project,
                      opt_url=HIGH_VOLUME_ENDPOINT)

    # A service account has ADC but no Earth Engine CLI credential file.
    # Reuse the ADC credential selected above rather than asking EE for a
    # nonexistent persistent (interactive-user) credential.
    if credentials is None:
        credentials = ee.data.get_persistent_credentials()
    storage_client = gcs.client(project, ee_credentials=credentials)
    bucket = storage_client.bucket(BUCKET)

    try:
        gcs.widen_pool(ee.data._get_state().requests_session, workers + 16)
    except Exception as error:
        print("Earth Engine session pool not widened:", error)
    gcs.widen_pool(storage_client._http, workers + 16)

    rate_limiter = RateLimiter(queries_per_second)
    print(f"initialised: project={project} "
          f"queries_per_second={queries_per_second} workers={workers}")
    return bucket


def retry(function, *args, **kwargs):
    """Call ``function`` with exponential backoff on transient Earth Engine /
    network errors (429s, 5xx, quota, timeouts); re-raise anything else."""
    for attempt in range(6):
        try:
            return function(*args, **kwargs)
        except Exception as error:
            message = str(error).lower()
            transient = any(token in message for token in (
                "429", "500", "502", "503", "too many", "rate", "quota",
                "exhausted", "deadline", "unavailable", "internal",
                "timed out", "connection", "broken",
                # The high-volume endpoint can briefly return this 403 even
                # while the project remains registered; an immediate probe
                # succeeds.  Treat it as retryable, while still failing after
                # the normal bounded six-attempt backoff if registration is
                # genuinely absent.
                "not registered to use earth engine",
                "not signed up for earth engine",
                "project is not registered"))
            if attempt == 5 or not transient:
                raise
            time.sleep(min(60.0, 2.0 ** attempt) * (0.5 + random.random()))


def compute_pixels(expression: ee.Image, zone: int, left: float, top: float,
                   pixels: int, scale: float, band_ids: list[str] | None = None):
    """One rate-limited, retried ``computePixels`` read of ``expression`` on a
    ``pixels`` x ``pixels`` grid at ``scale`` m/px, anchored at tile corner
    ``(left, top)`` in the zone's UTM CRS. Returns a structured NumPy array
    (one field per band)."""
    request = {
        "expression": expression,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": pixels, "height": pixels},
            "affineTransform": {"scaleX": scale, "shearX": 0, "translateX": left,
                                "shearY": 0, "scaleY": -scale, "translateY": top},
            "crsCode": f"EPSG:326{zone}",
        },
    }
    if band_ids:
        request["bandIds"] = band_ids
    rate_limiter.wait()
    return retry(ee.data.computePixels, request)
