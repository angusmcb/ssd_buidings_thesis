"""Local GeoPackage building review, transactional edits and durable undo."""
from __future__ import annotations

import hashlib
import base64
import io
import json
import sqlite3
import struct
import threading
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import monotonic

import numpy as np
import pyogrio
import shapely
from PIL import Image
from pyproj import Transformer
from rasterio.features import rasterize, shapes
from rasterio.transform import from_bounds
from scipy import ndimage
from shapely.geometry import MultiPolygon, Point, Polygon, box, mapping, shape
from shapely.affinity import rotate, scale, translate
from shapely.ops import transform

# SQLite 3.51.0/3.51.1 can invert native WAL/VFS mutex order during statements
# as well as open/close. Guard entire connection scopes, including queries,
# until the bundled runtime is upgraded. Reentrant for nested source reads.
# Fixed upstream in 3.51.2.
_sqlite_access_lock = threading.RLock()
SUGGESTION_THRESHOLD = 0.25


class ReviewConflict(ValueError):
    """Another edit changed the workspace since the browser last read it."""


def unpack_geometry(value):
    if value is None:
        return None
    envelope = (value[3] >> 1) & 7
    offset = 8 + (0, 32, 48, 48, 64)[envelope]
    return shapely.from_wkb(value[offset:])


def pack_geometry(geometry):
    minimum_x, minimum_y, maximum_x, maximum_y = geometry.bounds
    return (
        b"GP\x00\x03" + struct.pack("<i", 4326)
        + struct.pack("<dddd", minimum_x, maximum_x, minimum_y, maximum_y)
        + shapely.to_wkb(geometry, byte_order=1)
    )


def editable_geometry(value):
    geometry = shape(value)
    if geometry.geom_type == "Polygon":
        geometry = MultiPolygon([geometry])
    if geometry.geom_type != "MultiPolygon" or geometry.is_empty or not geometry.is_valid:
        raise ValueError("Draw a valid polygon without crossing its own edges.")
    if not np.isfinite(geometry.bounds).all() or geometry.area <= 0:
        raise ValueError("The building must have a finite, positive area.")
    return geometry


class ReviewStore:
    def __init__(self, directory: Path, workspace: Path | None = None, *, basemaps=(), imagery_cache=None,
                 predictions: Path | None = None, imagery: Path | None = None,
                 building_source: Path | None = None, tile_source: Path | None = None,
                 metric_epsg: int = 32636):
        self.directory = directory.resolve()
        self.predictions = ((self.directory / predictions).resolve() if predictions is not None else None)
        self.workspace = workspace or self.directory / "36PUQ-review.gpkg"
        self.imagery = self.directory / (imagery or "36PUQ-google-earth-before-2023-03-01-z18.gpkg")
        self.building_source = self.directory / (building_source or "ge-z18-buildings-36PUQ.gpkg")
        self.tile_source = self.directory / (tile_source or "36PUQ-google-z18-256px-grid.gpkg")
        self.basemaps = {"original": {"id": "original", "label": "Before 1 Mar 2023", "kind": "original"}}
        for settings in basemaps:
            identifier = settings["id"]
            if identifier in self.basemaps or not identifier or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in identifier):
                raise ValueError("Basemap IDs must be unique lowercase letters, digits, hyphens or underscores.")
            datetime.strptime(settings["date"], "%Y-%m-%d")
            if settings["date_match"] not in ("before", "after", "exact", "closest"):
                raise ValueError("Unknown basemap date match.")
            self.basemaps[identifier] = {**settings, "kind": "google"}
        self.imagery_cache = imagery_cache
        self.imagery_slots = threading.Semaphore(2)
        self.to_metric = Transformer.from_crs(4326, metric_epsg, always_xy=True).transform
        self.to_geographic = Transformer.from_crs(metric_epsg, 4326, always_xy=True).transform
        self.initialize()
        with self.source_connection(self.imagery) as connection:
            self.zoom, self.pixel_size = connection.execute(
                "SELECT zoom_level,pixel_x_size FROM gpkg_tile_matrix "
                "WHERE table_name='imagery' ORDER BY zoom_level DESC LIMIT 1"
            ).fetchone()
        if self.zoom != 17:
            raise ValueError("This review app expects the Google z18 imagery stored at level 17.")
        self.span = self.pixel_size * 256

    @staticmethod
    @contextmanager
    def source_connection(path):
        with _sqlite_access_lock:
            connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
            connection.row_factory = sqlite3.Row
            try:
                yield connection
            finally:
                connection.close()

    @contextmanager
    def connection(self):
        with _sqlite_access_lock:
            connection = sqlite3.connect(self.workspace, timeout=10)
            connection.row_factory = sqlite3.Row
            for name, function in {
                "ST_IsEmpty": lambda value: int(unpack_geometry(value).is_empty) if value else 1,
                "ST_MinX": lambda value: unpack_geometry(value).bounds[0] if value else None,
                "ST_MinY": lambda value: unpack_geometry(value).bounds[1] if value else None,
                "ST_MaxX": lambda value: unpack_geometry(value).bounds[2] if value else None,
                "ST_MaxY": lambda value: unpack_geometry(value).bounds[3] if value else None,
            }.items():
                connection.create_function(name, 1, function)
            connection.create_function("ST_Intersects", 2,
                                       lambda left, right: int(unpack_geometry(left).intersects(unpack_geometry(right))))
            try:
                yield connection
            finally:
                connection.close()

    def initialize(self):
        if not self.workspace.exists():
            temporary = self.workspace.with_suffix(".initializing.gpkg")
            if temporary.exists():
                raise FileExistsError(f"An unfinished workspace import exists: {temporary}")
            # SQLite backup includes the user's committed QGIS WAL edits.
            with self.source_connection(self.building_source) as source:
                target = sqlite3.connect(temporary)
                try:
                    source.backup(target)
                finally:
                    target.close()
            tiles = pyogrio.read_dataframe(self.tile_source, layer="native_tiles_256", fid_as_index=True)
            tiles = tiles.reset_index()
            pyogrio.write_dataframe(tiles, temporary, layer="native_tiles_256", driver="GPKG")
            temporary.rename(self.workspace)
        with self.connection() as connection, connection:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(native_tiles_256)")}
            if "status" not in columns:
                connection.execute("ALTER TABLE native_tiles_256 ADD COLUMN status TEXT")
            if "is_empty" not in columns:
                connection.execute("ALTER TABLE native_tiles_256 ADD COLUMN is_empty INTEGER DEFAULT 0")
            connection.executescript("""
                CREATE UNIQUE INDEX IF NOT EXISTS review_tile_address ON native_tiles_256(tile_x,tile_y);
                CREATE INDEX IF NOT EXISTS review_tile_order ON native_tiles_256(tile_y,tile_x);
                CREATE TABLE IF NOT EXISTS review_state (id INTEGER PRIMARY KEY, revision INTEGER NOT NULL);
                INSERT OR IGNORE INTO review_state VALUES (1,0);
                CREATE TABLE IF NOT EXISTS review_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL, description TEXT NOT NULL,
                    tile_x INTEGER NOT NULL, tile_y INTEGER NOT NULL,
                    changes TEXT NOT NULL, undone INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS review_proposals (
                    fid INTEGER PRIMARY KEY AUTOINCREMENT,
                    proposal_key TEXT UNIQUE NOT NULL, decision TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS review_scores (
                    tile_x INTEGER NOT NULL, tile_y INTEGER NOT NULL,
                    model_key TEXT NOT NULL, disagreement INTEGER NOT NULL,
                    uncertainty REAL NOT NULL, evidence INTEGER NOT NULL,
                    PRIMARY KEY (model_key,tile_x,tile_y)
                );
                CREATE INDEX IF NOT EXISTS review_wrong_order
                    ON review_scores(model_key,disagreement DESC,tile_y,tile_x);
                CREATE INDEX IF NOT EXISTS review_uncertain_order
                    ON review_scores(model_key,uncertainty DESC,tile_y,tile_x);
                CREATE TABLE IF NOT EXISTS review_score_state (
                    model_key TEXT PRIMARY KEY,last_rowid INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS review_score_jobs (
                    tile_x INTEGER NOT NULL,tile_y INTEGER NOT NULL,
                    PRIMARY KEY(tile_x,tile_y)
                );
            """)
            score_columns = {row[1] for row in connection.execute("PRAGMA table_info(review_scores)")}
            missing_scores = [name for name in ("bce", "dice") if name not in score_columns]
            for name in missing_scores:
                connection.execute(f"ALTER TABLE review_scores ADD COLUMN {name} REAL")
            if missing_scores:
                # Keep existing rankings while backfilling losses from saved
                # probabilities. Start with informative locations, then scan all.
                connection.execute("INSERT OR IGNORE INTO review_score_jobs "
                                   "SELECT tile_x,tile_y FROM review_scores WHERE evidence>0 "
                                   "ORDER BY disagreement DESC")
                connection.execute("UPDATE review_score_state SET last_rowid=0")
            connection.execute("CREATE INDEX IF NOT EXISTS review_bce_order "
                               "ON review_scores(model_key,bce DESC,tile_y,tile_x)")
            connection.execute("CREATE INDEX IF NOT EXISTS review_score_location "
                               "ON review_scores(tile_x,tile_y)")
            connection.execute("CREATE INDEX IF NOT EXISTS review_dice_order "
                               "ON review_scores(model_key,dice DESC,tile_y,tile_x)")
            crs = connection.execute(
                "SELECT srs_id FROM gpkg_geometry_columns WHERE table_name='buildings'"
            ).fetchone()[0]
            if crs != 4326:
                raise ValueError("The building layer must use EPSG:4326.")

    def import_empty_source(self, source, backup):
        """Fill a never-reviewed empty AOI from a preclipped country source."""
        labels = pyogrio.read_dataframe(source, layer="buildings")
        if labels.crs.to_epsg() != 4326 or labels.empty:
            raise ValueError("Import requires a nonempty EPSG:4326 building layer.")
        if backup.exists():
            raise FileExistsError(backup)
        with self.source_connection(self.workspace) as existing, closing(sqlite3.connect(backup)) as destination:
            existing.backup(destination)
        with self.connection() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            touched = [connection.execute(query).fetchone()[0] for query in (
                "SELECT count(*) FROM buildings",
                "SELECT count(*) FROM review_history",
                "SELECT count(*) FROM review_proposals",
                "SELECT count(*) FROM native_tiles_256 WHERE COALESCE(status,'') NOT IN ('','unreviewed')",
            )]
            if any(touched):
                raise ReviewConflict("Country import requires an empty, unreviewed workspace; existing edits were preserved.")
            fields = {row[1] for row in connection.execute("PRAGMA table_info(buildings)")}
            if not {"geom", "area_in_meters", "confidence"} <= fields:
                raise ValueError("This country source requires the area_in_meters/confidence building schema.")
            connection.executemany("INSERT INTO buildings(geom,area_in_meters,confidence) VALUES (?,?,?)", [
                (pack_geometry(geometry), area, confidence)
                for geometry, area, confidence in labels[["geometry", "area_in_meters", "confidence"]].itertuples(index=False, name=None)
            ])
            connection.execute("UPDATE review_state SET revision=revision+1 WHERE id=1")
            connection.execute("DELETE FROM review_scores")
            connection.execute("UPDATE review_score_state SET last_rowid=0")
            points = [geometry.centroid for geometry in labels.geometry.iloc[:100]]
            connection.executemany(
                "INSERT OR IGNORE INTO review_score_jobs SELECT tile_x,tile_y FROM native_tiles_256 WHERE tile_x=? AND tile_y=?",
                [(int((point.x+180)/self.span), int((90-point.y)/self.span)) for point in points],
            )
            connection.execute("INSERT OR IGNORE INTO review_score_jobs SELECT tile_x,tile_y FROM native_tiles_256 LIMIT 128")
            connection.execute("UPDATE gpkg_contents SET min_x=(SELECT min(minx) FROM rtree_buildings_geom), "
                               "max_x=(SELECT max(maxx) FROM rtree_buildings_geom), "
                               "min_y=(SELECT min(miny) FROM rtree_buildings_geom), "
                               "max_y=(SELECT max(maxy) FROM rtree_buildings_geom), "
                               "last_change=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE table_name='buildings'")
        return len(labels)

    def tile_bounds(self, column, row):
        west, north = -180 + column * self.span, 90 - row * self.span
        return west, north - self.span, west + self.span, north

    def imagery_tile(self, column, row):
        with self.source_connection(self.imagery) as connection:
            result = connection.execute(
                "SELECT tile_data FROM imagery WHERE zoom_level=? AND tile_column=? AND tile_row=?",
                (self.zoom, column, row),
            ).fetchone()
        return bytes(result[0]) if result else None

    @lru_cache(maxsize=128)
    def reference_tile(self, identifier, column, row):
        settings = self.basemaps[identifier]
        if settings["kind"] != "google":
            raise ValueError("Reference requests require a configured Google basemap.")
        return self.dated_tile(column, row, settings["date"], settings["date_match"])

    @lru_cache(maxsize=128)
    def capture_dates(self, column, row):
        """List dated captures for one native tile, using cached Google metadata."""
        import old_imagery

        west, south, east, north = self.tile_bounds(column, row)
        # An interior polygon selects exactly one native tile without touching
        # its neighbours. Availability requires an area rather than a Point.
        area = box(west + self.span * .4, south + self.span * .4,
                   east - self.span * .4, north - self.span * .4)
        options = {"cache_dir": self.imagery_cache} if self.imagery_cache is not None else {}
        with self.imagery_slots:
            captures = old_imagery.availability(area, zoom=18, provider="google", max_tiles=1, **options)
        return sorted({str(value)[:10] for value in captures.date if value is not None})

    def capture_preview(self, column, row, offset):
        if offset == 0 or abs(offset) > 5:
            raise ValueError("Capture offsets must be between -5 and 5, excluding zero.")
        with self.connection() as connection:
            record = connection.execute("SELECT capture_date FROM native_tiles_256 WHERE tile_x=? AND tile_y=?",
                                        (column, row)).fetchone()
        if record is None or not record[0]:
            raise ValueError("The digitising tile has no known capture date.")
        anchor = record[0][:10]
        dates = self.capture_dates(column, row)
        choices = ([value for value in dates if value < anchor][::-1] if offset < 0
                   else [value for value in dates if value > anchor])
        if len(choices) < abs(offset):
            raise ValueError("No capture is available at this offset from the digitising date.")
        return {**self.dated_tile(column, row, choices[abs(offset) - 1], "exact"),
                "digitising_date": anchor, "offset": offset}

    @lru_cache(maxsize=128)
    def dated_tile(self, column, row, target_date, date_match):
        """Fetch one unchanged z18 Google tile through the library's HTTP cache."""
        import old_imagery

        with self.connection() as connection:
            if connection.execute("SELECT 1 FROM native_tiles_256 WHERE tile_x=? AND tile_y=?",
                                  (column, row)).fetchone() is None:
                raise ValueError("This tile is outside the review workspace.")
        bounds = self.tile_bounds(column, row)
        centre = Point((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
        options = {"cache_dir": self.imagery_cache} if self.imagery_cache is not None else {}
        with self.imagery_slots:
            images = old_imagery.download_tiles(
                centre, zoom=18, date=target_date, date_match=date_match,
                provider="google", max_tiles=1, include_metadata=True, **options,
            )
        if not images:
            raise ValueError("No matching Google imagery is available.")
        image = images[0]
        captured = image.capture_date_at_center
        target = datetime.strptime(target_date, "%Y-%m-%d").date()
        if captured is None:
            raise ValueError("Google returned undated imagery; it cannot confirm this date selection.")
        if ((date_match == "after" and captured < target)
                or (date_match == "before" and captured > target)
                or (date_match == "exact" and captured != target)):
            raise ValueError("Google imagery does not match the selected date rule.")
        if not np.allclose(image.bounds_wgs84, bounds, atol=1e-9, rtol=0):
            raise ValueError("Reference imagery does not align with the native tile grid.")
        return {"tile_x": column, "tile_y": row, "capture_date": captured.isoformat(),
                "image": "data:" + image.media_type + ";base64," + base64.b64encode(image.content).decode("ascii")}

    def detail_tile(self, zoom, column, row):
        """Higher-resolution child of a digitising tile, at its exact capture date."""
        if zoom not in (19, 20):
            raise ValueError("Detail imagery supports native Google zooms 19 and 20.")
        factor = 2 ** (zoom - 18)
        with self.connection() as connection:
            parent = connection.execute(
                "SELECT capture_date FROM native_tiles_256 WHERE tile_x=? AND tile_y=?",
                (column // factor, row // factor),
            ).fetchone()
        if parent is None:
            raise ValueError("This tile is outside the review workspace.")
        if not parent[0]:
            return {"zoom": zoom, "tile_x": column, "tile_y": row, "image": None}
        return self._detail_tile(zoom, column, row, parent[0][:10])

    @lru_cache(maxsize=512)
    def _detail_tile(self, zoom, column, row, capture_date):
        import old_imagery

        span = self.span / 2 ** (zoom - 18)
        west, north = -180 + column * span, 90 - row * span
        bounds = (west, north - span, west + span, north)
        result = {"zoom": zoom, "tile_x": column, "tile_y": row,
                  "capture_date": capture_date, "image": None}
        options = {"cache_dir": self.imagery_cache} if self.imagery_cache is not None else {}
        with self.imagery_slots:
            try:
                images = old_imagery.download_tiles(
                    Point(west + span / 2, north - span / 2), zoom=zoom,
                    date=capture_date, date_match="exact", provider="google",
                    max_tiles=1, include_metadata=True, **options,
                )
            except old_imagery.NotFound:
                return result
            except ValueError as error:
                if str(error).startswith("No imagery found for tile "):
                    return result
                raise
        if not images:
            return result
        image = images[0]
        if image.capture_date_at_center is None or image.capture_date_at_center.isoformat() != capture_date:
            return result
        if not np.allclose(image.bounds_wgs84, bounds, atol=1e-9, rtol=0):
            raise ValueError("Detail imagery does not align with the native tile grid.")
        return {**result, "image": "data:" + image.media_type + ";base64,"
                + base64.b64encode(image.content).decode("ascii")}

    def prediction_path(self):
        if self.predictions is not None:
            # Pin the selected model through export and its final rename. Never
            # fall back to another model just because its export is newer.
            completed = self.predictions.with_name(self.predictions.name.replace(".partial.gpkg", ".gpkg"))
            partial = completed.with_name(completed.stem + ".partial.gpkg")
            return next((path for path in (completed, partial) if path.is_file()), None)
        paths = list(self.directory.glob("*-building-presence.gpkg"))
        paths += list(self.directory.glob("*-building-presence.partial.gpkg"))
        try:
            return max(paths, key=lambda path: path.stat().st_mtime_ns) if paths else None
        except FileNotFoundError:
            return None  # The notebook is publishing its completed .partial file.

    @staticmethod
    def model_key(path):
        return path.name.replace(".partial.gpkg", ".gpkg") if path else None

    def building_mask(self, connection, column, row):
        boundary = box(*self.tile_bounds(column, row))
        geometries = [unpack_geometry(value["geom"])
                      for value in self.building_rows(connection, boundary.bounds)]
        labels = np.zeros((256, 256), dtype=np.uint8)
        if geometries:
            labels = rasterize([(geometry, 1) for geometry in geometries],
                               out_shape=(256, 256), dtype="uint8",
                               transform=from_bounds(*boundary.bounds, 256, 256))
        return labels

    def score_probability(self, connection, column, row, probability):
        labels = self.building_mask(connection, column, row)
        prediction = probability >= 0.25
        disagreement = int(np.count_nonzero(prediction != labels.astype(bool)))
        evidence = int(np.count_nonzero((labels > 0) | (probability >= 0.05)))
        # Focus uncertainty on likely foreground rather than averaging away
        # a few ambiguous roofs among 65,536 mostly background pixels.
        ambiguity = np.clip(1 - np.abs(probability - 0.25) / 0.25, 0, 1)
        uncertainty = float(np.partition(ambiguity.ravel(), -64)[-64:].mean())
        probabilities = np.clip(probability, 1e-6, 1 - 1e-6)
        bce = float(-np.where(labels > 0, np.log(probabilities), np.log1p(-probabilities)).mean())
        intersection = np.sum(probability * labels, dtype=np.float64)
        dice = float(1 - (2 * intersection + 1) / (np.sum(probability, dtype=np.float64) + labels.sum() + 1))
        return disagreement, uncertainty, evidence, bce, dice

    @staticmethod
    def diagnostic_values(kind, probability, labels):
        if kind == "prediction":
            return probability, 1
        if kind == "bce":
            clipped = np.clip(probability, 1e-6, 1 - 1e-6)
            return -np.where(labels > 0, np.log(clipped), np.log1p(-clipped)), 5
        if kind == "dice":
            # Sum of this numerator divided by sum(p)+sum(y)+1 is precisely
            # the smoothed tile Dice loss. It is not a per-pixel Dice ratio.
            return probability + labels - 2 * probability * labels, 1
        raise ValueError("Unknown diagnostic overlay.")

    def diagnostic_tile(self, kind, column, row):
        with self.connection() as connection:
            revision = connection.execute("SELECT revision FROM review_state WHERE id=1").fetchone()[0]
        return self.diagnostic_image(kind, column, row, revision, self.model_key(self.prediction_path()))

    @lru_cache(maxsize=128)
    def diagnostic_image(self, kind, column, row, revision, model_key):
        from matplotlib import colormaps

        probability, _ = self.probability(column, row)
        if probability is None:
            raise ValueError("Prediction is not available for this tile.")
        with self.connection() as connection:
            labels = self.building_mask(connection, column, row)
        values, maximum = self.diagnostic_values(kind, probability, labels)
        rgba = colormaps["Spectral_r"](np.clip(values / maximum, 0, 1), bytes=True)
        rgba[..., 3] = 200
        output = io.BytesIO()
        Image.fromarray(rgba).save(output, format="PNG")
        return {"tile_x": column, "tile_y": row,
                "image": "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")}

    def score_predictions(self, limit=64):
        """Score bounded new/edited tiles; persisted progress survives restarts."""
        path = self.prediction_path()
        if path is None:
            return 0
        key = self.model_key(path)
        with self.connection() as connection:
            state = connection.execute(
                "SELECT last_rowid FROM review_score_state WHERE model_key=?", (key,),
            ).fetchone()
            if state is None:
                # Seed labelled locations so useful reviews are available before
                # the linear scan reaches every empty corner of the source.
                locations = set()
                for value in connection.execute("SELECT geom FROM buildings"):
                    centre = unpack_geometry(value[0]).centroid
                    locations.add((int((centre.x + 180) / self.span), int((90 - centre.y) / self.span)))
                connection.executemany("INSERT OR IGNORE INTO review_score_jobs VALUES (?,?)", locations)
                connection.execute("INSERT INTO review_score_state(model_key) VALUES (?)", (key,))
                connection.commit()
                last_rowid = 0
            else:
                last_rowid = state[0]
            jobs = connection.execute("SELECT tile_x,tile_y FROM review_score_jobs LIMIT ?", (limit,)).fetchall()
        with self.source_connection(path) as source:
            pending = []
            for column, row in jobs:
                value = source.execute(
                    "SELECT tile_data FROM building_presence WHERE zoom_level=? AND tile_column=? AND tile_row=?",
                    (self.zoom, column, row),
                ).fetchone()
                if value:
                    pending.append((column, row, value[0]))
            fresh = source.execute(
                "SELECT rowid,tile_column,tile_row,tile_data FROM building_presence NOT INDEXED "
                "WHERE rowid>? AND zoom_level=? ORDER BY rowid LIMIT ?",
                (last_rowid, self.zoom, limit),
            ).fetchall()
            pending.extend((value[1], value[2], value[3]) for value in fresh)
            cursor = fresh[-1][0] if fresh else source.execute(
                "SELECT COALESCE(max(rowid),0) FROM building_presence"
            ).fetchone()[0]
        with self.connection() as connection:
            revision = connection.execute("SELECT revision FROM review_state WHERE id=1").fetchone()[0]
            scored = []
            for column, row, payload in pending:
                with Image.open(io.BytesIO(payload)) as image:
                    pixels = np.asarray(image)
                    probability = (pixels if pixels.ndim == 2 else pixels[..., 0]).astype(np.float32) / 100
                score = self.score_probability(connection, column, row, probability)
                scored.append((column, row, key, *score))
            # Rasterization runs without a write lock. If an edit landed during
            # computation, retry this batch against the new labels.
            connection.execute("BEGIN IMMEDIATE")
            try:
                if connection.execute("SELECT revision FROM review_state WHERE id=1").fetchone()[0] != revision:
                    connection.rollback()
                    return 1
                connection.executemany("INSERT OR REPLACE INTO review_scores "
                                       "(tile_x,tile_y,model_key,disagreement,uncertainty,evidence,bce,dice) "
                                       "VALUES (?,?,?,?,?,?,?,?)", scored)
                connection.executemany("DELETE FROM review_score_jobs WHERE tile_x=? AND tile_y=?", jobs)
                connection.execute("UPDATE review_score_state SET last_rowid=? WHERE model_key=?", (cursor, key))
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return len(jobs) + len(fresh)

    def start_scoring(self):
        self.scoring_stop = threading.Event()
        self.scoring_error = None

        def work():
            while not self.scoring_stop.is_set():
                try:
                    count = self.score_predictions()
                    self.scoring_error = None
                except (sqlite3.Error, OSError) as error:
                    self.scoring_error = str(error)
                    count = 0
                if not count:
                    self.scoring_stop.wait(2)

        self.scoring_thread = threading.Thread(target=work, name="review-priority-scoring", daemon=True)
        self.scoring_thread.start()

    def queue_info(self):
        path = self.prediction_path()
        key = self.model_key(path)
        with self.connection() as connection:
            cached = getattr(self, "_queue_summary_cache", None)
            if cached is not None and cached[0] == key and monotonic() - cached[1] < 5:
                return {**cached[2], "predictions": str(path) if path else None,
                        "error": getattr(self, "scoring_error", None)}
            result = connection.execute(
                "SELECT count(*) AS scored, "
                "sum(CASE WHEN COALESCE(t.status,'') IN ('','unreviewed') AND s.disagreement>=4 THEN 1 ELSE 0 END) AS wrong, "
                "sum(CASE WHEN COALESCE(t.status,'') IN ('','unreviewed') AND s.evidence>0 AND s.uncertainty>0.1 THEN 1 ELSE 0 END) AS uncertain, "
                "sum(CASE WHEN s.bce IS NOT NULL THEN 1 ELSE 0 END) AS bce_scored, "
                "sum(CASE WHEN s.dice IS NOT NULL THEN 1 ELSE 0 END) AS dice_scored "
                # Scan in tile order rather than loss order: the latter causes
                # random table reads across the whole full-tile prediction set.
                "FROM review_scores s INDEXED BY sqlite_autoindex_review_scores_1 "
                "JOIN native_tiles_256 t USING(tile_x,tile_y) WHERE model_key=?",
                (key,),
            ).fetchone()
            summary = {"scored": result[0], "wrong": result[1] or 0, "uncertain": result[2] or 0,
                       "bce_scored": result[3] or 0, "dice_scored": result[4] or 0}
            # The browser polls every five seconds. Share the expensive full-set
            # tally across tabs; actual navigation and edits always query live.
            self._queue_summary_cache = (key, monotonic(), summary)
        return {**summary, "predictions": str(path) if path else None,
                "error": getattr(self, "scoring_error", None)}

    def probability(self, column, row):
        path = self.prediction_path()
        if not path:
            return None, None
        try:
            with self.source_connection(path) as connection:
                result = connection.execute(
                    "SELECT tile_data FROM building_presence "
                    "WHERE zoom_level=? AND tile_column=? AND tile_row=?", (self.zoom, column, row),
                ).fetchone()
            if not result:
                return None, path
            with Image.open(io.BytesIO(result[0])) as image:
                pixels = np.asarray(image)
                probability = pixels if pixels.ndim == 2 else pixels[..., 0]
                return probability.astype(np.float32) / 100, path
        except sqlite3.OperationalError:
            # The training notebook may be committing or renaming this output.
            return None, path

    def building_rows(self, connection, bounds):
        minimum_x, minimum_y, maximum_x, maximum_y = bounds
        return connection.execute(
            "SELECT b.* FROM buildings b JOIN rtree_buildings_geom r ON b.fid=r.id "
            "WHERE r.minx<=? AND r.maxx>=? AND r.miny<=? AND r.maxy>=? ORDER BY b.fid",
            (maximum_x, minimum_x, maximum_y, minimum_y),
        ).fetchall()

    @staticmethod
    def feature(row):
        return {
            "type": "Feature", "id": row["fid"],
            "geometry": mapping(unpack_geometry(row["geom"])),
            "properties": {key: row[key] for key in row.keys() if key not in ("geom", "fid")},
        }

    def suggestions(self, column, row, features):
        probability, path = self.probability(column, row)
        if probability is None:
            return [], str(path) if path else None, False
        tile = box(*self.tile_bounds(column, row))
        transform_grid = from_bounds(*tile.bounds, 256, 256)
        current = [feature for feature in features if shape(feature["geometry"]).intersects(tile)]
        label_mask = np.zeros((256, 256), dtype=np.uint8)
        proposals = []
        masks = {}
        for feature in current:
            mask = rasterize([(feature["geometry"], 1)], out_shape=(256, 256),
                             transform=transform_grid, dtype="uint8")
            masks[feature["id"]] = mask.astype(bool)
            label_mask |= mask
            if mask.any() and float(probability[mask.astype(bool)].mean()) < 0.12:
                proposals.append({
                    "kind": "remove", "feature_id": feature["id"], "geometry": feature["geometry"],
                    "score": float(1 - probability[mask.astype(bool)].mean()),
                })
        components, _ = ndimage.label(probability >= SUGGESTION_THRESHOLD, structure=np.ones((3, 3)))
        sizes = np.bincount(components.ravel())
        best_matches = {}
        for fid, building_mask in masks.items():
            identifiers, counts = np.unique(components[building_mask], return_counts=True)
            for identifier, count in zip(identifiers, counts):
                if identifier and count > best_matches.get(identifier, (0, None))[0]:
                    best_matches[identifier] = (int(count), fid)
        for geometry, component in shapes(components.astype(np.int32), mask=components > 0,
                                          transform=transform_grid, connectivity=8):
            component = int(component)
            if sizes[component] < 4:
                continue
            candidate = shapely.make_valid(shape(geometry))
            if candidate.geom_type not in ("Polygon", "MultiPolygon"):
                continue
            fitted, fitted_shape = self.fit_suggestion(candidate, tile)
            geometry = mapping(fitted)
            mask = components == component
            confidence = float(probability[mask].mean())
            overlap = int((label_mask.astype(bool) & mask).sum()) / sizes[component]
            if overlap < 0.2:
                proposals.append({"kind": "add", "geometry": geometry, "score": confidence,
                                  "fitted_shape": fitted_shape})
            elif confidence > 0.5:
                if component not in best_matches:
                    continue
                intersection, fid = best_matches[component]
                building_mask = masks[fid]
                union = int((mask | building_mask).sum())
                ratio = sizes[component] / max(1, building_mask.sum())
                if intersection and 0.2 < intersection / union < 0.7 and 0.4 < ratio < 2.5:
                    proposals.append({"kind": "reshape", "feature_id": fid,
                                      "geometry": geometry, "score": confidence, "fitted_shape": fitted_shape})
        proposals.sort(key=lambda proposal: -proposal["score"])
        with self.connection() as connection:
            decided = {value[0] for value in connection.execute("SELECT proposal_key FROM review_proposals")}
        pending = []
        for index, proposal in enumerate(proposals):
            proposal["id"] = index
            identity = [path.name.replace(".partial.gpkg", ".gpkg"), column, row,
                        proposal["kind"], proposal.get("feature_id"), proposal["geometry"]]
            proposal["key"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            if proposal["key"] not in decided:
                pending.append(proposal)
        return pending[:100], str(path), True

    def read_tile(self, column, row):
        model_key = self.model_key(self.prediction_path())
        with self.connection() as connection:
            centre = connection.execute(
                "SELECT * FROM native_tiles_256 WHERE tile_x=? AND tile_y=?", (column, row),
            ).fetchone()
            if not centre:
                raise KeyError("This imagery tile is unavailable.")
            building_count = connection.execute(
                f"SELECT {self.building_count_sql()} FROM native_tiles_256 t WHERE tile_x=? AND tile_y=?",
                (column, row),
            ).fetchone()[0]
            neighbours = connection.execute(
                "SELECT tile_x,tile_y,capture_date,status,is_empty FROM native_tiles_256 "
                "WHERE tile_x BETWEEN ? AND ? AND tile_y BETWEEN ? AND ? ORDER BY tile_y,tile_x",
                (column - 1, column + 1, row - 1, row + 1),
            ).fetchall()
            west, _, _, north = self.tile_bounds(column - 1, row - 1)
            bounds = (west, north - 3 * self.span, west + 3 * self.span, north)
            features = [self.feature(value) for value in self.building_rows(connection, bounds)]
            revision = connection.execute("SELECT revision FROM review_state WHERE id=1").fetchone()[0]
            history = connection.execute(
                "SELECT description FROM review_history WHERE undone=0 ORDER BY id DESC LIMIT 1"
            ).fetchone()
            score = connection.execute(
                "SELECT bce,dice,disagreement,uncertainty FROM review_scores WHERE model_key=? AND tile_x=? AND tile_y=?",
                (model_key, column, row),
            ).fetchone()
        proposals, model_path, available = self.suggestions(column, row, features)
        with self.source_connection(self.building_source) as source:
            original_features = [self.feature(value) for value in self.building_rows(source, bounds)]
        return {
            "column": column, "row": row, "span": self.span, "bounds": bounds,
            "status": centre["status"] or "unreviewed", "is_empty": bool(centre["is_empty"]),
            "building_count": building_count,
            "tiles": [dict(value) for value in neighbours], "features": features,
            "original_features": original_features,
            "proposals": proposals, "prediction_available": available, "prediction_path": model_path,
            "suggestion_threshold": SUGGESTION_THRESHOLD,
            "revision": revision, "undo_description": history[0] if history else None,
            "bce": score[0] if score else None,
            "dice": score[1] if score else None,
            "model_key": model_key,
            "queue_scores": {"bce": score[0], "dice": score[1], "wrong": score[2], "uncertain": score[3]} if score else {},
        }

    def building_count_sql(self):
        # Count current labels, not predictions or a stale copy of source counts.
        # The spatial index narrows candidates before the exact intersection.
        return (
            "(SELECT count(*) FROM rtree_buildings_geom r JOIN buildings b ON b.fid=r.id "
            f"WHERE r.minx<(-180+(t.tile_x+1)*{self.span!r}) "
            f"AND r.maxx>(-180+t.tile_x*{self.span!r}) "
            f"AND r.miny<(90-t.tile_y*{self.span!r}) "
            f"AND r.maxy>(90-(t.tile_y+1)*{self.span!r}) "
            "AND ST_Intersects(b.geom,t.geom))"
        )

    def queue_conditions(self, tile_status, min_buildings=None, max_buildings=None):
        conditions = {
            "unreviewed": "COALESCE(t.status,'') IN ('','unreviewed')",
            "none": "COALESCE(t.status,'') IN ('','unreviewed')",
            "validated": "t.status='validated'",
            "bad": "t.status IN ('bad','problem')",
            "all": "1=1",
        }
        if tile_status not in conditions:
            raise ValueError("Unknown tile status filter.")
        for value in (min_buildings, max_buildings):
            if value is not None and (not isinstance(value, int) or value < 0):
                raise ValueError("Building limits must be non-negative whole numbers.")
        if min_buildings is not None and max_buildings is not None and min_buildings > max_buildings:
            raise ValueError("Minimum building count cannot exceed maximum.")
        where, parameters = conditions[tile_status], []
        if min_buildings is not None and max_buildings is not None:
            where += f" AND {self.building_count_sql()} BETWEEN ? AND ?"
            parameters += [min_buildings, max_buildings]
        elif min_buildings is not None:
            where += f" AND {self.building_count_sql()}>=?"
            parameters.append(min_buildings)
        elif max_buildings is not None:
            where += f" AND {self.building_count_sql()}<=?"
            parameters.append(max_buildings)
        return where, parameters

    def next_tile(self, column=None, row=None, direction=1, status="unreviewed", *, rank_score=None, rank_model=None,
                  tile_status=None, min_buildings=None, max_buildings=None, reverse=False):
        if reverse:
            direction = -direction
        if status in ("wrong", "uncertain", "bce", "dice"):
            return self.ranked_tile(column, row, direction, status, rank_score, rank_model,
                                    tile_status=tile_status or "unreviewed",
                                    min_buildings=min_buildings, max_buildings=max_buildings)
        if status == "spatial":
            status = "unreviewed"
        where, parameters = self.queue_conditions(tile_status or status, min_buildings, max_buildings)
        with self.connection() as connection:
            if column is None and direction > 0:
                # Start near saved building labels, rather than at a remote empty corner.
                for value in connection.execute("SELECT geom FROM buildings LIMIT 100"):
                    point = unpack_geometry(value[0]).centroid
                    x, y = int((point.x + 180) / self.span), int((90 - point.y) / self.span)
                    found = connection.execute(
                        f"SELECT tile_x,tile_y FROM native_tiles_256 t WHERE tile_x=? AND tile_y=? "
                        f"AND {where}", [x, y, *parameters],
                    ).fetchone()
                    if found:
                        return list(found)
            comparison, order = (">", "ASC") if direction > 0 else ("<", "DESC")
            if column is not None:
                where += f" AND (tile_y,tile_x) {comparison} (?,?)"
                parameters += [row, column]
            found = connection.execute(
                f"SELECT tile_x,tile_y FROM native_tiles_256 t WHERE {where} "
                f"ORDER BY tile_y {order},tile_x {order} LIMIT 1", parameters,
            ).fetchone()
            return list(found) if found else None

    def ranked_tile(self, column, row, direction, status, rank_score=None, rank_model=None, *,
                    tile_status="unreviewed", min_buildings=None, max_buildings=None):
        key = self.model_key(self.prediction_path())
        if rank_model is not None and rank_model != key:
            raise ValueError("The prediction model changed. Reopen the queue to use its new ordering.")
        if rank_score is not None and not np.isfinite(rank_score):
            raise ValueError("Queue score must be finite.")
        field, criterion = {
            "wrong": ("disagreement", "s.disagreement>=4"),
            "uncertain": ("uncertainty", "s.evidence>0 AND s.uncertainty>0.1"),
            "bce": ("bce", "s.bce IS NOT NULL"),
            "dice": ("dice", "s.dice IS NOT NULL AND s.evidence>0"),
        }[status]
        filters, filter_parameters = self.queue_conditions(tile_status, min_buildings, max_buildings)
        where = f"s.model_key=? AND {filters} AND {criterion}"
        parameters = [key, *filter_parameters]
        order = (f"s.{field} DESC,s.tile_y,s.tile_x" if direction > 0
                 else f"s.{field},s.tile_y DESC,s.tile_x DESC")
        with self.connection() as connection:
            if column is not None:
                current = (rank_score,) if rank_score is not None else connection.execute(
                    f"SELECT {field} FROM review_scores WHERE model_key=? AND tile_x=? AND tile_y=?",
                    (key, column, row),
                ).fetchone()
                if current is None or current[0] is None:
                    raise ValueError("This tile is being rescored. Try Next again when its score is available.")
                if current:
                    comparison, tie = ("<", ">") if direction > 0 else (">", "<")
                    where += f" AND (s.{field}{comparison}? OR (s.{field}=? AND (s.tile_y,s.tile_x){tie}(?,?)))"
                    parameters.extend([current[0], current[0], row, column])
            found = connection.execute(
                "SELECT s.tile_x,s.tile_y FROM review_scores s "
                f"JOIN native_tiles_256 t USING(tile_x,tile_y) WHERE {where} ORDER BY {order} LIMIT 1",
                parameters,
            ).fetchone()
        return list(found) if found else None

    @staticmethod
    def snapshot(row):
        if row is None:
            return None
        return {key: value.hex() if isinstance(value, bytes) else value for key, value in dict(row).items()}

    def invalidate_scores(self, connection, changes):
        for change in changes:
            if change["table"] != "buildings":
                continue
            for version in ("before", "after"):
                if change[version] is None:
                    continue
                west, south, east, north = unpack_geometry(bytes.fromhex(change[version]["geom"])).bounds
                bounds = (int((west + 180) / self.span), int((east + 180) / self.span),
                          int((90 - north) / self.span), int((90 - south) / self.span))
                connection.execute(
                    "INSERT OR IGNORE INTO review_score_jobs "
                    "SELECT DISTINCT tile_x,tile_y FROM review_scores "
                    "WHERE tile_x BETWEEN ? AND ? AND tile_y BETWEEN ? AND ?", bounds,
                )
                connection.execute(
                    "DELETE FROM review_scores WHERE tile_x BETWEEN ? AND ? AND tile_y BETWEEN ? AND ?", bounds,
                )

    def apply(self, payload):
        column, row = int(payload["column"]), int(payload["row"])
        action = payload["action"]
        with self.connection() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                revision = connection.execute("SELECT revision FROM review_state WHERE id=1").fetchone()[0]
                if int(payload["revision"]) != revision:
                    raise ReviewConflict("The workspace changed. Reload the tile before editing again.")
                tile = connection.execute(
                    "SELECT * FROM native_tiles_256 WHERE tile_x=? AND tile_y=?", (column, row),
                ).fetchone()
                if tile is None:
                    raise ValueError("Unknown tile.")
                if action == "undo":
                    result = self.undo(connection)
                else:
                    changes = []

                    def record(table, fid, before):
                        after = connection.execute(f'SELECT * FROM "{table}" WHERE fid=?', (fid,)).fetchone()
                        changes.append({"table": table, "fid": fid,
                                        "before": self.snapshot(before), "after": self.snapshot(after)})

                    if action in ("update", "circle", "rectangle", "delete"):
                        fid = int(payload["feature_id"])
                        before = connection.execute("SELECT * FROM buildings WHERE fid=?", (fid,)).fetchone()
                        if before is None:
                            raise ReviewConflict("This building has already been removed.")
                        if action == "delete":
                            connection.execute("DELETE FROM buildings WHERE fid=?", (fid,))
                        else:
                            geometry = (unpack_geometry(before["geom"]) if action in ("circle", "rectangle")
                                        else editable_geometry(payload["geometry"]))
                            geometry = self.regularize(geometry, action if action in ("circle", "rectangle")
                                                       else payload.get("regularize"))
                            self.check_context(geometry, column, row)
                            connection.execute("UPDATE buildings SET geom=? WHERE fid=?",
                                               (pack_geometry(geometry), fid))
                        record("buildings", fid, before)
                    elif action == "add":
                        geometry = editable_geometry(payload["geometry"])
                        geometry = self.regularize(geometry, payload.get("regularize"))
                        self.check_context(geometry, column, row)
                        fid = connection.execute("INSERT INTO buildings(geom) VALUES (?)",
                                                 (pack_geometry(geometry),)).lastrowid
                        record("buildings", fid, None)
                    elif action == "reject":
                        pass
                    elif action in ("validated", "bad", "unreviewed"):
                        boundary = box(*self.tile_bounds(column, row))
                        has_buildings = any(
                            unpack_geometry(value["geom"]).intersects(boundary)
                            for value in self.building_rows(connection, boundary.bounds)
                        )
                        connection.execute("UPDATE native_tiles_256 SET status=?,is_empty=? WHERE fid=?",
                                           (action, int(action == "validated" and not has_buildings), tile["fid"]))
                        record("native_tiles_256", tile["fid"], tile)
                    else:
                        raise ValueError("Unknown edit action.")
                    if payload.get("proposal_key"):
                        key = str(payload["proposal_key"])
                        before = connection.execute(
                            "SELECT * FROM review_proposals WHERE proposal_key=?", (key,),
                        ).fetchone()
                        if before is not None:
                            raise ReviewConflict("This proposal has already been reviewed.")
                        decision_fid = connection.execute(
                            "INSERT INTO review_proposals(proposal_key,decision) VALUES (?,?)",
                            (key, "rejected" if action == "reject" else "accepted"),
                        ).lastrowid
                        record("review_proposals", decision_fid, None)
                    elif action == "reject":
                        raise ValueError("A proposal key is required.")
                    description = {"update": "Edit building geometry", "circle": "Make circular",
                                   "rectangle": "Make rectangular",
                                   "delete": "Delete building", "add": "Add building",
                                   "validated": "Validate tile", "bad": "Mark bad imagery",
                                   "unreviewed": "Mark unreviewed", "reject": "Reject model proposal"}[action]
                    connection.execute(
                        "INSERT INTO review_history(created_at,description,tile_x,tile_y,changes) VALUES (?,?,?,?,?)",
                        (datetime.now(timezone.utc).isoformat(), description, column, row, json.dumps(changes)),
                    )
                    self.invalidate_scores(connection, changes)
                    result = {"description": description, "column": column, "row": row}
                    if action in ("add", "update", "circle", "rectangle"):
                        result["feature_id"] = fid
                connection.execute("UPDATE review_state SET revision=revision+1 WHERE id=1")
                connection.execute(
                    "UPDATE gpkg_contents SET last_change=strftime('%Y-%m-%dT%H:%M:%fZ','now') "
                    "WHERE table_name IN ('buildings','native_tiles_256')"
                )
                connection.commit()
                return result
            except Exception:
                connection.rollback()
                raise

    def fit_suggestion(self, geometry, tile):
        """Prefer simple roof shapes only when they closely match the predicted area."""
        # A clipped roof or disconnected component is not a complete shape to fit.
        if geometry.geom_type != "Polygon" or geometry.interiors or geometry.distance(tile.boundary) < self.span / 256 * .01:
            return geometry, "contour"
        metric = transform(self.to_metric, geometry)
        origin = metric.centroid
        metric = translate(metric, xoff=-origin.x, yoff=-origin.y)
        pixel = np.sqrt(transform(self.to_metric, tile).area) / 256
        candidates = []
        for kind in ("circle", "rectangle"):
            candidate = transform(self.to_metric, self.regularize(geometry, kind))
            candidates.append((kind, translate(candidate, xoff=-origin.x, yoff=-origin.y)))
        rectangle = metric.minimum_rotated_rectangle
        corners = np.asarray(rectangle.exterior.coords)
        edge = corners[1] - corners[0]
        angle = float(np.degrees(np.arctan2(edge[1], edge[0])))
        aligned = rotate(metric, -angle, origin=metric.centroid)
        simplified = aligned.simplify(pixel * .75, preserve_topology=True)
        points = np.asarray(simplified.exterior.coords)
        # Group adjacent edges by their nearest axis, then intersect the fitted
        # horizontal/vertical lines. This keeps concave L/T-shaped outlines.
        runs = []
        for start, end in zip(points[:-1], points[1:]):
            delta = end - start
            length = float(np.linalg.norm(delta))
            if length == 0:
                continue
            horizontal = abs(delta[0]) >= abs(delta[1])
            position = float((start[1] + end[1]) / 2 if horizontal else (start[0] + end[0]) / 2)
            if runs and runs[-1][0] == horizontal:
                runs[-1][1] += position * length
                runs[-1][2] += length
            else:
                runs.append([horizontal, position * length, length])
        if len(runs) > 1 and runs[0][0] == runs[-1][0]:
            runs[0][1] += runs[-1][1]
            runs[0][2] += runs[-1][2]
            runs.pop()
        if 6 <= len(runs) <= 20:
            outline = []
            for previous, current in zip(runs[-1:] + runs[:-1], runs):
                horizontal, vertical = (current, previous) if current[0] else (previous, current)
                outline.append((vertical[1] / vertical[2], horizontal[1] / horizontal[2]))
            orthogonal = Polygon(outline)
            if orthogonal.is_valid and not orthogonal.is_empty:
                candidates.append(("right-angled", rotate(orthogonal, angle, origin=metric.centroid)))
        qualified = []
        for kind, candidate in candidates:
            similarity = metric.intersection(candidate).area / metric.union(candidate).area
            minimum = .88 if kind == "circle" else .85
            if similarity >= minimum:
                qualified.append((similarity, kind, candidate))
        if not qualified:
            return geometry, "contour"
        _, kind, fitted = max(qualified, key=lambda value: value[0] - (.02 if value[1] == "right-angled" else 0))
        return transform(self.to_geographic, translate(fitted, xoff=origin.x, yoff=origin.y)), kind

    def regularize(self, geometry, kind):
        if kind is None:
            return geometry
        metric = transform(self.to_metric, geometry)
        origin = metric.centroid
        metric = translate(metric, xoff=-origin.x, yoff=-origin.y)
        if kind == "circle":
            result = metric.centroid.buffer(np.sqrt(metric.area / np.pi), quad_segs=16)
        elif kind == "rectangle":
            result = metric.minimum_rotated_rectangle
            # Enclosing boxes inflate ragged prediction outlines. Retain the
            # fitted orientation/aspect ratio while preserving area and centre.
            factor = np.sqrt(metric.area / result.area)
            result = scale(result, xfact=factor, yfact=factor, origin="centroid")
            result = translate(result, xoff=metric.centroid.x - result.centroid.x,
                               yoff=metric.centroid.y - result.centroid.y)
        else:
            raise ValueError("Unknown building shape.")
        return MultiPolygon([transform(self.to_geographic, translate(result, xoff=origin.x, yoff=origin.y))])

    def check_context(self, geometry, column, row):
        west, _, _, north = self.tile_bounds(column - 1, row - 1)
        if not box(west, north - self.span * 3, west + self.span * 3, north).intersects(geometry):
            raise ValueError("The building is outside the visible review area.")

    def undo(self, connection):
        operation = connection.execute(
            "SELECT * FROM review_history WHERE undone=0 ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if operation is None:
            raise ValueError("There are no edits to undo.")
        for change in reversed(json.loads(operation["changes"])):
            table, fid, before, after = change["table"], change["fid"], change["before"], change["after"]
            current = connection.execute(f'SELECT * FROM "{table}" WHERE fid=?', (fid,)).fetchone()
            if self.snapshot(current) != after:
                raise ReviewConflict("This record was changed outside the app. Undo would overwrite that change.")
            connection.execute(f'DELETE FROM "{table}" WHERE fid=?', (fid,))
            if before is not None:
                if "geom" in before:
                    before["geom"] = bytes.fromhex(before["geom"])
                columns = ",".join(f'"{name}"' for name in before)
                placeholders = ",".join("?" for _ in before)
                connection.execute(f'INSERT INTO "{table}"({columns}) VALUES ({placeholders})', list(before.values()))
        self.invalidate_scores(connection, json.loads(operation["changes"]))
        connection.execute("UPDATE review_history SET undone=1 WHERE id=?", (operation["id"],))
        return {"description": "Undo: " + operation["description"],
                "column": operation["tile_x"], "row": operation["tile_y"]}
