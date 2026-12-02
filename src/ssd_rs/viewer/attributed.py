"""Count-density change for the web viewer: analytic product and tile pyramid.

This is the production path for the representation validated in
``notebooks/viewer_count_density_scaling.ipynb`` and recorded in
``docs/viewer_design.md`` section 5.  It replaces the released scheme's
extensive changed-cell counts, whose magnitude grows with pixel area and so
needs a saturation constant and browser floors that vary per zoom.

Two products, because they answer different questions:

**Analytic evidence COG** (source grid, four ``uint16`` bands).  Written by
:func:`write_attributed_evidence_cog` from two annual count rasters.  Change is
detected on a support fixed in ground units and then attributed back to the
analytic grid, so the bands separate *whether* a place changed from *where*:

1. ``loss_density`` — attributed buildings per hectare lost, on the analytic
   cells the change was attributed to and 0 elsewhere, times
   :data:`DENSITY_SCALE`.  Being the attributed field rather than the support's
   tested value, its integral over any region is the building count for that
   region, so a pyramid built from it can report "buildings lost in view".
2. ``gain_density`` — likewise for gain.
3. ``changed_area`` — :data:`AREA_UNIT` where this cell's support cell held a
   significant change of either direction, so averaging gives the share of
   ground that changed.
4. ``stable_area`` — :data:`AREA_UNIT` where later-epoch buildings did not
   change.

**No nodata value is declared**, deliberately: 0 means "no evidence here", which
is information.  Declaring it as nodata would make GDAL *exclude* those cells
from average resampling, so a pixel with 4% loss coverage would report a 100%
share and every overview and coarse tile would saturate.

**Web tile pyramid** (Web Mercator, three ``uint8`` channels).  Built by
:func:`build_attributed_mbtiles`.  Each channel is a *finished display
quantity*, not raw evidence:

- ``R`` — changed-area share, 0 unless the pixel's *net* attributed buildings
  are a loss.
- ``G`` — the same share, 0 unless the net is a gain.
- ``B`` — unchanged-building area share.

Direction is the sign of the net attributed buildings, which is the project's
own metric and is additive, so it survives aggregation unchanged.  Opacity is
the share of ground that changed in either direction: hue already says which way
it went, so splitting the share by direction would understate how much of a
mixed pixel actually changed.

All three are fractions of the display pixel, so they are scale-free by
construction: ``alpha = floor + (1 - floor) * channel / 255`` is the whole
browser-side transform, with one constant floor and no zoom argument.  The
significance decision is not re-litigated in the browser because it is a
statistical judgement, not a styling choice.
"""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import io
import math
from pathlib import Path
import sqlite3
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

from .density import (
    COUNT_DENSITY_PER_HECTARE,
    ChangeModel,
    attribute_change,
    hectares_per_cell,
)
from .tiles import TILE_SIZE, TMS, _dataset, tiles_for_blocks

#: Bands of the analytic evidence product, in order.  Every band is *intensive*
#: — a density or an area share — which is what makes the pyramid exact: the mean
#: of an intensive field over a parent pixel is the same whether it is computed
#: from the source or from four already-averaged children.  An extensive band
#: (a raw count) would not have that property, and neither would the released
#: scheme's changed-cell sums.
EVIDENCE_BANDS = ("loss_density", "gain_density", "changed_area", "stable_area")

#: Stored units per building per hectare in the density bands.  A fully cleared
#: 9.55 m cell holding one building is about 110 buildings per hectare, so this
#: keeps three decimal digits of a building inside ``uint16``.
DENSITY_SCALE = 100.0

#: Stored units for a fully covered area share, so a share reads as basis points.
AREA_UNIT = 10_000.0

#: Annual count rasters store ``building_fractional_count`` times this factor as
#: ``uint16``.  The label archive uses 10 000 for its three-band product, but a
#: single-band count raster can afford better: one 9.55 m cell holds about 274
#: units per building here, so quantisation costs about 0.004 buildings per cell
#: instead of 0.04, and uint16 still spans 239 buildings in one cell — far
#: beyond anything physical.  Coarser scaling matters because a support cell
#: sums thousands of cells, where a systematic half-unit bias would accumulate.
#: Earth Engine *cannot* write a GeoTIFF band scale, so an export carries this
#: constant only in its manifest and a caller must pass it on when it is not the
#: default — a mismatch is silent and rescales every count.
#: :func:`write_annual_mosaic_vrt` stamps it into the mosaic it builds, and
#: :func:`write_attributed_evidence_cog` honours a declared band scale over this
#: default, so everything downstream of the mosaic is self-describing.
DEFAULT_COUNT_SCALE = 100_000.0

#: Nodata of the annual ``uint16`` count product.
ANNUAL_COUNT_NODATA = 65535

#: Ground support the significance test runs on, in metres.  Chosen in the
#: notebook's support sweep: 95 m recovers only a tenth of a known rural
#: clearance because a tukul compound cannot beat counting noise on its own.
DEFAULT_SUPPORT_METRES = 570.0

#: Web-tile channel floor. A pixel carrying ink always encodes at least this,
#: so a detection smaller than one national-zoom pixel cannot be quantised away.
MINIMUM_CHANGE_CHANNEL = 1

#: Archive schema string. ``app.js`` dispatches its decoder on this, so a new
#: release can change representation without breaking a pinned older one.
ARCHIVE_SCHEMA = "ssd-viewer-attributed-density-v1"

#: numpy dtype names to the VRT spelling of the same type.
_VRT_TYPES = {"uint8": "Byte", "uint16": "UInt16", "int16": "Int16",
              "uint32": "UInt32", "int32": "Int32",
              "float32": "Float32", "float64": "Float64"}


def density_from_stored(values: np.ndarray,
                        count_scale: float = DEFAULT_COUNT_SCALE) -> np.ndarray:
    """Convert stored annual count units to buildings per hectare.

    Args:
        values: Raw ``uint16`` values from an annual count raster.
        count_scale: Stored units per unit ``building_fractional_count``.

    Returns:
        Buildings per hectare, independent of the raster's cell size — see
        :data:`density.COUNT_DENSITY_PER_HECTARE`.

    Raises:
        ValueError: If ``count_scale`` is not positive.
    """
    if count_scale <= 0:
        raise ValueError("count_scale must be positive")
    return np.asarray(values, dtype=np.float64) * (
        COUNT_DENSITY_PER_HECTARE / count_scale)


def write_annual_mosaic_vrt(
    shard_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    bounds: tuple[float, float, float, float] | None = None,
    nodata: int = ANNUAL_COUNT_NODATA,
    count_scale: float | None = None,
) -> Path:
    """Mosaic same-grid annual count shards into a VRT, without copying pixels.

    Earth Engine splits a national export into shards, and ``skipEmptyTiles``
    means different years keep *different* shard sets. The classifier requires
    two annual rasters on one identical grid, so pass the same ``bounds`` for
    every year — the union over all years — and each VRT then describes the same
    grid with uncovered ground reading as nodata.

    A VRT rather than a real mosaic because the national grid is about 17
    gigapixels: copying it would cost tens of gigabytes for no benefit. It has no
    overviews, which no longer matters — the tile pyramid reads the source only
    at its finest zoom, where source and destination resolution agree.

    Args:
        shard_paths: Single-band shards sharing a CRS and pixel lattice.
        output_path: Destination ``.vrt`` path.
        bounds: Grid extent as ``(west, south, east, north)`` in the shards' CRS.
            Defaults to the union of the shards themselves.
        nodata: Value reported for ground no shard covers.
        count_scale: Stored units per unit fractional count, written into the VRT
            as the band scale. Earth Engine cannot set a band scale on its
            exports, so stamping it here is what makes the mosaic
            self-describing; without it a reader has to be told the constant
            separately and a mismatch is silent. Defaults to whatever the shards
            themselves declare.

    Returns:
        ``output_path``.

    Raises:
        ValueError: If no shards are given, or they disagree on CRS, band count,
            data type or pixel lattice.
    """
    import rasterio

    shard_paths = [Path(path) for path in shard_paths]
    if not shard_paths:
        raise ValueError("at least one shard is required")
    shards = []
    reference = None
    for path in shard_paths:
        with rasterio.open(path) as source:
            if source.count != 1:
                raise ValueError(f"{path} is not single-band")
            record = {
                "path": path, "crs": source.crs, "dtype": source.dtypes[0],
                "transform": source.transform, "width": source.width,
                "height": source.height, "block": source.block_shapes[0],
                "scale": (source.scales or (1.0,))[0],
            }
            if reference is None:
                reference = record
            elif (record["crs"], record["dtype"]) != (reference["crs"], reference["dtype"]):
                raise ValueError(f"{path} disagrees on CRS or data type")
            elif (abs(record["transform"].a - reference["transform"].a) > 1e-9
                  or abs(record["transform"].e - reference["transform"].e) > 1e-9):
                raise ValueError(f"{path} disagrees on pixel size")
            shards.append(record)
    pixel_x, pixel_y = reference["transform"].a, reference["transform"].e
    origin_x, origin_y = reference["transform"].c, reference["transform"].f
    for record in shards:
        offset_x = (record["transform"].c - origin_x) / pixel_x
        offset_y = (record["transform"].f - origin_y) / pixel_y
        if abs(offset_x - round(offset_x)) > 1e-6 or abs(offset_y - round(offset_y)) > 1e-6:
            raise ValueError(f"{record['path']} is not on the shared pixel lattice")

    if bounds is None:
        west = min(record["transform"].c for record in shards)
        north = max(record["transform"].f for record in shards)
        east = max(record["transform"].c + record["width"] * pixel_x for record in shards)
        south = min(record["transform"].f + record["height"] * pixel_y for record in shards)
    else:
        west, south, east, north = bounds
        # Snap onto the shards' lattice so no source lands on a half pixel.
        west = origin_x + math.floor((west - origin_x) / pixel_x) * pixel_x
        north = origin_y + math.floor((north - origin_y) / pixel_y) * pixel_y
    width = max(1, math.ceil((east - west) / pixel_x))
    height = max(1, math.ceil((north - south) / -pixel_y))

    sources = []
    for record in shards:
        left = round((record["transform"].c - west) / pixel_x)
        top = round((record["transform"].f - north) / pixel_y)
        block_y, block_x = record["block"]
        sources.append(f"""    <ComplexSource>
      <SourceFilename relativeToVRT="0">{escape(str(record["path"].resolve()))}</SourceFilename>
      <SourceBand>1</SourceBand>
      <SourceProperties RasterXSize="{record["width"]}" RasterYSize="{record["height"]}"
        DataType="{_VRT_TYPES[record["dtype"]]}" BlockXSize="{block_x}" BlockYSize="{block_y}"/>
      <SrcRect xOff="0" yOff="0" xSize="{record["width"]}" ySize="{record["height"]}"/>
      <DstRect xOff="{left}" yOff="{top}" xSize="{record["width"]}" ySize="{record["height"]}"/>
      <NODATA>{nodata}</NODATA>
    </ComplexSource>""")
    scale = 1.0 / count_scale if count_scale else reference["scale"]
    scale_element = f"\n    <Scale>{scale!r}</Scale>" if scale not in (0.0, 1.0) else ""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(f"""<VRTDataset rasterXSize="{width}" rasterYSize="{height}">
  <SRS>{escape(reference["crs"].to_wkt())}</SRS>
  <GeoTransform>{west!r}, {pixel_x!r}, 0.0, {north!r}, 0.0, {pixel_y!r}</GeoTransform>
  <VRTRasterBand dataType="{_VRT_TYPES[reference["dtype"]]}" band="1">
    <NoDataValue>{nodata}</NoDataValue>{scale_element}
    <Description>building_fractional_count</Description>
{chr(10).join(sources)}
  </VRTRasterBand>
</VRTDataset>
""")
    return output_path


def aligned_annual_vrts(
    before_paths: Sequence[str | Path],
    after_paths: Sequence[str | Path],
    output_directory: str | Path,
    *,
    nodata: int = ANNUAL_COUNT_NODATA,
    count_scale: float | None = None,
) -> tuple[Path, Path]:
    """Mosaic two epochs' shards onto one shared grid.

    The union of both epochs' extents, so a year whose empty shards were skipped
    still describes the same grid as the other year.
    """
    import rasterio

    output_directory = Path(output_directory)
    extents = []
    for paths in (before_paths, after_paths):
        for path in paths:
            with rasterio.open(path) as source:
                extents.append(source.bounds)
    if not extents:
        raise ValueError("at least one shard is required per epoch")
    union = (min(e.left for e in extents), min(e.bottom for e in extents),
             max(e.right for e in extents), max(e.top for e in extents))
    return (
        write_annual_mosaic_vrt(before_paths, output_directory / "before.vrt",
                                bounds=union, nodata=nodata, count_scale=count_scale),
        write_annual_mosaic_vrt(after_paths, output_directory / "after.vrt",
                                bounds=union, nodata=nodata, count_scale=count_scale),
    )


def attributed_bands(
    before_stored: np.ndarray,
    after_stored: np.ndarray,
    valid: np.ndarray,
    *,
    scale_metres: float,
    support_factor: int,
    model: ChangeModel | None = None,
    tolerance_cells: int = 1,
    count_scale: float = DEFAULT_COUNT_SCALE,
) -> np.ndarray:
    """Return the four analytic evidence bands for one window.

    Args:
        before_stored: Earlier-epoch stored count units on the analytic grid.
        after_stored: Later-epoch stored count units.
        valid: True where both epochs have source data.
        scale_metres: Analytic cell size.
        support_factor: Analytic cells per support cell along each axis.
        model: Significance rules for the support-scale test.
        tolerance_cells: Attribution dilation radius in analytic cells.
        count_scale: Stored units per unit ``building_fractional_count``.

    Returns:
        A ``(4, height, width)`` ``uint16`` array ordered as
        :data:`EVIDENCE_BANDS`.
    """
    hectares = hectares_per_cell(scale_metres)
    before_counts = density_from_stored(before_stored, count_scale) * hectares
    after_counts = density_from_stored(after_stored, count_scale) * hectares
    observed = np.where(valid, 1.0, 0.0)
    change = attribute_change(
        np.where(valid, before_counts, 0.0), np.where(valid, after_counts, 0.0), observed,
        fine_scale_metres=scale_metres, support_factor=support_factor,
        model=model, tolerance_cells=tolerance_cells)
    stored = np.empty((len(EVIDENCE_BANDS), *change.valid.shape), dtype=np.float64)
    # The attributed residual, whose integral over any region is that region's
    # building count. A drawn cell keeps at least one unit so quantisation cannot
    # erase the ink it carries.
    for index, drawn in enumerate((change.loss_density, change.gain_density)):
        scaled = np.rint(drawn * DENSITY_SCALE)
        stored[index] = np.where(drawn > 0, np.maximum(scaled, 1.0), 0.0)
    stored[2] = change.changed * AREA_UNIT
    stored[3] = change.stable * AREA_UNIT
    return np.clip(stored, 0, np.iinfo(np.uint16).max).astype(np.uint16)


def write_attributed_evidence_cog(
    before_path: str | Path,
    after_path: str | Path,
    output_path: str | Path,
    *,
    support_metres: float = DEFAULT_SUPPORT_METRES,
    model: ChangeModel | None = None,
    tolerance_cells: int = 1,
    block_support_cells: int = 24,
    count_scale: float | None = None,
) -> Path:
    """Classify two annual count COGs into the analytic evidence product.

    Windows are whole numbers of support cells aligned to the raster origin and
    are read with a one-support-cell halo, so a support cell is never split
    across windows and every interior result is identical to a whole-raster
    run.  National products are therefore processed without holding a zone in
    memory.

    Args:
        before_path: Earlier-epoch single-band ``uint16`` count COG.
        after_path: Later-epoch count COG on the identical grid.
        output_path: Destination COG.
        support_metres: Ground support for the significance test.
        model: Significance rules; defaults to :class:`ChangeModel`.
        tolerance_cells: Attribution dilation radius in analytic cells.
        block_support_cells: Support cells per processing window along each axis.
        count_scale: Stored units per unit fractional count. Overrides the
            rasters' declared band scale; needed because an Earth Engine export
            cannot carry one.

    Returns:
        ``output_path``.

    Raises:
        ValueError: If the two rasters disagree on grid, CRS or band count, or
            if the support is not a whole multiple of the cell size.
    """
    import rasterio
    from rasterio.shutil import copy as raster_copy
    from rasterio.windows import Window

    before_path, after_path, output_path = map(Path, (before_path, after_path, output_path))
    with rasterio.open(before_path) as before, rasterio.open(after_path) as after:
        if (before.width, before.height, before.crs, before.transform) != (
                after.width, after.height, after.crs, after.transform):
            raise ValueError("annual count COGs must share grid, CRS and extent")
        if before.count != 1 or after.count != 1:
            raise ValueError("annual count products must be single-band COGs")
        scale_metres = abs(before.transform.a)
        support_factor = round(support_metres / scale_metres)
        if support_factor < 1:
            raise ValueError("support_metres must be at least one cell")
        nodata = before.nodata if before.nodata is not None else ANNUAL_COUNT_NODATA
        # A declared band scale wins over the default, but an Earth Engine export
        # cannot carry one, so `count_scale` has to be passed explicitly for
        # anything read straight from an export rather than from a mosaic VRT.
        band_scale = (before.scales or (1.0,))[0]
        if count_scale is None:
            if band_scale not in (0.0, 1.0) and before.scales == after.scales:
                count_scale = 1.0 / band_scale
            else:
                count_scale = DEFAULT_COUNT_SCALE
        block = block_support_cells * support_factor
        halo = support_factor
        profile = before.profile.copy()
        profile.update(driver="GTiff", count=len(EVIDENCE_BANDS), dtype="uint16",
                       tiled=True, blockxsize=512, blockysize=512,
                       compress="ZSTD", predictor=2, BIGTIFF="IF_SAFER")
        # 0 means "no evidence", which must average like any other value; see the
        # module docstring for what declaring it as nodata would do to shares.
        profile.pop("nodata", None)
        temporary = output_path.with_name(output_path.name + ".working.tif")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(temporary, "w", **profile) as output:
            for index, name in enumerate(EVIDENCE_BANDS, 1):
                output.set_band_description(index, name)
            for top in range(0, before.height, block):
                for left in range(0, before.width, block):
                    height = min(block, before.height - top)
                    width = min(block, before.width - left)
                    expanded = Window(left - halo, top - halo,
                                      width + 2 * halo, height + 2 * halo)
                    before_data = before.read(1, window=expanded, boundless=True,
                                              fill_value=nodata)
                    after_data = after.read(1, window=expanded, boundless=True,
                                            fill_value=nodata)
                    valid = (before_data != nodata) & (after_data != nodata)
                    # Much of the country is valid ground with no buildings in
                    # either epoch, where nothing can change and every output
                    # band is zero. Skipping those is worth about 20x per
                    # window; testing only `valid.any()` would classify them.
                    if not valid.any() or not (
                            before_data[valid].any() or after_data[valid].any()):
                        continue
                    bands = attributed_bands(
                        before_data, after_data, valid, scale_metres=scale_metres,
                        support_factor=support_factor, model=model,
                        tolerance_cells=tolerance_cells, count_scale=count_scale)
                    core = bands[:, halo:halo + height, halo:halo + width]
                    output.write(core, window=Window(left, top, width, height))
            output.update_tags(
                PRODUCT="building_change_attributed",
                SCHEMA=ARCHIVE_SCHEMA,
                SUPPORT_METRES=f"{support_factor * scale_metres:.4f}",
                ANALYTIC_SCALE_METRES=f"{scale_metres:.4f}",
                COUNT_SCALE=f"{count_scale:.1f}",
                DENSITY_SCALE=f"{DENSITY_SCALE:.1f}",
                AREA_UNIT=f"{AREA_UNIT:.1f}",
                TOLERANCE_CELLS=str(tolerance_cells),
                SOURCE_BEFORE=str(before_path), SOURCE_AFTER=str(after_path),
            )
    raster_copy(temporary, output_path, driver="COG", compress="ZSTD", level=19,
                predictor=2, overview_resampling="average", BIGTIFF="IF_SAFER")
    temporary.unlink()
    return output_path


def evidence_block_bounds(source, target_metres: float = 512.0) -> list[tuple[float, ...]]:
    """Return WGS84 bounds of the cells that carry evidence, from an overview.

    ``tiles.nonempty_block_bounds`` finds occupied ground from the dataset mask,
    which cannot work here: this product declares no nodata (see the module
    docstring), so GDAL reports every pixel as valid and the index would cover
    the whole country. Emptiness for this product means *zero*, not *masked*.

    Reading full resolution to test that would be 142 GB, so the test runs on a
    COG overview near ``target_metres``. Safe because the two area bands hold
    :data:`AREA_UNIT` across a whole support cell wherever anything was detected,
    so an averaged overview cell cannot round a detection away — unlike the
    density bands, whose isolated single units could vanish.

    Args:
        source: Open evidence COG.
        target_metres: Ground resolution to test at; the coarsest overview no
            coarser than this is used.

    Returns:
        One ``(west, south, east, north)`` tuple per evidence-bearing cell.
    """
    from rasterio.warp import transform_bounds

    scale = abs(source.transform.a)
    factors = [1, *source.overviews(3)]
    factor = max((f for f in factors if f * scale <= target_metres), default=1)
    height, width = source.height // factor, source.width // factor
    occupied = np.zeros((height, width), dtype=bool)
    for band in (3, 4):  # changed_area, stable_area
        occupied |= source.read(band, out_shape=(height, width)) > 0
    rows, columns = np.nonzero(occupied)
    print(f"evidence index: {len(rows)} of {occupied.size} cells at "
          f"{factor * scale:.0f} m carry evidence "
          f"({100 * len(rows) / occupied.size:.1f}%)", flush=True)
    cell = factor * scale
    left, top = source.transform.c, source.transform.f
    return [
        transform_bounds(source.crs, "EPSG:4326",
                         left + column * cell, top - (row + 1) * cell,
                         left + (column + 1) * cell, top - row * cell)
        for row, column in zip(rows, columns)
    ]


def _source_fields(path: str, z: int, x: int, y: int) -> np.ndarray | None:
    """Read the analytic evidence under one tile as four float32 fields.

    Called only at the pyramid's finest zoom.  Every coarser level is averaged
    from the level below instead, so the source is read exactly once per area
    rather than once per zoom — see :func:`build_attributed_mbtiles`.
    """
    import rasterio
    from affine import Affine
    from rasterio.warp import Resampling, reproject

    source = _dataset(path)
    bounds = TMS.xy_bounds(x, y, z)
    transform = Affine((bounds.right - bounds.left) / TILE_SIZE, 0, bounds.left,
                       0, -(bounds.top - bounds.bottom) / TILE_SIZE, bounds.top)
    fields = np.zeros((len(EVIDENCE_BANDS), TILE_SIZE, TILE_SIZE), dtype=np.float32)
    for index in range(len(EVIDENCE_BANDS)):
        # Every band is intensive, so every band averages. src_nodata is left
        # unset on purpose: 0 is a real value and excluding it would turn a
        # sparse share into a saturated one.
        reproject(
            source=rasterio.band(source, index + 1), destination=fields[index],
            src_transform=source.transform, src_crs=source.crs,
            dst_transform=transform, dst_crs=TMS.rasterio_crs,
            resampling=Resampling.average, num_threads=1,
        )
    if not fields.any():
        return None
    return fields


def _average_children(children: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
    """Average four child tiles into their parent.

    Exact for these bands because all four are intensive: a parent pixel covers
    four child pixels of equal area, so their mean is the parent's mean. A
    missing child is a tile with no evidence, which is a true zero.

    The one place this differs from reading the source at the parent's own level
    is the source's outer extent, where GDAL renormalises a partly covered pixel
    over the part it covers while this counts the uncovered part as zero. For the
    national product that boundary lies in the publication buffer, where there is
    no evidence either way; a test asserts equality for every interior tile.
    """
    canvas = np.zeros((len(EVIDENCE_BANDS), 2 * TILE_SIZE, 2 * TILE_SIZE), dtype=np.float32)
    for (row, column), fields in children.items():
        canvas[:, row * TILE_SIZE:(row + 1) * TILE_SIZE,
               column * TILE_SIZE:(column + 1) * TILE_SIZE] = fields
    return canvas.reshape(
        len(EVIDENCE_BANDS), TILE_SIZE, 2, TILE_SIZE, 2).mean(axis=(2, 4))


def encode_tile(fields: np.ndarray) -> bytes | None:
    """Turn the four aggregation fields into the three-channel web tile."""
    loss_density, gain_density, changed_area, stable_area = fields
    drawn = (loss_density + gain_density) > 0
    net = gain_density - loss_density
    share = np.rint(255.0 * np.clip(changed_area / AREA_UNIT, 0.0, 1.0))
    inked = np.maximum(share, MINIMUM_CHANGE_CHANNEL)
    encoded = np.zeros((3, TILE_SIZE, TILE_SIZE), dtype=np.uint8)
    encoded[0] = np.where(drawn & (net < 0), inked, 0)
    encoded[1] = np.where(drawn & (net > 0), inked, 0)
    encoded[2] = np.rint(255.0 * np.clip(stable_area / AREA_UNIT, 0.0, 1.0))
    if not encoded.any():
        return None
    return encoded


def _webp_bytes(encoded: np.ndarray, webp_method: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.moveaxis(encoded, 0, 2), "RGB").save(
        buffer, format="WEBP", lossless=True, quality=100, method=webp_method)
    return buffer.getvalue()


def _metadata(bounds, minzoom: int, maxzoom: int, name: str) -> dict[str, str]:
    west, south, east, north = bounds
    return {
        "name": name,
        "type": "overlay",
        "version": "1",
        "description": (
            "Attributed count-density change. R=loss area share, G=gain area "
            "share, B=unchanged area share; all scale-free fractions."),
        "format": "webp",
        "schema": ARCHIVE_SCHEMA,
        "bounds": f"{west},{south},{east},{north}",
        "center": f"{(west + east) / 2},{(south + north) / 2},{minzoom}",
        "minzoom": str(minzoom),
        "maxzoom": str(maxzoom),
    }


def build_attributed_mbtiles(
    source_path: str | Path,
    output_path: str | Path,
    *,
    minzoom: int = 3,
    maxzoom: int = 14,
    workers: int = 8,
    webp_method: int = 6,
    resume: bool = False,
) -> dict:
    """Render every zoom, reading the source once instead of once per level.

    The released builder walks minzoom upward and rebuilds each level from the
    source. That is the expensive direction: a coarse tile covers a vast area, so
    per-tile cost climbs steeply as zoom falls — measured at 13 ms at z13 against
    877 ms at z6 on one 78 km square, a 67x spread, and it gets worse as the
    source grows because a low-zoom tile touches more of it.

    This builds the *finest* level from the source and averages each coarser
    level from the four children already computed, which is exact here because
    every band is intensive. The source is therefore read once per area rather
    than once per area per level, and the coarse levels cost a 2x2 mean each.
    Subtrees are independent, so the work is parallelised over the roots at
    ``split_zoom`` and only the few levels above it are serial.

    Unlike the released builder there is no saturation constant and no detail
    cut-over zoom: every level stores the same three fractions, so a level is
    distinguished only by how much ground each pixel covers.

    Args:
        source_path: Analytic evidence COG from
            :func:`write_attributed_evidence_cog`.
        output_path: Destination MBTiles path.
        minzoom: First zoom to render.
        maxzoom: Last zoom to render; the only level read from the source.
        workers: Threads rendering independent subtrees.
        webp_method: Pillow lossless-WebP effort, 0 to 6.
        resume: Reuse an existing MBTiles, skipping committed zooms.

    Returns:
        A build manifest.

    Raises:
        FileExistsError: If the output exists and ``resume`` is false.
        ValueError: If the source is not the expected product or the zoom range
            is invalid.
    """
    import rasterio
    from rasterio.warp import transform_bounds

    source_path, output_path = Path(source_path), Path(output_path)
    resuming = output_path.exists()
    if resuming and not resume:
        raise FileExistsError(output_path)
    if not 0 <= minzoom <= maxzoom <= 24:
        raise ValueError("require 0 <= minzoom <= maxzoom <= 24")
    with rasterio.open(source_path) as source:
        if tuple(source.descriptions) != EVIDENCE_BANDS:
            raise ValueError(f"source bands must be described as {EVIDENCE_BANDS}")
        bounds = transform_bounds(source.crs, "EPSG:4326", *source.bounds, densify_pts=21)
        tags = source.tags()
        block_bounds = evidence_block_bounds(source)
    if not block_bounds:
        raise ValueError("source contains no evidence")

    # The sparse index, per zoom: which tiles any evidence-bearing source block
    # touches. Recursing without it would visit every candidate tile in the
    # bounding box — about 268,000 at z14 nationally against roughly half that
    # carrying evidence — so pruning here is what keeps the descent sparse, the
    # same saving the released builder gets from testing each level's candidates.
    candidates = {zoom: {(tile.x, tile.y) for tile in tiles_for_blocks(block_bounds, zoom)}
                  for zoom in range(minzoom, maxzoom + 1)}

    # Roots deep enough to keep every worker busy, shallow enough that the
    # serial levels above them are trivial. Each root holds one subtree's
    # aggregation state, so this also bounds peak memory.
    split_zoom = minzoom
    while split_zoom < maxzoom and len(candidates[split_zoom]) < 4 * workers:
        split_zoom += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(output_path)
    written: dict[int, int] = {}
    payload_bytes = 0
    try:
        if not resuming:
            connection.executescript("""
            CREATE TABLE metadata (name TEXT, value TEXT);
            CREATE TABLE tiles (
                zoom_level INTEGER, tile_column INTEGER, tile_row INTEGER, tile_data BLOB);
            CREATE UNIQUE INDEX tile_index ON tiles
                (zoom_level, tile_column, tile_row);
        """)
            connection.executemany("INSERT INTO metadata VALUES (?, ?)",
                                   _metadata(bounds, minzoom, maxzoom, output_path.stem).items())
        committed = {row[0] for row in
                     connection.execute("SELECT DISTINCT zoom_level FROM tiles").fetchall()}
        existing, payload_bytes = connection.execute(
            "SELECT count(*), coalesce(sum(length(tile_data)), 0) FROM tiles").fetchone()

        pending: list[tuple[int, int, int, bytes]] = []

        def emit(z: int, x: int, y: int, fields: np.ndarray) -> None:
            if z in committed:
                return
            encoded = encode_tile(fields)
            if encoded is None:
                return
            pending.append((z, x, y, _webp_bytes(encoded, webp_method)))

        def subtree(z: int, x: int, y: int) -> np.ndarray | None:
            """Render this tile and everything below it; return its fields."""
            if z == maxzoom:
                fields = _source_fields(str(source_path), z, x, y)
            else:
                children = {}
                for row in (0, 1):
                    for column in (0, 1):
                        key = (2 * x + column, 2 * y + row)
                        if key not in candidates[z + 1]:
                            continue
                        child = subtree(z + 1, *key)
                        if child is not None:
                            children[(row, column)] = child
                fields = _average_children(children) if children else None
            if fields is None:
                return None
            emit(z, x, y, fields)
            return fields

        roots = tiles_for_blocks(block_bounds, split_zoom)
        print(f"z{maxzoom} read from source; z{minzoom}-z{maxzoom - 1} averaged from it. "
              f"{len(roots)} subtree roots at z{split_zoom}, "
              f"{len(candidates[maxzoom])} candidate tiles at z{maxzoom}", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            root_fields = list(executor.map(
                lambda tile: (tile, subtree(tile.z, tile.x, tile.y)), roots))
        _commit(connection, pending, written)
        payload_bytes += sum(len(payload) for _, _, _, payload in pending)
        pending.clear()

        # Above the split the tile count is tiny, so a serial pass is cheaper
        # than coordinating threads. Each level averages the one below it.
        level = {(tile.x, tile.y): fields for tile, fields in root_fields
                 if fields is not None}
        for zoom in range(split_zoom - 1, minzoom - 1, -1):
            parents: dict[tuple[int, int], np.ndarray] = {}
            for (x, y), fields in level.items():
                parent = (x // 2, y // 2)
                parents.setdefault(parent, {})[(y % 2, x % 2)] = fields
            level = {key: _average_children(children) for key, children in parents.items()}
            for (x, y), fields in level.items():
                emit(zoom, x, y, fields)
            _commit(connection, pending, written)
            payload_bytes += sum(len(payload) for _, _, _, payload in pending)
            pending.clear()
        for zoom in sorted(written):
            print(f"z{zoom}: {written[zoom]} non-empty tiles", flush=True)
    finally:
        connection.close()
    return {
        "schema": ARCHIVE_SCHEMA,
        "source": str(source_path), "mbtiles": str(output_path),
        "bounds": list(bounds), "minzoom": minzoom, "maxzoom": maxzoom,
        "channels": {"R": "changed_area_share_net_loss",
                     "G": "changed_area_share_net_gain",
                     "B": "stable_area_share"},
        "encoding": "round(255 * share of display pixel); no per-zoom constant",
        "browser_transform": "alpha = floor + (1 - floor) * channel / 255",
        "pyramid_order": (
            f"z{maxzoom} from source, z{minzoom}-{maxzoom - 1} averaged from the "
            "level below; subtree roots at z" + str(split_zoom)),
        "support_metres": tags.get("SUPPORT_METRES"),
        "analytic_scale_metres": tags.get("ANALYTIC_SCALE_METRES"),
        "tolerance_cells": tags.get("TOLERANCE_CELLS"),
        "tile_format": "lossless WebP RGB",
        "webp_method": webp_method,
        "nonempty_tiles": existing + sum(written.values()),
        "tiles_by_zoom": {str(zoom): written[zoom] for zoom in sorted(written)},
        "nonempty_index_cells": len(block_bounds),
        "candidate_tiles": sum(len(keys) for keys in candidates.values()),
        "tile_payload_bytes": payload_bytes,
    }


def _commit(connection, pending, written: dict[int, int]) -> None:
    """Write a batch of tiles, converting XYZ rows to the MBTiles TMS scheme."""
    connection.executemany(
        "INSERT OR REPLACE INTO tiles VALUES (?, ?, ?, ?)",
        [(z, x, (1 << z) - 1 - y, payload) for z, x, y, payload in pending])
    connection.commit()
    for z, _, _, _ in pending:
        written[z] = written.get(z, 0) + 1
