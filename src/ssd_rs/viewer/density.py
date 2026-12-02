"""Candidate count-density change representation, for scale consistency tests.

This is an *experiment*, not the shipped pipeline.  ``evidence.py`` and
``tiles.py`` implement the released scheme: a per-cell presence difference is
thresholded into binary loss/gain/stable evidence, summed into display pixels,
and compressed with a saturation constant that changes with zoom.  Because the
stored quantity is *extensive* (a count of changed source cells) its magnitude
grows with pixel area, so both the archive constant and the browser's opacity
and evidence floors have to vary per zoom to compensate.

The candidate implemented here stores an *intensive* quantity instead — the
building-count density in buildings per hectare, measured on a support fixed in
ground units — so one number means the same thing at every zoom:

1. ``building_fractional_count`` is a per-native-cell share of a building, so a
   sum over any region is a building count.  Dividing by the region's area
   gives a density whose value is independent of the aggregation scale;
   :data:`COUNT_DENSITY_PER_HECTARE` states that identity for a mean-pyramid
   value at *any* level.  Presence has no such property: it is an area fraction
   and needs ``evidence.area_rescaled_threshold`` at every change of scale.
2. Both epochs are aggregated to a support several times larger than the
   inter-epoch registration error *before* differencing, so a footprint shift
   moves buildings within a support cell instead of creating a false loss/gain
   pair.
3. Significance is a signed noise-model test at that support, not a fixed
   threshold applied to the noisiest cell, so it does not need retuning per
   level.
4. A display pixel takes the *strongest* support-cell density inside it for
   hue, and the *fraction* of significant support cells for opacity.  Hue then
   keeps a sparse event visible when it is smaller than one display pixel,
   while opacity remains an honest areal proportion.  Both are scale-free, so
   one constant opacity floor replaces the per-zoom tables in ``app.js``.
5. A support wide enough to test on is far wider than the buildings, so
   rendering support cells directly is unusably blocky when zoomed in.
   :func:`attribute_change` separates the two jobs: the support grid keeps the
   test, and the fine grid keeps the geometry, with the fine field rescaled to
   sum to the tested change inside every support cell.  See its docstring.

Densities are always buildings per hectare and counts are always buildings, so
a caller never has to track a pyramid-level scale factor.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

#: Stored pixel size of Open Buildings Temporal, in metres.
NATIVE_SCALE_METRES = 0.5

#: A ``building_fractional_count`` value is a share of a building per native
#: cell, so a mean over any window, times this constant, is buildings per
#: hectare.  The window scale cancels: mean x (scale / native) ** 2 buildings
#: per cell, divided by scale ** 2 / 10 000 hectares per cell, leaves
#: 10 000 / native ** 2 for every pyramid level.  This is the ``x 4e4``
#: factor already used for patch selection in ``ssd_rs.patches``.
COUNT_DENSITY_PER_HECTARE = 10_000.0 / NATIVE_SCALE_METRES**2

#: Web Mercator ground resolution at zoom 0 and the equator, for 256 px tiles.
EQUATORIAL_PIXEL_METRES = 156_543.03392804097

#: Median of a chi-square variable with one degree of freedom.  Dividing a
#: median squared-standardised residual by this recovers a variance estimate
#: that a minority of genuinely changed cells cannot inflate.
CHI_SQUARE_ONE_MEDIAN = 0.4549364231195728

#: Light-theme viewer palette (``docs/viewer_design.md`` section 4).
PALETTE = {
    "land": (0xEF, 0xED, 0xE3),
    "loss": (0xBC, 0x4F, 0x25),
    "gain": (0x2E, 0x7E, 0x72),
    "stable": (0x91, 0x8E, 0x82),
}


def web_mercator_scale(zoom: int, latitude: float) -> float:
    """Return the ground size of one display pixel in metres.

    Args:
        zoom: Web Mercator zoom level.
        latitude: Latitude in degrees where the scale is evaluated.

    Returns:
        Metres per pixel for 256-pixel tiles.
    """
    return EQUATORIAL_PIXEL_METRES * math.cos(math.radians(latitude)) / 2**zoom


def hectares_per_cell(scale_metres: float) -> float:
    """Return the area of one square cell in hectares."""
    if scale_metres <= 0:
        raise ValueError("scale_metres must be positive")
    return scale_metres**2 / 10_000.0


def density_from_mean_fractional_count(mean_value: np.ndarray | float):
    """Convert a mean ``building_fractional_count`` to buildings per hectare.

    The result does not depend on the scale the mean was taken at, which is
    the property that makes counts cheap to render consistently across a zoom
    pyramid.  Compare ``evidence.area_rescaled_threshold``, which exists only
    because presence lacks it.
    """
    return np.asarray(mean_value, dtype=np.float64) * COUNT_DENSITY_PER_HECTARE


def density_from_cell_counts(counts: np.ndarray, scale_metres: float) -> np.ndarray:
    """Convert buildings per square cell to buildings per hectare."""
    return np.asarray(counts, dtype=np.float64) / hectares_per_cell(scale_metres)


def grouped_sums(values: np.ndarray, factor: int, *, offset: tuple[int, int] = (0, 0)):
    """Sum ``values`` into blocks of a coarser grid that ``offset`` aligns to.

    Fragments of one source area share a pixel lattice but not an origin, so a
    block may be filled by more than one fragment.  Returning the destination
    offset alongside the sums lets a caller accumulate fragments into a single
    grid without assuming any fragment starts on a block boundary.

    Args:
        values: Two-dimensional source array.
        factor: Number of source cells per coarse cell along each axis.
        offset: Row and column index of ``values[0, 0]`` in the source grid.

    Returns:
        The block sums, and their first row and column in the coarse grid.

    Raises:
        ValueError: If ``factor`` is not positive or ``values`` is not 2-D.
    """
    if factor < 1:
        raise ValueError("factor must be positive")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("values must be a 2-D array")
    row_offset, column_offset = offset
    rows = np.add.reduceat(values, _group_breaks(row_offset, values.shape[0], factor), axis=0)
    blocks = np.add.reduceat(rows, _group_breaks(column_offset, values.shape[1], factor), axis=1)
    return blocks, (row_offset // factor, column_offset // factor)


def _group_breaks(offset: int, length: int, factor: int) -> np.ndarray:
    """Return the positions along one axis where a new coarse cell starts."""
    coarse = (offset + np.arange(length)) // factor
    return np.concatenate(([0], np.flatnonzero(np.diff(coarse)) + 1))


def add_grouped_sums(accumulator: np.ndarray, values: np.ndarray, factor: int,
                     *, offset: tuple[int, int]) -> None:
    """Accumulate ``values`` into ``accumulator`` at the coarse grid position."""
    blocks, (row, column) = grouped_sums(values, factor, offset=offset)
    height = min(blocks.shape[0], accumulator.shape[0] - row)
    width = min(blocks.shape[1], accumulator.shape[1] - column)
    if height <= 0 or width <= 0:
        return
    accumulator[row:row + height, column:column + width] += blocks[:height, :width]


@dataclass(frozen=True)
class ChangeModel:
    """Significance rules for a signed density change at a fixed support.

    Attributes:
        z_score: Multiples of the counting standard deviation a change must
            exceed.  Applied to counts, so the equivalent density threshold
            falls automatically as the support grows.
        overdispersion: Variance inflation over independent counting, measured
            on a control area with :func:`estimate_overdispersion`.  Footprint
            jitter and annual model disagreement put this above 1.
        minimum_density_change: Absolute floor in buildings per hectare, so a
            single building appearing in an empty cell is not significant on
            the strength of its own small variance.
        settlement_density: Buildings per hectare from which a support cell
            counts as settled.  0.5/ha matches the archive's patch selection.
        minimum_valid_fraction: Share of a support cell that must carry valid
            source data.
    """

    z_score: float = 3.0
    overdispersion: float = 1.0
    minimum_density_change: float = 0.5
    settlement_density: float = 0.5
    minimum_valid_fraction: float = 0.5


@dataclass(frozen=True)
class SupportChange:
    """Signed change at one fixed ground support, in buildings per hectare."""

    scale_metres: float
    before_density: np.ndarray
    after_density: np.ndarray
    threshold_density: np.ndarray
    valid: np.ndarray
    loss: np.ndarray
    gain: np.ndarray
    stable: np.ndarray

    @property
    def delta_density(self) -> np.ndarray:
        return self.after_density - self.before_density

    @property
    def loss_density(self) -> np.ndarray:
        """Signed loss magnitude where loss is significant, else zero."""
        return np.where(self.loss, self.before_density - self.after_density, 0.0)

    @property
    def gain_density(self) -> np.ndarray:
        """Signed gain magnitude where gain is significant, else zero."""
        return np.where(self.gain, self.after_density - self.before_density, 0.0)


def classify_density_change(
    before_counts: np.ndarray,
    after_counts: np.ndarray,
    valid_fraction: np.ndarray,
    *,
    scale_metres: float,
    model: ChangeModel | None = None,
) -> SupportChange:
    """Test a signed building-count change against a counting noise model.

    Differencing happens at ``scale_metres``, which the caller should choose
    several times larger than the measured inter-epoch registration error: a
    footprint shift then redistributes buildings inside a cell rather than
    emptying one cell and filling its neighbour.

    Args:
        before_counts: Buildings per support cell in the earlier epoch.
        after_counts: Buildings per support cell in the later epoch.
        valid_fraction: Share of each support cell with valid source data.
        scale_metres: Support cell size.
        model: Significance rules; defaults to :class:`ChangeModel`.

    Returns:
        A :class:`SupportChange` with densities and boolean class masks.

    Raises:
        ValueError: If the inputs are not equally shaped 2-D arrays.
    """
    model = model or ChangeModel()
    before_counts = np.asarray(before_counts, dtype=np.float64)
    after_counts = np.asarray(after_counts, dtype=np.float64)
    valid_fraction = np.asarray(valid_fraction, dtype=np.float64)
    if not (before_counts.shape == after_counts.shape == valid_fraction.shape):
        raise ValueError("before, after and valid_fraction must have one shape")
    if before_counts.ndim != 2:
        raise ValueError("inputs must be 2-D arrays")

    hectares = hectares_per_cell(scale_metres)
    valid = valid_fraction >= model.minimum_valid_fraction
    # Cells are compared at full area even when partly observed, so a cell
    # clipped by the window edge does not read as a fractional settlement.
    observed = np.where(valid & (valid_fraction > 0), valid_fraction, 1.0)
    before_counts = before_counts / observed
    after_counts = after_counts / observed

    delta_counts = after_counts - before_counts
    combined = before_counts + after_counts
    noise_counts = model.z_score * np.sqrt(model.overdispersion * combined)
    threshold_counts = np.maximum(noise_counts, model.minimum_density_change * hectares)
    significant = valid & (np.abs(delta_counts) >= threshold_counts)

    before_density = before_counts / hectares
    after_density = after_counts / hectares
    loss = significant & (delta_counts < 0)
    gain = significant & (delta_counts > 0)
    settled = np.maximum(before_density, after_density) >= model.settlement_density
    return SupportChange(
        scale_metres=scale_metres,
        before_density=before_density,
        after_density=after_density,
        threshold_density=threshold_counts / hectares,
        valid=valid,
        loss=loss,
        gain=gain,
        stable=valid & settled & ~loss & ~gain,
    )


def estimate_overdispersion(
    before_counts: np.ndarray,
    after_counts: np.ndarray,
    valid_fraction: np.ndarray,
    *,
    model: ChangeModel | None = None,
    minimum_combined_counts: float = 4.0,
    floor: float = 1.0,
) -> float:
    """Measure variance inflation over independent counting on a control area.

    The caller supplies an area believed stable over the period.  Under
    independent counting the squared standardised residual has unit
    expectation, so its median divided by :data:`CHI_SQUARE_ONE_MEDIAN` is a
    variance estimate that a minority of genuinely changed cells cannot
    inflate.  A result well above 1 quantifies footprint jitter and annual
    model disagreement, which is the noise a change product must clear.

    Open Buildings epochs are not independent samples — they are strongly
    correlated annual outputs of one model — so the raw estimate can fall
    *below* 1, meaning independent counting overstates their disagreement.
    ``floor`` keeps the default test conservative; pass ``floor=0`` to read the
    measured scatter itself.

    Returns:
        The estimated overdispersion factor, at least ``floor``.
    """
    model = model or ChangeModel()
    before_counts = np.asarray(before_counts, dtype=np.float64)
    after_counts = np.asarray(after_counts, dtype=np.float64)
    combined = before_counts + after_counts
    usable = (
        (np.asarray(valid_fraction) >= model.minimum_valid_fraction)
        & (combined >= minimum_combined_counts)
    )
    if not np.any(usable):
        raise ValueError("control area has no support cell with enough buildings")
    residual = (after_counts[usable] - before_counts[usable]) ** 2 / combined[usable]
    return float(max(floor, np.median(residual) / CHI_SQUARE_ONE_MEDIAN))



def asinh_encode(density: np.ndarray, *, reference_density: float = 0.5,
                 maximum_density: float = 200.0) -> np.ndarray:
    """Compress a density to ``uint8`` with one scale-independent transfer.

    Because the encoded quantity is intensive, a single constant serves every
    pyramid level: there is no per-zoom saturation count to tune and no
    clipping to dodge, which is what ``tiles.saturation_for_zoom`` has to
    manage for an extensive count.
    """
    if not 0 < reference_density < maximum_density:
        raise ValueError("require 0 < reference_density < maximum_density")
    span = math.asinh(maximum_density / reference_density)
    scaled = np.arcsinh(np.clip(density, 0.0, None) / reference_density) / span
    return np.rint(255.0 * np.clip(scaled, 0.0, 1.0)).astype(np.uint8)


def asinh_decode(encoded: np.ndarray, *, reference_density: float = 0.5,
                 maximum_density: float = 200.0) -> np.ndarray:
    """Invert :func:`asinh_encode`."""
    span = math.asinh(maximum_density / reference_density)
    return reference_density * np.sinh(np.asarray(encoded, dtype=np.float64) / 255.0 * span)


@dataclass(frozen=True)
class StyledLevel:
    """One display level, reduced to what the palette needs.

    Attributes:
        zoom: Web Mercator zoom level.
        scale_metres: Ground size of one display pixel.
        direction: -1 for loss, +1 for gain, 0 for no significant direction.
        change_alpha: Opacity of the change overlay, 0 to 1.
        stable_alpha: Opacity of the stable underlay, 0 to 1.
        change_density: Peak buildings per hectare inside the pixel, which
            drives hue and the legend, or None for a scheme that does not
            carry density units.
        signed_mean_density: Area-weighted mean signed change density.  Peak
            density deliberately exaggerates a sparse event's extent, so mass
            accounting uses the mean, which aggregates exactly.
        covered_hectares: Source area actually inside each display pixel.  A
            pixel at the edge of a window holds less source than its own area,
            so integrating a mean density over the *pixel* would over-count
            there; over the covered area it is exact.  None means every pixel is
            fully covered, which is true of a tile in a real pyramid.
    """

    zoom: int
    scale_metres: float
    direction: np.ndarray
    change_alpha: np.ndarray
    stable_alpha: np.ndarray
    change_density: np.ndarray | None = None
    signed_mean_density: np.ndarray | None = None
    covered_hectares: np.ndarray | None = None


def _display_indices(count: int, source_scale: float, display_scale: float, size: int):
    """Map source cell centres onto display pixel indices."""
    centres = (np.arange(count) + 0.5) * source_scale
    return np.clip((centres / display_scale).astype(np.int64), 0, size - 1)


def display_shape(support_shape: tuple[int, int], support_scale_metres: float,
                  display_scale_metres: float) -> tuple[int, int]:
    """Return the display grid covering the same ground as a support grid."""
    return tuple(
        max(1, math.ceil(extent * support_scale_metres / display_scale_metres))
        for extent in support_shape
    )


def _reduce_to_display(values: np.ndarray, rows: np.ndarray, columns: np.ndarray,
                       shape: tuple[int, int], reducer) -> np.ndarray:
    """Reduce source cells into display pixels with ``np.maximum.at``/``add.at``."""
    output = np.zeros(shape, dtype=np.float64)
    row_index = np.repeat(rows, values.shape[1])
    column_index = np.tile(columns, values.shape[0])
    reducer.at(output, (row_index, column_index), values.reshape(-1))
    return output


def _containing_indices(count: int, source_scale: float, display_scale: float, size: int):
    """Map each display pixel centre onto the source cell that contains it."""
    centres = (np.arange(size) + 0.5) * display_scale
    return np.clip((centres / source_scale).astype(np.int64), 0, count - 1)


class _Resampler:
    """Move a source field onto a display grid in whichever direction is needed.

    A pyramid crosses the source scale: a coarse display pixel contains many
    source cells and must *reduce* them, while a fine display pixel lies inside
    one source cell and must *replicate* it.  Reducing in both directions leaves
    unwritten holes at fine zooms; replicating in both loses the peak at coarse
    ones.  ``divisor`` is how many display pixels share a source cell, so an
    extensive quantity can be split between them and conserve its total.
    """

    def __init__(self, source_shape: tuple[int, int], source_scale: float,
                 display_scale: float, shape: tuple[int, int]):
        self.shape = shape
        self.reducing = display_scale >= source_scale
        if self.reducing:
            self.rows = _display_indices(source_shape[0], source_scale, display_scale, shape[0])
            self.columns = _display_indices(
                source_shape[1], source_scale, display_scale, shape[1])
            self.divisor = 1.0
        else:
            self.rows = _containing_indices(
                source_shape[0], source_scale, display_scale, shape[0])
            self.columns = _containing_indices(
                source_shape[1], source_scale, display_scale, shape[1])
            self.divisor = np.outer(
                np.bincount(self.rows, minlength=source_shape[0]),
                np.bincount(self.columns, minlength=source_shape[1]),
            ).astype(np.float64)

    def total(self, values: np.ndarray) -> np.ndarray:
        """Sum an extensive quantity into each display pixel, conserving it."""
        if self.reducing:
            return _reduce_to_display(values, self.rows, self.columns, self.shape, np.add)
        return self.replicate(np.divide(values, np.maximum(self.divisor, 1.0)))

    def count(self, values: np.ndarray) -> np.ndarray:
        """Count or share a per-cell indicator, without splitting it."""
        if self.reducing:
            return _reduce_to_display(values, self.rows, self.columns, self.shape, np.add)
        return self.replicate(values)

    def peak(self, values: np.ndarray) -> np.ndarray:
        """Strongest value anywhere inside each display pixel."""
        if self.reducing:
            return _reduce_to_display(values, self.rows, self.columns, self.shape, np.maximum)
        return self.replicate(values)

    def mean(self, values: np.ndarray) -> np.ndarray:
        """Average an intensive quantity over each display pixel.

        The only reduction a tile pyramid can apply repeatedly and stay exact:
        averaging an intensive field over a parent pixel gives the same answer
        whether it is computed from the source or from four already-averaged
        children, which is what lets a build render one level and derive the
        rest.
        """
        if self.reducing:
            cells = _reduce_to_display(np.ones_like(values, dtype=np.float64),
                                       self.rows, self.columns, self.shape, np.add)
            summed = _reduce_to_display(values, self.rows, self.columns, self.shape, np.add)
            return np.divide(summed, cells, out=np.zeros_like(summed), where=cells > 0)
        return self.replicate(values)

    def replicate(self, values: np.ndarray) -> np.ndarray:
        return values[np.ix_(self.rows, self.columns)]


def display_level(change: SupportChange, *, zoom: int, latitude: float,
                  alpha_floor: float = 0.35, stable_alpha_floor: float = 0.18,
                  stable_alpha_ceiling: float = 0.55) -> StyledLevel:
    """Reduce a support-level classification to one display level.

    Hue comes from the strongest signed density inside the display pixel, so a
    razed hamlet that is smaller than one pixel keeps its colour at national
    zoom.  Opacity comes from the share of valid support cells that changed
    significantly, so the ink stays proportional to how much of the ground
    actually changed.  Neither quantity depends on the zoom level, so both
    floors are single constants.

    Args:
        change: Support-level classification to display.
        zoom: Web Mercator zoom level.
        latitude: Latitude at which the pixel scale is evaluated.
        alpha_floor: Opacity given to a pixel with a significant direction but
            negligible areal prevalence, so a single changed cell in a coarse
            pixel stays visible.
        stable_alpha_floor: Same idea for the settlement underlay.
        stable_alpha_ceiling: Opacity of a fully settled pixel; the underlay
            stays subordinate to the change overlay.

    Returns:
        A :class:`StyledLevel` for :func:`composite_rgb`.
    """
    scale = web_mercator_scale(zoom, latitude)
    shape = display_shape(change.valid.shape, change.scale_metres, scale)
    resampler = _Resampler(change.valid.shape, change.scale_metres, scale, shape)

    valid_cells = resampler.count(change.valid.astype(np.float64))
    observed = np.where(valid_cells > 0, valid_cells, 1.0)
    loss_peak = resampler.peak(change.loss_density)
    gain_peak = resampler.peak(change.gain_density)
    loss_share = resampler.count(change.loss.astype(np.float64)) / observed
    gain_share = resampler.count(change.gain.astype(np.float64)) / observed
    stable_share = resampler.count(change.stable.astype(np.float64)) / observed

    direction = np.where(loss_peak > gain_peak, -1, np.where(gain_peak > 0, 1, 0))
    direction = np.where(valid_cells > 0, direction, 0).astype(np.int8)
    dominant_share = np.where(direction < 0, loss_share, np.where(direction > 0, gain_share, 0.0))
    change_alpha = np.where(
        direction == 0, 0.0,
        alpha_floor + (1.0 - alpha_floor) * np.clip(dominant_share, 0.0, 1.0),
    )
    stable_alpha = np.where(
        stable_share > 0,
        stable_alpha_floor
        + (stable_alpha_ceiling - stable_alpha_floor) * np.clip(stable_share, 0.0, 1.0),
        0.0,
    )
    # Mass-faithful companion to the peak: the signed change summed over the
    # support cells, spread over the display pixel's own area.
    support_hectares = hectares_per_cell(change.scale_metres)
    signed_counts = resampler.total(
        (change.gain_density - change.loss_density) * support_hectares)
    signed_mean_density = signed_counts / hectares_per_cell(scale)
    return StyledLevel(
        zoom=zoom,
        scale_metres=scale,
        direction=direction,
        change_alpha=change_alpha,
        stable_alpha=stable_alpha,
        change_density=np.maximum(loss_peak, gain_peak),
        signed_mean_density=signed_mean_density,
    )


@dataclass(frozen=True)
class AttributedChange:
    """Change detected on a moving support, drawn on the grid it happened on.

    Deciding *whether* a place changed and drawing *where* it changed are
    different problems with different resolution needs.  A significance test
    needs enough buildings to beat counting noise, which at rural tukul
    densities means hundreds of metres; the buildings themselves are located to
    half a metre.  Testing every fine cell independently instead is millions of
    simultaneous tests, which is what produces the released scheme's
    salt-and-pepper loss/gain pairs.

    Two properties of *how* the support is applied were learned the hard way and
    are the reason this class exists rather than a fixed-tessellation one:

    **The support moves.**  An earlier version tested a fixed lattice of support
    cells.  That is the zoning effect of the modifiable areal unit problem, and
    in continuous urban fabric it is glaring: the ink stops at a straight line
    because the neighbouring lattice cell happened to fall below threshold, and
    at Juba 40% of every detection's perimeter abutted equally built-up ground.
    Here the window is centred on each cell instead, so the detection field owes
    nothing to where a grid was laid down.

    **The two directions are independent.**  An earlier version picked one
    direction per cell from the *net*, so a cell that lost 518 buildings and
    gained 138 was classified loss and the gain was erased — a new barracks at
    Waat came out as "unchanged settlement", and 71% of all gain evidence there
    was discarded.  Loss and gain are not alternatives: a place can do both.
    Direction is a *display* decision for a pixel that contains both, never a
    detection decision.  The released scheme had this right, and replacing it
    lost the property before this restored it.

    Attributes:
        scale_metres: Analytic cell size; everything here is on that one grid.
        loss_density: Buildings per hectare lost, 0 outside detections.
        gain_density: Buildings per hectare gained, 0 outside detections.
        changed: Cells inside a detection of either direction.
        stable: Cells holding later-epoch buildings that did not change.
        valid: Cells with usable source data.
        support_scale_metres: Width of the moving test window.
    """

    scale_metres: float
    support_scale_metres: float
    loss_density: np.ndarray
    gain_density: np.ndarray
    changed: np.ndarray
    stable: np.ndarray
    valid: np.ndarray


def moving_window_sums(values: np.ndarray, width: int) -> np.ndarray:
    """Sum ``values`` over a ``width`` box centred on every cell.

    Edge cells see a clipped window, which is correct: they are summing the
    evidence that exists rather than assuming zeros beyond the raster.
    """
    if width < 1:
        raise ValueError("width must be positive")
    values = np.asarray(values, dtype=np.float64)
    radius = width // 2
    rows, columns = values.shape
    row_start = np.maximum(np.arange(rows) - radius, 0)
    row_stop = np.minimum(np.arange(rows) + radius + 1, rows)
    column_start = np.maximum(np.arange(columns) - radius, 0)
    column_stop = np.minimum(np.arange(columns) + radius + 1, columns)
    vertical = np.cumsum(np.pad(values, ((1, 0), (0, 0))), axis=0)
    banded = vertical[row_stop] - vertical[row_start]
    horizontal = np.cumsum(np.pad(banded, ((0, 0), (1, 0))), axis=1)
    return horizontal[:, column_stop] - horizontal[:, column_start]


def attribute_change(
    before_counts: np.ndarray,
    after_counts: np.ndarray,
    valid_fraction: np.ndarray,
    *,
    fine_scale_metres: float,
    support_factor: int,
    model: ChangeModel | None = None,
    tolerance_cells: int = 1,
) -> AttributedChange:
    """Detect change on a moving support and draw it on the fine grid.

    Args:
        before_counts: Buildings per fine cell in the earlier epoch.
        after_counts: Buildings per fine cell in the later epoch.
        valid_fraction: Share of each fine cell with valid source data.
        fine_scale_metres: Fine cell size, the resolution change is drawn at.
        support_factor: Width of the moving test window, in fine cells.
        model: Significance rules for the windowed test.
        tolerance_cells: Dilation radius used when forming the epoch residual,
            so a footprint shifted by up to this much is not read as change.

    Returns:
        An :class:`AttributedChange`.

    Raises:
        ValueError: If ``support_factor`` is not positive.
    """
    from .evidence import local_maximum

    if support_factor < 1:
        raise ValueError("support_factor must be positive")
    model = model or ChangeModel()
    before_counts = np.asarray(before_counts, dtype=np.float64)
    after_counts = np.asarray(after_counts, dtype=np.float64)
    valid = np.asarray(valid_fraction, dtype=np.float64) >= model.minimum_valid_fraction
    before = np.where(valid, before_counts, 0.0)
    after = np.where(valid, after_counts, 0.0)

    # Only unmatched evidence can be change: dilating the opposite epoch first
    # absorbs a footprint shift instead of reading it as a loss/gain pair.
    loss_residual = np.maximum(before - local_maximum(after, tolerance_cells), 0.0)
    gain_residual = np.maximum(after - local_maximum(before, tolerance_cells), 0.0)

    # One test per direction, on the same counting-noise scale, over a window
    # centred on every cell. Both may fire: that is the point.
    window_cells = moving_window_sums(valid.astype(np.float64), support_factor)
    hectares = hectares_per_cell(fine_scale_metres) * np.maximum(window_cells, 1.0)
    combined = moving_window_sums(before + after, support_factor)
    noise = model.z_score * np.sqrt(model.overdispersion * combined)
    floor = model.minimum_density_change * hectares
    threshold = np.maximum(noise, floor)
    settled = moving_window_sums(np.maximum(before, after), support_factor) / hectares
    admissible = valid & (settled >= model.settlement_density)
    loss_detected = admissible & (
        moving_window_sums(loss_residual, support_factor) >= threshold)
    gain_detected = admissible & (
        moving_window_sums(gain_residual, support_factor) >= threshold)

    # The residual is already the measured change, so it needs no rescaling: its
    # integral over any region is that region's building count. The earlier
    # fixed-lattice version had to rescale because the tested quantity was a
    # coarse net that the fine residual did not sum to.
    cell_hectares = hectares_per_cell(fine_scale_metres)
    loss_drawn = np.where(loss_detected, loss_residual, 0.0)
    gain_drawn = np.where(gain_detected, gain_residual, 0.0)
    changed = loss_detected | gain_detected
    return AttributedChange(
        scale_metres=fine_scale_metres,
        support_scale_metres=fine_scale_metres * support_factor,
        loss_density=loss_drawn / cell_hectares,
        gain_density=gain_drawn / cell_hectares,
        changed=changed,
        stable=valid & (after > 0) & (loss_drawn <= 0) & (gain_drawn <= 0),
        valid=valid,
    )


def attributed_display_level(change: AttributedChange, *, zoom: int, latitude: float,
                             alpha_floor: float = 0.35, stable_alpha_floor: float = 0.18,
                             stable_alpha_ceiling: float = 0.55) -> StyledLevel:
    """Style an attributed change.  Everything is on one grid now.

    - *Where* ink appears: cells the attributed field drew on, so a compound that
      vanished is drawn at compound scale.
    - *Hue*: the sign of the net attributed buildings in the pixel.  This is the
      only place a direction is chosen, and it is chosen per pixel — detection
      keeps both directions, because a place can lose and gain at once.
    - *Opacity*: the share of the pixel inside a detection, so ink stays an
      honest areal proportion.
    - *Mass*: the attributed field is the measured residual, so integrating it
      over any region gives that region's building count.
    """
    scale = web_mercator_scale(zoom, latitude)
    shape = display_shape(change.valid.shape, change.scale_metres, scale)
    fine = _Resampler(change.valid.shape, change.scale_metres, scale, shape)

    loss_density = fine.mean(change.loss_density)
    gain_density = fine.mean(change.gain_density)
    has_ink = (loss_density + gain_density) > 0
    net = gain_density - loss_density
    direction = np.where(has_ink & (net < 0), -1,
                         np.where(has_ink & (net > 0), 1, 0)).astype(np.int8)

    valid_cells = np.maximum(fine.count(change.valid.astype(np.float64)), 1.0)
    changed_share = fine.count(change.changed.astype(np.float64)) / valid_cells
    change_alpha = np.where(
        direction == 0, 0.0,
        alpha_floor + (1.0 - alpha_floor) * np.clip(changed_share, 0.0, 1.0))

    stable_share = fine.count(change.stable.astype(np.float64)) / valid_cells
    stable_alpha = np.where(
        (stable_share > 0) & (direction == 0),
        stable_alpha_floor
        + (stable_alpha_ceiling - stable_alpha_floor) * np.clip(stable_share, 0.0, 1.0), 0.0)

    # The legend magnitude is the local change density, which is what the test
    # ruled on and is invariant across the pyramid.
    peak = np.where(direction < 0, fine.peak(change.loss_density),
                    np.where(direction > 0, fine.peak(change.gain_density), 0.0))
    return StyledLevel(
        zoom=zoom, scale_metres=scale, direction=direction,
        change_alpha=change_alpha, stable_alpha=stable_alpha,
        change_density=peak,
        signed_mean_density=net,
        covered_hectares=fine.total(np.ones_like(change.loss_density))
        * hectares_per_cell(change.scale_metres))


#: First zoom at which ``app.js`` switches from per-pixel styling to the
#: neighbourhood consensus filter.
CONSENSUS_MINIMUM_ZOOM = 9

#: Consensus rules copied from ``app.js`` ``styleConsensusChange``.
CONSENSUS_TARGET_DIAMETER = 9
CONSENSUS_DOMINANCE = 0.55
CONSENSUS_MINIMUM_DENSITY = 12 / 81


def _consensus_change(loss_byte: np.ndarray, gain_byte: np.ndarray, zoom: int,
                      saturation: float, change_floor: float):
    """Reproduce ``app.js`` ``styleConsensusChange`` for z >= 9.

    The browser inverts the level's saturation to approximate source-cell counts,
    sums them over a window scaled to hold a constant ground footprint, and
    requires both a minimum changed-cell density and a dominant direction. This
    gate is why the released scheme shows little sparse rural change at detail
    zoom: a 9x9 window must hold 12 changed cells, and a tukul compound at about
    one per hectare supplies one.
    """
    decoded = [-saturation * np.log1p(-np.minimum(byte, 254.5) / 255.0)
               for byte in (loss_byte, gain_byte)]
    source_scale = 2 ** max(0, 14 - zoom)
    target_diameter = CONSENSUS_TARGET_DIAMETER / source_scale
    diameter = max(1, round((target_diameter - 1) / 2) * 2 + 1)
    radius = (diameter - 1) // 2
    rows, columns = loss_byte.shape
    row_starts = np.maximum(np.arange(rows) - radius, 0)
    row_stops = np.minimum(np.arange(rows) + radius + 1, rows)
    column_starts = np.maximum(np.arange(columns) - radius, 0)
    column_stops = np.minimum(np.arange(columns) + radius + 1, columns)

    def window_sums(values):
        vertical = np.cumsum(np.pad(values, ((1, 0), (0, 0))), axis=0)
        banded = vertical[row_stops] - vertical[row_starts]
        horizontal = np.cumsum(np.pad(banded, ((0, 0), (1, 0))), axis=1)
        return horizontal[:, column_stops] - horizontal[:, column_starts]

    loss_total, gain_total = (window_sums(values) for values in decoded)
    total = loss_total + gain_total
    covered = np.outer(row_stops - row_starts, column_stops - column_starts) * source_scale**2
    dominance = np.divide(np.abs(gain_total - loss_total), total,
                          out=np.zeros_like(total), where=total > 0)
    visible = (total >= covered * CONSENSUS_MINIMUM_DENSITY) & (dominance >= CONSENSUS_DOMINANCE)
    direction = np.where(visible, np.where(loss_total > gain_total, -1, 1), 0).astype(np.int8)
    directional_density = np.maximum(loss_total, gain_total) / covered
    change_alpha = np.where(
        visible,
        change_floor + (1.0 - change_floor) * np.minimum(1.0, directional_density * 4),
        0.0)
    return direction, change_alpha


def released_display_level(loss: np.ndarray, gain: np.ndarray, stable: np.ndarray,
                           *, source_scale_metres: float, zoom: int, latitude: float,
                           change_saturation: float = 16.0,
                           stable_saturation: float = 64.0,
                           saturation_anchor_zoom: int = 13) -> StyledLevel:
    """Mirror the released extensive-count pyramid, for comparison.

    This reproduces ``tiles.build_sparse_mbtiles`` followed by ``app.js``
    styling: sum binary evidence cells into the display pixel, compress with
    the zoom-dependent saturation constant, drop weak aggregates with the
    per-zoom evidence floor, and ramp opacity from the per-zoom floor.  It is
    here so a test can compare the two schemes on identical inputs, not
    because the viewer should import it.
    """
    from .tiles import evidence_opacity, saturation_for_zoom

    scale = web_mercator_scale(zoom, latitude)
    shape = display_shape(loss.shape, source_scale_metres, scale)
    resampler = _Resampler(loss.shape, source_scale_metres, scale, shape)

    def total(values):
        # Replicating rather than splitting below the source scale matches the
        # release's nearest-neighbour detail tier.
        return resampler.count(values.astype(np.float64))

    change_constant = saturation_for_zoom(change_saturation, zoom, saturation_anchor_zoom)
    stable_constant = saturation_for_zoom(stable_saturation, zoom, saturation_anchor_zoom)
    loss_byte = evidence_opacity(total(loss), change_constant).astype(np.float64)
    gain_byte = evidence_opacity(total(gain), change_constant).astype(np.float64)
    stable_byte = evidence_opacity(total(stable), stable_constant).astype(np.float64)

    change_floor = change_alpha_floor(zoom) / 255.0
    if zoom >= CONSENSUS_MINIMUM_ZOOM:
        direction, change_alpha = _consensus_change(
            loss_byte, gain_byte, zoom, change_constant, change_floor)
    else:
        strongest = np.maximum(loss_byte, gain_byte)
        visible = (strongest >= minimum_signed_evidence(zoom)) & (loss_byte != gain_byte)
        direction = np.where(visible, np.where(loss_byte > gain_byte, -1, 1), 0).astype(np.int8)
        change_alpha = np.where(
            visible, change_floor + (1.0 - change_floor) * strongest / 255.0, 0.0)
    stable_visible = stable_byte >= minimum_stable_evidence(zoom)
    stable_floor = stable_alpha_floor(zoom) / 255.0
    stable_alpha = np.where(
        stable_visible,
        stable_floor + (170.0 / 255.0 - stable_floor) * stable_byte / 255.0,
        0.0,
    )
    return StyledLevel(zoom=zoom, scale_metres=scale, direction=direction,
                       change_alpha=change_alpha, stable_alpha=stable_alpha)


def change_alpha_floor(zoom: int) -> float:
    """Per-zoom change opacity floor from ``viewer/app.js``."""
    if zoom <= 5:
        return 60.0
    return float({6: 70, 7: 80, 8: 90, 9: 105, 10: 125,
                  11: 150, 12: 180, 13: 210, 14: 255}.get(zoom, 255))


def minimum_signed_evidence(zoom: int) -> float:
    """Per-zoom change evidence floor from ``viewer/app.js``."""
    for limit, value in ((5, 30.0), (6, 24.0), (8, 24.0), (9, 12.0), (10, 6.0)):
        if zoom <= limit:
            return value
    return 1.0


def stable_alpha_floor(zoom: int) -> float:
    """Per-zoom stable opacity floor from ``viewer/app.js``."""
    if zoom <= 10:
        return 45.0
    return float({11: 70, 12: 90, 13: 115, 14: 145}.get(zoom, 145))


def minimum_stable_evidence(zoom: int) -> float:
    """Per-zoom stable evidence floor from ``viewer/app.js``."""
    for limit, value in ((5, 16.0), (7, 12.0), (8, 10.0), (9, 8.0), (10, 4.0)):
        if zoom <= limit:
            return value
    return 1.0


def composite_rgb(level: StyledLevel, palette: dict | None = None) -> np.ndarray:
    """Flatten a styled level over the paper background, as the viewer does."""
    palette = palette or PALETTE
    land = np.asarray(palette["land"], dtype=np.float64)
    image = np.broadcast_to(land, level.direction.shape + (3,)).astype(np.float64).copy()
    for name, sign in (("stable", 0), ("loss", -1), ("gain", 1)):
        colour = np.asarray(palette[name], dtype=np.float64)
        if name == "stable":
            alpha = level.stable_alpha
        else:
            alpha = np.where(level.direction == sign, level.change_alpha, 0.0)
        image += (colour - image) * alpha[..., None]
    return np.rint(image).astype(np.uint8)


def dominant_direction(level: StyledLevel) -> int:
    """Return the sign that carries the most opacity in a level."""
    loss = float(level.change_alpha[level.direction < 0].sum())
    gain = float(level.change_alpha[level.direction > 0].sum())
    if max(loss, gain) == 0.0:
        return 0
    return -1 if loss > gain else 1


def rendered_building_change(level: StyledLevel) -> float:
    """Integrate a level's mean signed density back into a building count.

    Only defined for a scheme that stores a density: the released extensive
    encoding has no units to integrate, which is why the released pyramid
    cannot be mass-checked against a label total.
    """
    if level.signed_mean_density is None:
        return float("nan")
    if level.covered_hectares is not None:
        return float((level.signed_mean_density * level.covered_hectares).sum())
    return float(level.signed_mean_density.sum() * hectares_per_cell(level.scale_metres))
