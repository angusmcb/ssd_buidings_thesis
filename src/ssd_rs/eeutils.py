import ee

from .config import BORDER_BUFFER_M


def south_sudan_geometry(buffer_m: float = BORDER_BUFFER_M) -> ee.Geometry:
    return (
        ee.FeatureCollection("WM/geoLab/geoBoundaries/600/ADM0")
        .filter(ee.Filter.eq("shapeGroup", "SSD"))
        .first()
        .geometry()
        .simplify(1000)
        .buffer(buffer_m)
    )


def utm_point(zone: int) -> ee.Geometry:
    points = {35: ee.Geometry.Point(27, 7), 36: ee.Geometry.Point(33, 7)}
    return points[zone]


def open_buildings(zone: int | None = None, year: int | None = None) -> ee.ImageCollection:
    """Get the open buildings image collection. Optionally with zone and year filtering"""

    open_buildings: ee.ImageCollection = ee.ImageCollection(
        "GOOGLE/Research/open-buildings-temporal/v1"
    )

    if zone:
        open_buildings = open_buildings.filterBounds(utm_point(zone))

    if year:
        open_buildings = open_buildings.filterDate(str(year), str(year + 1))

    open_buildings = open_buildings.map(
        lambda img: img.set(
            "year",
            ee.Number.parse(ee.Date(img.get("system:time_start")).format(ee.String("YYYY"))),
        )
    )

    return open_buildings


def open_buildings_fraction_with_threshold(threshold: float, zone: int | None = None) -> ee.Image:
    """Returns a single image, where each band is a year and the values represent the building fraction in that cell. Pixels below confidence threshold are 0."""
    return (
        open_buildings(zone)
        .map(lambda img: img.select(0).where(img.select(2).lt(threshold), ee.Image(0)))
        .toBands()
        .rename(
            ee.List(open_buildings(zone).aggregate_array("year")).map(
                lambda num: ee.Number(num).format("%d")
            )
        )
        .set("system:index", f"{int(threshold * 100):02d}")
    )


def open_buildings_fraction_with_thresholds(thresholds: list, zone: int | None = None) -> ee.Image:
    return ee.ImageCollection(
        [open_buildings_fraction_with_threshold(threshold, zone) for threshold in thresholds]
    ).toBands()


def open_buildings_year_diff(zone: int) -> ee.Image:

    ob = open_buildings(zone)

    def make_diff(year):
        year = ee.Number(year)
        after = ob.filter(ee.Filter.eq("year", year.add(1))).first()
        before = ob.filter(ee.Filter.eq("year", year.subtract(1))).first()
        return (
            after.subtract(before)
            .set("system:time_start", ee.Date.fromYMD(year, 1, 1).millis())
            .set("year", year)
        )

    return ee.ImageCollection.fromImages(ee.List.sequence(2017, 2022).map(make_diff))


def ssmap(
    layer,
    vis_params: dict | None = None,
    name: str | None = None,
    shown: bool = True,
    opacity: float = 1,
):
    import geemap  # imported lazily so the module works where geemap is absent

    m = geemap.Map()
    m.center_object(south_sudan_geometry(), 7, 1000)
    m.add_layer(layer, vis_params, name, shown, opacity)
    return m
