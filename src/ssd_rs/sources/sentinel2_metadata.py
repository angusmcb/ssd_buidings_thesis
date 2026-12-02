"""Mean solar and per-band viewing angles from Sentinel-2 granule XML."""

import math
import xml.etree.ElementTree as ET


ANGLE_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07",
               "B08", "B8A", "B09", "B10", "B11", "B12"]


def granule_angles(path):
    """Read degrees; retain all 13 bands, including B10 absent from L2A pixels.

    Scalar viewing azimuth is a circular mean across available bands; zenith
    uses their arithmetic mean. Raw per-band values remain available separately.
    """
    root = ET.parse(path).getroot()
    # Strip namespace prefixes so different SAFE processing versions agree.
    for element in root.iter():
        element.tag = element.tag.split("}")[-1]
    sun = root.find(".//Mean_Sun_Angle")
    viewing = {int(element.attrib["bandId"]): element
               for element in root.findall(".//Mean_Viewing_Incidence_Angle")}
    if sun is None or not viewing:
        raise ValueError(f"Missing Sentinel solar/viewing angles: {path}")
    def values(name):
        return [float(viewing[index].findtext(name)) if index in viewing else None
                for index in range(len(ANGLE_BANDS))]
    azimuth, zenith = values("AZIMUTH_ANGLE"), values("ZENITH_ANGLE")
    available_azimuth = [math.radians(value) for value in azimuth
                         if value is not None and math.isfinite(value)]
    available_zenith = [value for value in zenith
                        if value is not None and math.isfinite(value)]
    if not available_azimuth or not available_zenith:
        raise ValueError(f"No finite Sentinel viewing angles: {path}")
    return {
        "mean_solar_azimuth": float(sun.findtext("AZIMUTH_ANGLE")),
        "mean_solar_zenith": float(sun.findtext("ZENITH_ANGLE")),
        "mean_incidence_azimuth": math.degrees(math.atan2(
            sum(math.sin(value) for value in available_azimuth),
            sum(math.cos(value) for value in available_azimuth))) % 360,
        "mean_incidence_zenith": sum(available_zenith) / len(available_zenith),
        "band_incidence_azimuth": azimuth, "band_incidence_zenith": zenith,
    }
