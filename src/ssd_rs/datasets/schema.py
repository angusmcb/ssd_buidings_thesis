"""Shared, model-independent fields stored with each temporal image stack."""

METADATA_COLUMNS = (
    "relative_time",
    "incidence_azimuth_sin",
    "incidence_azimuth_cos",
    "incidence_zenith_normalized",
    "solar_azimuth_sin",
    "solar_azimuth_cos",
    "solar_zenith_normalized",
    "latitude_normalized",
    "longitude_normalized",
)
META_CHANNELS = len(METADATA_COLUMNS)
