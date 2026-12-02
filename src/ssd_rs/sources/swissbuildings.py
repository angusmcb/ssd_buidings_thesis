"""Read swissBUILDINGS3D solids as their horizontal polygon projections.

GeoPandas cannot decode TIN WKB. Use GDAL's own TIN-to-MultiPolygon
conversion before handing standard 2D polygons to Shapely.
"""

import ctypes
import warnings
from ctypes.util import find_library
from pathlib import Path

import pyogrio
import shapely


def projected_buildings(path, start=0):
    """Yield source row, selected attributes and a dissolved 2D solid outline.

    ``start`` supports continuing an expensive national conversion after the
    last committed GeoPackage batch. The input must remain the same release.
    """
    package = Path(pyogrio.__file__).parent
    candidates = [*package.glob(".dylibs/libgdal*.dylib"),
                  *package.parent.glob("pyogrio.libs/libgdal*.so*")]
    library = ctypes.CDLL(str(candidates[0]) if candidates else find_library("gdal"))
    pointer, integer, string = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p

    def bind(name, result, arguments):
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
        return function

    bind("GDALAllRegister", None, [])()
    open_dataset = bind("GDALOpenEx", pointer, [string, ctypes.c_uint, pointer, pointer, pointer])
    close_dataset = bind("GDALClose", None, [pointer])
    get_layer = bind("GDALDatasetGetLayerByName", pointer, [pointer, string])
    next_feature = bind("OGR_L_GetNextFeature", pointer, [pointer])
    seek = bind("OGR_L_SetNextByIndex", integer, [pointer, ctypes.c_longlong])
    definition = bind("OGR_L_GetLayerDefn", pointer, [pointer])
    field_index = bind("OGR_FD_GetFieldIndex", integer, [pointer, string])
    field_value = bind("OGR_F_GetFieldAsString", string, [pointer, integer])
    feature_geometry = bind("OGR_F_GetGeometryRef", pointer, [pointer])
    destroy_feature = bind("OGR_F_Destroy", None, [pointer])
    clone_geometry = bind("OGR_G_Clone", pointer, [pointer])
    to_multipolygon = bind("OGR_G_ForceToMultiPolygon", pointer, [pointer])
    flatten = bind("OGR_G_FlattenTo2D", None, [pointer])
    wkb_size = bind("OGR_G_WkbSize", integer, [pointer])
    export_wkb = bind("OGR_G_ExportToWkb", integer, [pointer, integer, pointer])
    destroy_geometry = bind("OGR_G_DestroyGeometry", None, [pointer])
    dataset = open_dataset(str(path).encode(), 4, None, None, None)
    if not dataset:
        raise OSError(f"GDAL could not open {path}")
    try:
        layer = get_layer(dataset, b"Building_solid")
        if not layer:
            raise ValueError("The source has no Building_solid layer")
        fields = ["UUID", "HERKUNFT_JAHR", "HERKUNFT_MONAT", "REVISION_JAHR",
                  "REVISION_MONAT", "DACH_MIN", "DACH_MAX", "GESAMTHOEHE", "EGID"]
        indexes = {name: field_index(definition(layer), name.encode()) for name in fields}
        if indexes["UUID"] < 0 or indexes["REVISION_JAHR"] < 0:
            raise ValueError("Missing building identity or revision year")
        if start and seek(layer, start) != 0:
            raise OSError(f"Cannot resume source at row {start}")
        source_row = start
        while feature := next_feature(layer):
            converted = None
            try:
                attributes = {
                    name: (field_value(feature, index).decode() or None) if index >= 0 else None
                    for name, index in indexes.items()
                }
                original = feature_geometry(feature)
                if not original:
                    raise ValueError(f"Missing geometry: {attributes['UUID']}")
                converted = to_multipolygon(clone_geometry(original))
                flatten(converted)
                buffer = ctypes.create_string_buffer(wkb_size(converted))
                if export_wkb(converted, 1, buffer) != 0:
                    raise ValueError(f"Cannot export geometry: {attributes['UUID']}")
                faces = shapely.get_parts(shapely.from_wkb(buffer.raw))
                positive_faces = faces[shapely.area(faces) > 0]
                if len(positive_faces) == 0:
                    warnings.warn(
                        f"Skipping solid with no positive-area XY faces: {attributes['UUID']} "
                        f"(source row {source_row})", stacklevel=2)
                    source_row += 1
                    continue
                polygon = shapely.union_all(positive_faces)
                if not polygon.is_valid:
                    reason = shapely.is_valid_reason(polygon)
                    repaired = shapely.make_valid(polygon)
                    polygon = shapely.union_all([
                        part for part in shapely.get_parts(repaired)
                        if part.geom_type in {"Polygon", "MultiPolygon"}
                    ])
                    warnings.warn(
                        f"Repaired projected solid: {attributes['UUID']} "
                        f"(source row {source_row}; {reason})", stacklevel=2)
                if polygon.is_empty or not polygon.is_valid:
                    raise ValueError(f"Invalid projected solid: {attributes['UUID']}")
                yield source_row, attributes, polygon
                source_row += 1
            finally:
                if converted:
                    destroy_geometry(converted)
                destroy_feature(feature)
    finally:
        close_dataset(dataset)
