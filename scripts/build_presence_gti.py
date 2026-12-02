"""One GeoPackage, one GTI layer per published STAC date."""
import json
import math
from pathlib import Path
from urllib.parse import urljoin
import geopandas as gpd
import pyogrio
from shapely.geometry import shape

root=Path(__file__).resolve().parent
metadata_root=root.parent/'stac-metadata'
base='https://huggingface.co/buckets/angusmcb/buildings/resolve/building_presence_stac/'
output=root/'building_presence.gti.gpkg'
assert not output.exists()
collection=json.loads((metadata_root/'collection.json').read_text())
links=[link for link in collection['links'] if link['rel']=='item']
assert len(links)==318
for day in ['2016-06-30','2019-06-30','2026-06-30']:
    rows=[]
    for link in links:
        path=metadata_root/link['href']
        item=json.loads(path.read_text())
        if not item['properties']['datetime'].startswith(day):
            continue
        item_url=urljoin(base,link['href'])
        rows.append(dict(tile=item['properties']['mgrs:tile'],item_id=item['id'],
                         stac_item=item_url,location='/vsicurl/'+urljoin(item_url,item['assets']['presence']['href']),
                         geometry=shape(item['geometry'])))
    assert len(rows)==106 and len({row['tile'] for row in rows})==106
    frame=gpd.GeoDataFrame(rows,crs=4326).to_crs(32636).sort_values('tile')
    metadata=dict(RESX='1',RESY='1',BAND_COUNT='1',DATA_TYPE='Byte',NODATA='255',
                  BAND_1_SCALE='0.01',BAND_1_OFFSET='0',BAND_1_UNITTYPE='1',
                  COLOR_INTERPRETATION='gray',RESAMPLING='nearest',SORT_FIELD='tile',SORT_FIELD_ASC='YES')
    metadata.update({f'OVERVIEW_{i}_FACTOR':str(2**(i+1)) for i in range(10)})
    for key,value,rounding in zip(('MINX','MINY','MAXX','MAXY'),frame.total_bounds,(math.floor,math.floor,math.ceil,math.ceil)):
        metadata[key]=str(rounding(value))
    frame.to_file(output,layer=day,driver='GPKG',engine='pyogrio',layer_metadata=metadata,
                  dataset_metadata={'TILE_INDEX_LAYER':'2026-06-30'})
assert set(pyogrio.list_layers(output)[:,0])=={'2016-06-30','2019-06-30','2026-06-30'}
print(output,output.stat().st_size,'bytes; three layers,106tiles each')
