from pathlib import Path
import json
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[2]
output=Path(__file__).resolve().parent
results=[];tile_results=[]
for day in ['2016-06-30','2019-06-30','2026-06-30']:
    frames=[]
    paths=sorted((root/'cache/building-presence-stac-selections'/day).glob('*/selection.parquet'))
    assert len(paths)==106
    for path in paths:
        frame=pd.read_parquet(path,columns=['window_id','tile','minx','miny','target_date','selected_count',*[f'sensing_{rank}' for rank in range(4)]])
        assert len(frame)==10000 and frame.target_date.eq(day).all()
        frames.append(frame)
    data=pd.concat(frames,ignore_index=True)
    assert data.window_id.is_unique
    sensing=data[[f'sensing_{rank}' for rank in range(4)]]
    assert sensing.notna().sum(axis=1).eq(data.selected_count).all()
    nominal=pd.Timestamp(day);cutoff=nominal-pd.Timedelta(days=365)
    complete=data.selected_count.eq(4)
    oldest=sensing.min(axis=1)
    age=(nominal-oldest.dt.floor('D')).dt.days
    exact_age=(nominal-oldest).dt.total_seconds()/86400
    outside=(sensing.lt(cutoff)|sensing.ge(nominal)).any(axis=1)
    values=age[complete]
    stats={'min':values.min(),'p05':values.quantile(.05),'q1':values.quantile(.25),'median':values.median(),'q3':values.quantile(.75),'p95':values.quantile(.95),'max':values.max()}
    entry=dict(nominal_date=day,earliest_allowed=cutoff.date().isoformat(),cells=len(data),complete_stacks=int(complete.sum()),incomplete_stacks=int((~complete).sum()),incomplete_percent=float((~complete).mean()*100),
               selected_count_distribution={str(k):int(v) for k,v in data.selected_count.value_counts().sort_index().items()},
               complete_stacks_outside_cutoffs=int((outside&complete).sum()),all_cells_with_any_capture_outside_cutoffs=int(outside.sum()),
               incomplete_or_outside=int((~complete|outside).sum()),calendar_days={k:float(v) for k,v in stats.items()},
               elapsed_days={k:float(v) for k,v in zip(['min','p05','q1','median','q3','p95','max'],exact_age[complete].quantile([0,.05,.25,.5,.75,.95,1]).values)},
               furthest_capture_date_min=str(oldest[complete].min()),furthest_capture_date_max=str(oldest[complete].max()))
    for name,mask in [('oldest',complete&age.eq(values.max())),('youngest',complete&age.eq(values.min()))]:
        sample=data.loc[mask,['window_id','tile','minx','miny']].head(10).copy();sample['oldest_capture']=oldest[mask].head(10).astype(str).values
        entry[name+'_examples']=sample.to_dict(orient='records')
    results.append(entry)
    data['oldest_age_days']=age;data['outside_cutoffs']=outside
    for tile,frame in data.groupby('tile'):
        selected=frame.loc[frame.selected_count.eq(4),'oldest_age_days']
        tile_results.append(dict(date=day,tile=tile,complete_stacks=len(selected),incomplete_stacks=int(frame.selected_count.lt(4).sum()),outside_cutoffs=int(frame.outside_cutoffs.sum()),min=selected.min(),median=selected.median(),max=selected.max()))
    print(json.dumps({k:v for k,v in entry.items() if not k.endswith('_examples')},indent=2),flush=True)
(output/'summary.json').write_text(json.dumps(results,indent=2))
pd.DataFrame([dict(date=r['nominal_date'],**r['calendar_days'],complete_stacks=r['complete_stacks'],incomplete_stacks=r['incomplete_stacks'],outside_cutoffs=r['complete_stacks_outside_cutoffs']) for r in results]).to_csv(output/'summary.csv',index=False)
pd.DataFrame(tile_results).to_csv(output/'by-tile.csv',index=False)
