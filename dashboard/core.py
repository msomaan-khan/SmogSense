from datetime import timedelta
from pathlib import Path
import json
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
cfg=json.loads((ROOT.parent/'checkpoints'/'selection.json').read_text())
fc=cfg['data']
mu,sd=fc['training_mean'],fc['training_std']
features=cfg['architecture']['features']
meta=pd.read_csv(DATA/'station_assignments.csv').set_index('Sensor_ID')
dev=meta.index[meta.Assignment=='Development'].tolist()
W=pd.read_csv(DATA/'spatial_weights_v2.csv',index_col=0)
W.columns=W.columns.astype(int)
TZ='Asia/Karachi'
def require(ok,msg):
    if not ok: raise ValueError(msg)
def read_history(src):
    d=pd.read_csv(src,dtype=str)
    require('timestamp' in d and len(d)>0,'Provide a timestamp column and hourly readings.')
    raw=d.pop('timestamp')
    require(raw.str.contains(r'(?:Z|[+-]\d\d:?\d\d)$',na=False).all(),'Use timestamps with a UTC offset or Z.')
    d.index=pd.to_datetime(raw,utc=True,errors='raise')
    require(d.index.is_unique and (d.index==d.index.floor('h')).all(),'Use distinct whole hours.')
    require(set(d.columns)<=set(map(str,meta.index)),'Station columns must be unique known sensor IDs.')
    d.columns=d.columns.astype(int)
    d=d.apply(pd.to_numeric,errors='raise').astype(float)
    require(not np.isinf(d.values).any() and not (d<0).any().any(),'Only nonnegative, finite readings or blanks are accepted.')
    end=d.index.max()
    require(end-d.index.min()>=timedelta(hours=143),'Include at least 144 hours of history.')
    return d.reindex(pd.date_range(end=end,periods=144,freq='h')).reindex(columns=meta.index)
def weights(sid):
    ids=[s for s in dev if s!=sid]
    if sid in dev: return W.loc[sid,ids]
    lat,lon=np.radians(meta.loc[sid,['Latitude','Longitude']].to_numpy(float))
    a,b=np.radians(meta.loc[ids,['Latitude','Longitude']].to_numpy(float)).T
    h=np.sin((a-lat)/2)**2+np.cos(lat)*np.cos(a)*np.sin((b-lon)/2)**2
    w=1/np.maximum(12742*np.arcsin(np.sqrt(h.clip(0,1))),.1)
    return pd.Series(w/w.sum(),index=ids)
def build(target,network):
    sid=target.name
    w=weights(sid)
    require(sid not in w.index and set(w.index)<=set(dev) and np.isclose(w.sum(),1),'Invalid neighbours')
    near=network.loc[:,w.index].shift(1)
    count=near.notna().sum(axis=1)
    den=near.notna().astype(float).mul(w,axis=1).sum(axis=1)
    spatial=(near.fillna(0).mul(w,axis=1).sum(axis=1)/den.replace(0,np.nan)).where(count>=fc['minimum_neighbours'])
    missing=target.isna()
    gap=missing.astype(int).groupby((~missing).cumsum().to_numpy()).cumsum()
    x=pd.DataFrame(index=target.index)
    x['pm25_input']=((target-mu)/sd).fillna(0)
    x['missing_mask']=missing.astype(int)
    x['spatial_pm25']=((spatial-mu)/sd).fillna(0)
    x['spatial_available']=spatial.notna().astype(int)
    x['neighbour_fraction']=count/len(w)
    x['missing_duration']=gap.clip(upper=72)/72
    t=target.index.tz_convert('Asia/Karachi')
    for name,value,period in [('hour',t.hour,24),('weekday',t.dayofweek,7),('month',t.month-1,12)]:
        x[name+'_sin']=np.sin(2*np.pi*value/period)
        x[name+'_cos']=np.cos(2*np.pi*value/period)
    return x[features].to_numpy(dtype=np.float32)

def inputs(d,sid,gap):
    local=d[sid].copy()
    if gap: local.iloc[-gap:]=np.nan
    last=local.last_valid_index()
    age=int((d.index[-1]-last)/timedelta(hours=1)) if last is not None else 144
    available=int(d.loc[d.index[-2],weights(sid).index].count())
    return local,last,age,available

def load_models():
    from inference import restore_model
    import torch
    torch.set_num_threads(min(torch.get_num_threads(),4))
    def load(name,kind):
        state=torch.load(ROOT/'weights'/(name+'.pt'),map_location='cpu',weights_only=True)
        return restore_model(state,cfg['architecture'],kind)
    return ([load('JEPA'+str(s),'point') for s in cfg['point_seeds']],
            [load('Interval'+str(s),'multi') for s in cfg['interval_seeds']],load('Alert42','multi'))
def forecast(d,sid,gap,nets):
    import torch
    _,_,age,_=inputs(d,sid,gap)
    require(age<=24,'Insufficient recent local data.')
    a=build(d[sid],d)[-72:].copy()
    if gap:
        a[-gap:,0]=0
        a[-gap:,1]=1
        a[-gap:,5]=np.minimum(72,a[-gap-1,5]*72+np.arange(1,gap+1))/72
    x=torch.from_numpy(a[None])
    pts,intervals,alarm=nets
    with torch.inference_mode():
        p=torch.stack([(m(x)*sd+mu).clamp_min(0) for m in pts]).mean(0)[0].numpy()
        q=torch.stack([(m(x)[2]*sd+mu).clamp_min(0) for m in intervals]).mean(0)[0].numpy()
        score=alarm(x)[1].sigmoid()[0].numpy()
    h=cfg['horizons']
    r=np.array([cfg['expansion_by_horizon'][str(v)] for v in h])
    return pd.DataFrame(dict(Sensor_ID=sid,Origin=d.index[-1],Target=d.index[-1]+pd.to_timedelta(h,unit='h'),
        Horizon=h,Point=p,Lower=np.maximum(q[:,0]-r,0),Upper=q[:,2]+r,Score=score,Alert=score>=cfg['cutoff'],Forced_gap=gap))
