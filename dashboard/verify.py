from core import *
nets=load_models()
d=pd.read_csv(DATA/'history.csv',index_col=0,parse_dates=True)
d.columns=d.columns.astype(int)
p=pd.read_csv(DATA/'replay.csv.gz',parse_dates=['Origin','Target'])
seen=[]
for sid in meta.index:
    for gap in [0,6,12,24]:
        g=p[(p.Sensor_ID==sid)&(p.Forced_gap==gap)]
        for t in g.Origin.unique()[::-1]:
            hist=d.loc[:t].tail(144)
            if inputs(hist,sid,gap)[2]<=24:break
        else:continue
        print(sid,gap,t,flush=True)
        v=forecast(hist,sid,gap,nets)
        truth=g[g.Origin==t].sort_values('Horizon')
        for k in ['Point','Lower','Upper','Score']:
            np.testing.assert_allclose(v[k],truth[k],atol=.001,rtol=.0001)
        seen.append((sid,gap))
print('Matched',len(seen),'station / outage cases over',len(set(s for s,g in seen)),'stations')
assert len(set(s for s,g in seen))==12
