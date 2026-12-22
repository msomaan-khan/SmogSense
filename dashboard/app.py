from io import BytesIO
import time
import streamlit as st
import plotly.graph_objects as go
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
RESULTS=ROOT.parent/'results'/'13'
private_files=['data/history.csv','data/replay.csv.gz','data/station_assignments.csv',
               'data/spatial_weights_v2.csv','example.csv','weights/Alert42.pt']+[
               f'weights/{k}{s}.pt' for k in ['JEPA','Interval'] for s in [42,123,2026]]
private_ready=all((ROOT/f).is_file() for f in private_files)

st.set_page_config(page_title='SmogSense • Lahore',page_icon='🌫️',layout='wide')
st.markdown("""<style>
.block-container{padding-top:2.5rem;max-width:1450px}
[data-testid="stVerticalBlockBorderWrapper"]{background:white}
.eyebrow{font-size:12px;color:#006a61;font-weight:750;letter-spacing:1.6px}
.num{font-size:34px;font-weight:720;letter-spacing:-1px;color:#12384b}
.num small{font-size:14px;letter-spacing:0;font-weight:450}
.note{color:#536b78;font-size:14px;margin:4px 0 10px}
.flag{display:inline-block;padding:4px 10px;border-radius:5px;font-size:13px;font-weight:650}
</style>""",unsafe_allow_html=True)
@st.cache_data
def replay():
    p=pd.read_csv(DATA/'replay.csv.gz',parse_dates=['Origin','Target'])
    d=pd.read_csv(DATA/'history.csv',index_col=0,parse_dates=True)
    d.columns=d.columns.astype(int)
    return p,d

def local(t):return t.tz_convert(TZ).strftime('%d %b %Y · %H:%M')
def charttime(t):return t.tz_convert(TZ).tz_localize(None)
def evidence():
    st.subheader('Independent evaluation')
    st.caption('Notebook 13 · Pooled forecasts across 6, 12 and 24 hours. Natural gaps remain in the 0 h setting.')
    r=pd.read_csv(RESULTS/'test_metrics.csv')
    opt=st.selectbox('Evaluation group',['Temporal','Spatial','Spatial_future'],format_func=lambda x:{'Temporal':'Later dates · 10 stations','Spatial':'Unseen stations · full history','Spatial_future':'Unseen stations · later dates'}[x])
    g=r[(r.Split==opt)&(r.Horizon==0)]
    a=g[g.Gap==0].iloc[0]
    cols=st.columns(4)
    for col,label,value in zip(cols,['Point MAE','24 h mean MAE','Warning precision','Warning recall'],[f'{a.MAE:.2f}',f'{a.MA24_MAE:.2f}',f'{a.Precision:.1%}',f'{a.Recall:.1%}']):
        col.metric(label,value)
    st.write('**Error by forced sensor gap** · µg/m³')
    st.line_chart(g.set_index('Gap')[['MAE','MA24_MAE','Persistence_MAE']].rename(columns={'MAE':'SmogSense','MA24_MAE':'24 h mean','Persistence_MAE':'Persistence'}),color=['#007568','#536DB7','#BB572E'])
    st.dataframe(g[['Gap','N','MAE','RMSE','FP','FN','F1','Coverage_pct']].round(3),hide_index=True)
    st.caption('Gap is in hours. N counts forecast records. FP and FN count false alarms and missed extremes. The later dates at unseen stations are a subset of the full spatial evaluation.')
    st.info('On later dates at the ten development stations, only 14.2% of warnings were correct. The nominal 80% interval covered 70.46% of targets. This prototype is for research use.')
    st.download_button('Download all test metrics',(RESULTS/'test_metrics.csv').read_bytes(),'test_metrics.csv','text/csv')
st.sidebar.markdown('## SmogSense\nLahore · PM2.5')
if not private_ready:
    st.sidebar.caption('Public view · Independent results')
    st.sidebar.info('Replay and CSV inference require the private dashboard files. See dashboard/README.md.')
    evidence()
    st.stop()
from core import TZ,meta,weights,inputs,read_history,forecast,load_models
models=st.cache_resource(load_models)
mode=st.sidebar.radio('Workspace',['Historical replay','CSV forecast','Model evaluation'])
if mode=='Model evaluation':
    evidence()
    st.stop()
sid=st.sidebar.selectbox('Monitoring station',meta.index.tolist(),index=2,format_func=lambda s:meta.loc[s,'Station_Name'])
gap=st.sidebar.select_slider('Simulated outage (hours)',[0,6,12,24])
is_replay=mode=='Historical replay'
st.markdown('<div class="eyebrow">LAHORE &nbsp; / &nbsp; '+mode.upper()+'</div>',unsafe_allow_html=True)
st.title(meta.loc[sid,'Station_Name'])
elapsed=''
if is_replay:
    p,history=replay()
    available=p[(p.Sensor_ID==sid)&(p.Forced_gap==gap)]
    opts=list(available.Origin.drop_duplicates().sort_values())
    index=int(np.argmin(np.abs(pd.DatetimeIndex(opts).asi8-pd.Timestamp('2026-11-03 18:00Z').value)))
    origin=st.sidebar.select_slider('Issue time · Pakistan',opts,value=opts[index],format_func=local,key='time'+str(sid))
    actual=st.sidebar.toggle('Reveal observed outcomes',value=False)
    d=history.loc[:origin].tail(144)
    result=available[available.Origin==origin].sort_values('Horizon').copy()
    st.sidebar.caption('Replay includes only hours with observed targets at all three horizons. The evaluation page uses every valid forecast record.')
else:
    st.sidebar.download_button('Download sample CSV',(ROOT/'example.csv').read_bytes(),'example.csv','text/csv')
    f=st.sidebar.file_uploader('Hourly station readings',type=['csv'])
    st.sidebar.caption('Leave the upload empty to use the sample. The last timestamp is the forecast origin.')
    with st.expander('CSV format and station IDs'):
        st.write('Use 144 consecutive hourly rows with a timestamp column including a UTC offset. Use sensor IDs as column names and µg/m³ as values. Leave unavailable readings blank. Missing hours are preserved.')
        st.dataframe(meta[['Station_Name','Provider']])
    try: d=read_history(BytesIO(f.getvalue()) if f is not None else ROOT/'example.csv')
    except (ValueError,TypeError,UnicodeError) as e:
        st.error(str(e));st.stop()
    origin=d.index[-1]
    actual=False
    if f is None: st.info('Sample CSV · Change the station or upload your own readings in the sidebar.')
local_pm,last,age,count=inputs(d,sid,gap)
st.caption(f"{meta.loc[sid,'Provider']}   /   Sensor {sid}   /   Issued {local(origin)} PKT   /   {gap} h forced gap")
st.sidebar.divider()
st.sidebar.caption('JEPA ensemble · 3 seeds\n\nOne-hour simulated neighbour delay\n\nResearch prototype · No live data feed')
if age>24:
    st.warning('Insufficient local data. Forecasts and warnings are withheld after more than 24 hours without a reading. Choose another issue time or station.')
    st.stop()
if count<3:st.warning('Fewer than three neighbours reported for the latest spatial estimate. The model receives an unavailable spatial input for that hour.')
if not is_replay:
    with st.spinner('Running the frozen models on CPU…'):
        nets=models()
        t=time.perf_counter()
        result=forecast(d,sid,gap,nets)
        elapsed=f'   /   Inference {(time.perf_counter()-t)*1000:.0f} ms'
st.caption(f'Last reading {local_pm.loc[last]:.1f} µg/m³ at {local(last)} PKT   /   Local gap {age} h   /   {count} of {len(weights(sid))} neighbours available'+elapsed)
for box,row in zip(st.columns(3),result.itertuples()):
    color,bg,status=('#99370F','#FFE9D8','Warning triggered') if row.Alert else ('#27536A','#E4F0F5','No warning')
    with box.container(border=True):
        st.markdown(f"""<div class="eyebrow">+{row.Horizon} HOURS</div>
        <div class="num">{row.Point:.1f} <small>µg/m³</small></div>
        <div class="note">{local(row.Target)} PKT<br>Interval {row.Lower:.1f} – {row.Upper:.1f}</div>
        <span class="flag" style="background:{bg};color:{color}">{status} · {row.Score:.3f}</span>""",unsafe_allow_html=True)
        if actual:st.caption(f'Observed {row.Actual:.1f} µg/m³')
fig=go.Figure()
s=local_pm.tail(72)
fig.add_scatter(x=charttime(s.index),y=s,mode='lines',name='Observed history',line=dict(color='#233D53',width=2))
times=charttime(pd.DatetimeIndex(result.Target))
fig.add_scatter(x=times,y=result.Lower,line=dict(width=0),showlegend=False,hoverinfo='skip')
fig.add_scatter(x=times,y=result.Upper,line=dict(width=0),fill='tonexty',fillcolor='rgba(0,130,113,.15)',name='Adjusted interval',hoverinfo='skip')
fig.add_scatter(x=times,y=result.Point,mode='lines+markers',line=dict(color='#007568',width=3),marker=dict(size=9),name='Forecast')
if actual:fig.add_scatter(x=times,y=result.Actual,mode='markers',marker=dict(symbol='diamond',size=11,color='#974DAD'),name='Observed outcome')
fig.add_hline(y=270,line_dash='dot',line_color='#AE4A20',annotation_text='Extreme threshold · 270',annotation_position='top left')
fig.add_vline(x=charttime(origin),line_dash='dash',line_color='#748791')
fig.update_layout(height=360,margin=dict(t=24,l=10,r=20,b=5),legend=dict(orientation='h',y=-.2),plot_bgcolor='white',paper_bgcolor='white',hovermode='x unified',yaxis=dict(title='PM2.5 (µg/m³)',rangemode='tozero',gridcolor='#E6ECEC'),xaxis=dict(tickformat='%d %b<br>%H:%M'))
st.plotly_chart(fig,config={'displayModeBar':False})
st.caption('Pakistan time · Forecasts are issued only at the three marked horizons. Blank history segments indicate missing data.')
st.info('The warning head uses a score cutoff of 0.20 for PM2.5 ≥ 270 µg/m³. The score is not a probability. A warning can occur below the point threshold. Temporal test precision was 14.2%.')
with st.expander('How to interpret the interval'):
    st.write('A separate quantile ensemble estimates a nominal 80% range. Its adjusted interval covered 70.46% of later observations at development stations. The point forecast can fall outside it. No warning does not imply safe air.')
fields=['Sensor_ID','Origin','Target','Horizon','Point','Lower','Upper','Score','Alert','Forced_gap']
st.download_button('Export forecasts · CSV',result[fields+(['Actual'] if actual else [])].to_csv(index=False),f'smogsense_{sid}_{gap}h.csv','text/csv')
