"""Run the frozen daily warning on data it has not seen."""
import urllib.error

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import daily

READY = daily.installed()
networks = st.cache_resource(daily.load_networks)() if READY else None


@st.cache_data
def readings():
    d = pd.read_csv(daily.ROOT / 'data' / 'daily_test_readings.csv')
    return daily.remove_stuck(pd.Series(d.pm25.to_numpy(), pd.to_datetime(d.timestamp, utc=True)).asfreq('h'))


@st.cache_data(show_spinner='Reading the OpenAQ archive…', ttl=3600)
def archive(sensor, day):
    return daily.fetch(sensor, day)


local = lambda t: t.tz_convert(daily.TZ)
st.title('Daily warning')
st.caption('Will at least one of the next 24 hours reach 270 µg/m³?')
SOURCES = (['Final test replay'] if READY else []) + ['OpenAQ station', 'Upload a CSV']
source = st.sidebar.radio('Readings', SOURCES)
hidden = st.sidebar.select_slider('Hide the last hours (sensor outage)', [0, 6, 12, 18])
reveal = False
try:
    if source == 'Final test replay':
        series = readings()
        evenings = [t for t in series.index if local(t).hour == 18 and t >= series.index[95] and t <= series.index[-25]]
        days = [local(t).date() for t in evenings]
        day = st.sidebar.date_input('Evening', pd.Timestamp('2024-11-01').date(), days[0], days[-1], key='replay')
        origin = evenings[days.index(day)]
        title = 'US Diplomatic Post, Lahore'
        st.sidebar.caption('Good examples: 1 November 2024 (caught), 27 December 2024 (false alarm), 17 October 2024 (missed).')
    elif source == 'OpenAQ station':
        sensor = st.sidebar.selectbox('Station', list(daily.STATIONS), index=list(daily.STATIONS).index('14671511') if '14671511' in daily.STATIONS else 0,
                                      format_func=lambda s: daily.STATIONS[s]['name'])
        today = pd.Timestamp.now(daily.TZ).date()
        day = st.sidebar.date_input('Evening', today - pd.Timedelta(days=5), pd.Timestamp('2025-11-25').date(), today, key='archive')
        series, origin = archive(sensor, str(day))
        title = f"{daily.STATIONS[sensor]['name']} · {daily.STATIONS[sensor]['provider']}"
        st.sidebar.caption('Real readings from the public OpenAQ archive. New days appear there after about three days. Needs internet.')
    else:
        st.sidebar.download_button('Download a template', 'timestamp,pm25\n' + '\n'.join(
            f'{t.isoformat()},' for t in pd.date_range(end=pd.Timestamp('2026-12-20 18:00', tz=daily.TZ), periods=72, freq='h')), 'template.csv', 'text/csv')
        file = st.sidebar.file_uploader('Hourly readings', type=['csv'])
        if file is None:
            st.info('Upload a CSV with the columns **timestamp** (with a UTC offset) and **pm25** (µg/m³). Include at least 72 hours and leave missing hours blank. '
                    'The last row is the time of the decision.')
            st.stop()
        series = daily.read_upload(file)
        origin, title = series.index[-1], file.name
except (ValueError, urllib.error.URLError, OSError) as error:
    st.error(f'The readings could not be loaded. {error}')
    st.stop()

ahead, peak = daily.outcome(series, origin)
if source != 'Upload a CSV':
    reveal = st.sidebar.toggle('Reveal what happened', False)
st.markdown(f'**{title}** · decision on {local(origin):%d %b %Y at %H:%M} Pakistan time')
result = daily.predict(series[:origin], networks, hidden)
if result is None:
    st.warning('No warning can be given. The sensor has sent nothing for 24 hours. Choose another evening or station.')
    st.stop()
if local(origin).hour != 18:
    st.info('The system was tested for decisions at 18:00 Pakistan time. Treat other hours with care.')

main, score = result['main'], result['scores'][result['main']]
alarm = result['warn'][main]
color, back, head = ('#99370F', '#FFE9D8', 'Smog warning for the next 24 hours') if alarm else ('#0B5D4F', '#DDF1EC', 'No warning for the next 24 hours')
st.markdown(f'<div class="verdict" style="background:{back};color:{color}"><b>{head}</b><br>'
            f'<span>{main} score {score:.2f} · warns from {daily.CUT[main]:.2f}</span></div>', unsafe_allow_html=True)
if not READY:
    st.caption('The LSTM weights are private and not installed, so this view uses the published logistic regression. See dashboard/README.md.')
for col, (label, value) in zip(st.columns(4), [
        ('Mean, last 24 h', f"{result['scores']['Mean rule']:.0f} µg/m³"), ('Highest, last 24 h', f"{result['highest']:.0f} µg/m³"),
        ('Last reading', 'Now' if result['age'] == 0 else f"{result['age']} h ago"), ('Missing in 72 h', f"{result['missing']} h")]):
    col.metric(label, value)

if reveal:
    if peak is None:
        st.info('Fewer than 18 of the next 24 hours were recorded, so this evening can\'t be scored.')
    else:
        smog = peak >= daily.LIMIT
        text = {(True, True): 'Correct warning', (True, False): 'False alarm', (False, True): 'Missed smog day', (False, False): 'Correct, no smog'}[alarm, smog]
        (st.success if alarm == smog else st.error)(f'**{text}.** The highest reading in the next 24 hours was {peak:.0f} µg/m³.')

history = result['history']
fig = go.Figure()
fig.add_scatter(x=local(history.index).tz_localize(None), y=history, mode='lines', name='Seen by the model', line=dict(color='#007568', width=3))
if reveal:
    fig.add_scatter(x=local(ahead.index).tz_localize(None), y=ahead, mode='lines', name='Next 24 hours', line=dict(color='#BB572E', width=3))
now = local(origin).tz_localize(None)
fig.add_vrect(x0=now, x1=now + pd.Timedelta(hours=24), fillcolor='#E8EDF0', opacity=.6, line_width=0, layer='below')
fig.add_hline(y=daily.LIMIT, line_dash='dot', line_color='#99370F', annotation_text='270', annotation_position='top left')
fig.update_layout(height=370, margin=dict(t=30, l=10, r=20, b=5), plot_bgcolor='white', paper_bgcolor='rgba(0,0,0,0)', hovermode='x unified',
                  legend=dict(orientation='h', y=1.12, x=0), yaxis=dict(title='PM2.5 (µg/m³)', rangemode='tozero', gridcolor='#E6ECEC'),
                  xaxis=dict(gridcolor='#F0F3F4', range=[now - pd.Timedelta(hours=72), now + pd.Timedelta(hours=24)]))
st.plotly_chart(fig, config={'displayModeBar': False})
st.caption('The shaded area is the period the warning covers. Gaps in the line are missing readings.')

with st.expander('What the other methods say'):
    st.dataframe(pd.DataFrame([dict(Method='24-hour mean' if m == 'Mean rule' else m, Value=round(v, 2), Cutoff=round(daily.CUT[m], 2),
                                    Decision='Warning' if result['warn'][m] else 'No warning') for m, v in result['scores'].items()]), hide_index=True)
    st.caption('The 24-hour mean is in µg/m³. The model values are scores between 0 and 1.')
st.info('On the final test about four of five LSTM warnings were correct, and it caught 89% of smog days. It follows recent pollution well and can miss sudden spikes. Do not use it for health decisions.')
