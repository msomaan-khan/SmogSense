"""Run the frozen daily warning on data it has not seen."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import daily
import ui

READY = daily.installed()
networks = st.cache_resource(daily.load_networks)() if READY else None
STYLE = {'Caught': (ui.BLUE, 'square'), 'False alarm': (ui.AMBER, 'square'), 'Missed': (ui.BRICK, 'diamond'),
         'Clear day': (ui.PALE, 'square'), 'Not scored': ('#eceff2', 'square')}
EXAMPLES = {'Smog caught': '2024-11-01', 'False alarm': '2024-12-27', 'Smog missed': '2024-10-17'}


@st.cache_data
def readings():
    d = pd.read_csv(daily.ROOT / 'data' / 'daily_test_readings.csv')
    return daily.remove_stuck(pd.Series(d.pm25.to_numpy(), pd.to_datetime(d.timestamp, utc=True)).asfreq('h'))


@st.cache_data(show_spinner='Scoring every evening of the test season')
def season():
    return daily.season(readings(), networks)


@st.cache_data(show_spinner='Reading the OpenAQ archive', ttl=3600)
def archive(sensor, day):
    return daily.fetch(sensor, day)


def go_to(day):
    st.session_state.replay = pd.Timestamp(day).date()


def move(key, step, low, high):
    st.session_state[key] = min(max(st.session_state[key] + pd.Timedelta(days=step), low), high)


def picked():
    points = st.session_state.calendar.selection.points
    if points:
        go_to(points[0]['customdata'][0])


def choose_day(key, low, high):
    back, date, forward, switch = st.columns([1.25, 1.9, 1.25, 3.2], vertical_alignment='bottom')
    back.button('Previous', icon=':material/chevron_left:', on_click=move, args=(key, -1, low, high), width='stretch', disabled=st.session_state[key] <= low)
    day = date.date_input('Evening', min_value=low, max_value=high, key=key, format='DD/MM/YYYY')
    forward.button('Next', icon=':material/chevron_right:', on_click=move, args=(key, 1, low, high), width='stretch', disabled=st.session_state[key] >= high)
    return day, switch.toggle('Reveal what happened next', key='reveal')


local = lambda t: t.tz_convert(daily.TZ)
wall = lambda t: t.tz_convert(daily.TZ).tz_localize(None)
SOURCES = (['Final test year'] if READY else []) + ['OpenAQ station', 'My own file']
if st.session_state.get('open_station'):
    st.session_state.source, st.session_state.sensor = 'OpenAQ station', st.session_state.pop('open_station')
with st.sidebar:
    source = st.radio('Where the readings come from', SOURCES, key='source')
    controls = st.container()
    hidden = st.select_slider('Sensor silent before the decision (hours)', [0, 6, 12, 18], help='Hides the last readings from the model, as if the sensor had failed.')
reveal, peak, ahead = False, None, None
top = st.container()
try:
    if source == 'Final test year':
        series = readings()
        evenings = {local(t).date(): t for t in series.index[95:-24] if local(t).hour == 18}
        st.session_state.setdefault('replay', pd.Timestamp('2024-11-01').date())
        with controls:
            st.write('Jump to an example')
            for label, date in EXAMPLES.items():
                st.button(label, on_click=go_to, args=(date,), width='stretch')
        with top:
            day, reveal = choose_day('replay', min(evenings), max(evenings))
        origin, title = evenings[day], 'US Diplomatic Post'
    elif source == 'OpenAQ station':
        with controls:
            sensor = st.selectbox('Station', list(daily.STATIONS), index=list(daily.STATIONS).index('14671511'), key='sensor',
                                  format_func=lambda s: daily.STATIONS[s]['name'])
            st.caption('Public readings. New days reach the archive after about three days. This needs internet.')
        today = pd.Timestamp.now(daily.TZ).date()
        st.session_state.setdefault('archive_day', today - pd.Timedelta(days=5))
        with top:
            day, reveal = choose_day('archive_day', pd.Timestamp('2025-11-25').date(), today)
        series, origin = archive(sensor, str(day))
        title = daily.STATIONS[sensor]['name']
    else:
        with controls:
            st.download_button('Download a template', 'timestamp,pm25\n' + '\n'.join(
                f'{t.isoformat()},' for t in pd.date_range(end=pd.Timestamp('2026-12-20 18:00', tz=daily.TZ), periods=72, freq='h')), 'template.csv', 'text/csv', width='stretch')
            file = st.file_uploader('Hourly readings (CSV)', type=['csv'])
        if file is None:
            ui.sky(60, 'Add your readings to get a decision', 'Use the template in the sidebar. It needs 72 hours or more, one row for each hour.<br>'
                   'Write timestamps with a UTC offset and pm25 in µg/m³. Leave missing hours blank.')
            st.stop()
        series = daily.read_upload(file)
        origin, title = series.index[-1], file.name
except (ValueError, OSError) as error:
    st.error(f'The readings could not be loaded. {error}')
    st.stop()

ahead, peak = daily.outcome(series, origin)
result = daily.predict(series[:origin], networks, hidden)
if result is None:
    ui.sky(30, 'No decision without readings', f'{ui.escape(title)} sent nothing in the 24 hours before {local(origin).day} {local(origin):%B %Y, %H:%M}.<br>Choose another evening or station.')
    st.stop()
main = result['main']
score, alarm = result['scores'][main], result['warn'][main]
ui.sky(result['scores']['Mean rule'], 'Smog warning for the next 24 hours' if alarm else 'No smog warning for the next 24 hours',
       f'{ui.escape(title)}, {local(origin):%A} {local(origin).day} {local(origin):%B %Y at %H:%M}<br>{main} score {score:.2f}. It warns from {daily.CUT[main]:.2f}.')
ui.facts([('mean of the last 24 h, µg/m³', f"{result['scores']['Mean rule']:.0f}"), ('highest in the last 24 h, µg/m³', f"{result['highest']:.0f}"),
          ('last reading', 'on time' if result['age'] == 0 else f"{result['age']} h ago"), ('hours missing out of 72', result['missing'])])
if local(origin).hour != 18:
    st.info('We tested decisions at 18:00 Pakistan time. Treat other hours with care.')
if not READY:
    st.caption('The LSTM weights are private and not installed, so this page uses our published logistic regression.')

if reveal:
    name = daily.verdict(alarm, peak)
    if peak is None:
        ui.outcome('<b>This evening can\'t be scored.</b> Fewer than 18 of the next 24 hours were recorded.', ui.PALE)
    else:
        text = {'Caught': 'Smog caught.', 'False alarm': 'False alarm.', 'Missed': 'Smog missed.', 'Clear day': 'Correct, no smog.'}[name]
        ui.outcome(f'<b>{text}</b> The highest reading in the next 24 hours was {peak:.0f} µg/m³. The limit is 270.', STYLE[name][0])

left, right = st.columns([2.3, 1], gap='large')
with left:
    st.subheader('Three days before the decision')
    history, now = result['history'], wall(origin)
    fig = go.Figure()
    fig.add_vrect(x0=now, x1=now + pd.Timedelta(hours=24), fillcolor='#e3e9ee', line_width=0, layer='below')
    fig.add_scatter(x=wall(history.index), y=history, mode='lines', name='Seen by the model', line=dict(color=ui.BLUE, width=3), hovertemplate='%{y:.0f} µg/m³')
    if reveal:
        fig.add_scatter(x=wall(ahead.index), y=ahead, mode='lines', name='What happened', line=dict(color=ui.BRICK, width=3), hovertemplate='%{y:.0f} µg/m³')
    else:
        fig.add_annotation(x=now + pd.Timedelta(hours=12), y=.5, yref='paper', text='Next 24 h', showarrow=False, font=dict(color=ui.MUTED, size=16))
    fig.add_hline(y=daily.LIMIT, line_dash='dot', line_width=2, line_color=ui.INK, annotation_text='Limit 270', annotation_position='top right')
    high = max(300, history.max(), ahead.max() if reveal and ahead.notna().any() else 0)
    fig.update_yaxes(title='PM2.5 (µg/m³)', range=[0, 1.08 * high])
    fig.update_xaxes(range=[now - pd.Timedelta(hours=72), now + pd.Timedelta(hours=24)], showgrid=False)
    fig.update_layout(hovermode='x unified')
    ui.show(fig, 360)
with right:
    st.subheader('What each method says')
    for method, value in result['scores'].items():
        ui.gauge(ui.NAMES[method], value, daily.CUT[method], 300 if method == 'Mean rule' else 1, ' µg/m³' if method == 'Mean rule' else '')
    st.caption('The dark mark is the cutoff. We fixed all cutoffs before the final test.')

if source == 'Final test year':
    st.subheader('The whole test season')
    s = season()
    counts = s.Outcome.value_counts()
    st.write(f"Click an evening to open it. The LSTM caught {counts['Caught']} smog days, missed {counts['Missed']} and raised {counts['False alarm']} false alarms.")
    dates = pd.to_datetime(s.Evening)
    week = (dates - pd.to_timedelta(dates.dt.dayofweek, 'D'))
    fig = go.Figure()
    for name, (color, symbol) in STYLE.items():
        k = s.Outcome == name
        note = ['Not scored' if name == 'Not scored' else f'{name}, highest {p:.0f} µg/m³' for p in s.Peak[k]]
        fig.add_scatter(x=week[k], y=dates[k].dt.dayofweek, mode='markers', name=name, marker=dict(color=color, symbol=symbol, size=15), customdata=[[str(d), n] for d, n in zip(s.Evening[k], note)],
                        hovertemplate='%{customdata[0]}<br>%{customdata[1]}<extra></extra>', selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    here = pd.Timestamp(day)
    fig.add_scatter(x=[here - pd.Timedelta(days=here.dayofweek)], y=[here.dayofweek], mode='markers', showlegend=False, hoverinfo='skip',
                    marker=dict(symbol='square-open', size=21, color=ui.INK, line_width=2.5))
    fig.update_yaxes(tickvals=[0, 2, 4, 6], ticktext=['Mon', 'Wed', 'Fri', 'Sun'], range=[6.7, -.7], showgrid=False)
    fig.update_xaxes(showgrid=False, dtick='M1', tickformat='%b %Y')
    ui.show(fig, 270, key='calendar', on_select=picked, selection_mode='points')
    st.download_button('Download the season as CSV', s.to_csv(index=False), 'smogsense_test_season.csv', 'text/csv', icon=':material/download:')
st.caption('Research prototype, not a public health service. On the final test about four of five warnings were correct. The model can miss sudden spikes.')
