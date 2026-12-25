"""One evening across the twelve stations of Dataset V2."""
from datetime import timedelta
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import daily
import ui

networks = st.cache_resource(daily.load_networks)() if daily.installed() else None


@st.cache_data(show_spinner='Reading twelve stations from the OpenAQ archive', ttl=3600)
def city(day):
    rows = []
    for sensor, found in daily.fetch_all(day).items():
        row = dict(sensor=sensor, **daily.STATIONS[sensor], state='No readings', mean=None, score=None, peak=None, outcome='Not scored')
        if found:
            series, origin = found
            result = daily.predict(series[:origin], networks)
            if result:
                warned, peak = result['warn'][result['main']], daily.outcome(series, origin)[1]
                row.update(state='Warning' if warned else 'No warning', mean=result['scores']['Mean rule'], score=result['scores'][result['main']],
                           peak=peak, outcome=daily.verdict(warned, peak))
        rows.append(row)
    return pd.DataFrame(rows)


st.title('One evening across Lahore')
st.markdown('<p class="lead">The same model at twelve public sensors. It was trained on another station and never saw these.</p>', unsafe_allow_html=True)
today = pd.Timestamp.now(daily.TZ).date()
first = pd.Timestamp('2025-11-25').date()
st.session_state.setdefault('map_day', st.session_state.get('map_kept', today - timedelta(days=5)))


def move(step):
    st.session_state.map_day = min(max(st.session_state.map_day + timedelta(days=step), first), today)


def open_station(sensor):
    st.session_state.open_station, st.session_state.archive_day = sensor, day
    st.switch_page('views/warning_view.py')


back, date, forward, switch = st.columns([1.1, 1.7, 1.1, 4], vertical_alignment='bottom')
back.button('Previous', icon=':material/chevron_left:', on_click=move, args=(-1,), width='stretch', disabled=st.session_state.map_day <= first)
day = date.date_input('Evening', min_value=first, max_value=today, key='map_day', format='DD/MM/YYYY')
forward.button('Next', icon=':material/chevron_right:', on_click=move, args=(1,), width='stretch', disabled=st.session_state.map_day >= today)
st.session_state.map_kept = day
reveal = switch.toggle('Reveal what happened next', key='reveal_map')
d = city(str(day))
if d.state.eq('No readings').all():
    st.warning('No station has readings for this evening. Choose an earlier day, and check that you are online.')
    st.stop()

n = d.state.value_counts()
ui.facts([('stations with a warning', n.get('Warning', 0)), ('stations without a warning', n.get('No warning', 0)), ('stations without readings', n.get('No readings', 0)),
          ('mean PM2.5 in the last 24 h, µg/m³', f"{d['mean'].astype(float).mean():.0f}")])
land = json.loads((ui.ASSETS / 'lahore.json').read_text())
left, right = st.columns([1.15, 1], gap='large')
with left:
    fig = go.Figure()
    for ring in land['urban']:
        fig.add_scatter(x=[p[0] for p in ring], y=[p[1] for p in ring], fill='toself', fillcolor='#e2e8ed', line_width=0, mode='lines', hoverinfo='skip', showlegend=False)
    for line in land['river']:
        fig.add_scatter(x=[p[0] for p in line], y=[p[1] for p in line], mode='lines', line=dict(color='#9cc6d8', width=7, shape='spline'), hoverinfo='skip', showlegend=False)
    for state, color, symbol in [('Warning', ui.AMBER, 'circle'), ('No warning', ui.BLUE, 'circle'), ('No readings', '#8b99a5', 'circle-open')]:
        k = d[d.state == state]
        note = [f'{s}<br>Mean {m:.0f} µg/m³, score {v:.2f}' if s != 'No readings' else s for s, m, v in zip(k.state, k['mean'].fillna(0), k.score.fillna(0))]
        fig.add_scatter(x=k.lon, y=k.lat, mode='markers', name=state, marker=dict(opacity=1, size=[14 + min(m, 400) / 14 for m in k['mean'].fillna(0).astype(float)], color=color, symbol=symbol, line=dict(color='white' if symbol == 'circle' else color, width=2)), selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
                        customdata=[[a, b, c] for a, b, c in zip(k['name'], note, k.sensor)], hovertemplate='<b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>')
    fig.add_annotation(x=74.2, y=31.545, text='Ravi', showarrow=False, font=dict(color='#4d8aa3', size=15))
    fig.update_xaxes(range=[74.19, 74.56], visible=False)
    fig.update_yaxes(range=[31.35, 31.63], visible=False, scaleanchor='x', scaleratio=1.173)
    clicked = ui.show(fig, 480, on_select='rerun', selection_mode='points').selection.points
    if clicked and clicked[0].get('customdata') and clicked[0]['customdata'][2] in set(d.sensor[d.state != 'No readings']):
        open_station(clicked[0]['customdata'][2])
    st.caption('Click a station to open it. Larger circles mean more pollution in the last 24 hours. City outline and river from Natural Earth.')
with right:
    t = d.sort_values('score', ascending=False, na_position='last')
    view = pd.DataFrame({'Station': t['name'], 'Mean': t['mean'].astype(float), 'Decision': t.state})
    if reveal:
        view = view.drop(columns='Decision').assign(**{'Highest after': t.peak.astype(float), 'Outcome': t.outcome})
    ui.table(view)
    known = [i for i in t.index if t.state[i] != 'No readings']
    pick = st.selectbox('Or choose a station', known, format_func=lambda i: t['name'][i])
    if st.button('Open this station', type='primary'):
        open_station(t.sensor[pick])
st.caption('Research prototype, not a public health service.')
