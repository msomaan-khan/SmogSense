"""Final scores. Every number is read from the result files of Notebooks 14, 16 and 17."""
from pathlib import Path
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from ui import AMBER, BLUE, BRICK, NAMES, PALE, show

RESULTS = Path(__file__).resolve().parents[2] / 'results'
GRAY = '#8494a1'
read = lambda name: pd.read_csv(RESULTS / name)
SCORES = dict(percent=['Precision', 'Recall'], decimals={'F1': 3, 'AP': 3, 'MAE': 1})

daily = read('17/daily_test.csv').set_index('Model')
primary = json.loads((RESULTS / '17' / 'primary_result.json').read_text())
st.title('How well does it warn?')
st.markdown('<p class="lead">Every evening at 18:00 we ask whether any of the next 24 hours will reach 270 µg/m³. These scores come from a year that stayed closed until every model and cutoff was fixed.</p>', unsafe_allow_html=True)
method = st.pills('Method', list(daily.index), default=primary['main'], format_func=NAMES.get) or primary['main']
m = daily.loc[method]
clear = int(m.Days - m.TP - m.FP - m.FN)
left, right = st.columns([1, 1.25], gap='large')
with left:
    st.header(f'{int(m.TP)} of {int(m.Smog_days)} smog days caught, with {int(m.FP)} false alarms')
    ui.facts([('precision', f'{m.Precision:.1%}'), ('recall', f'{m.Recall:.1%}'), ('F1', f'{m.F1:.3f}'), ('avg. precision', 'none' if pd.isna(m.AP) else f'{m.AP:.3f}')])
    st.write('Precision is the share of warnings that were right. Recall is the share of smog days that got a warning. F1 combines the two.')
with right:
    squares = lambda n, color: f'<i style="background:{color}"></i>' * n
    st.markdown(f'<b>{int(m.Smog_days)} smog days</b><div class="days">{squares(int(m.TP), BLUE)}{squares(int(m.FN), BRICK)}</div>'
                f'<div class="key">Blue: caught ({int(m.TP)}). Red: missed ({int(m.FN)}).</div>'
                f'<b>{int(m.Days - m.Smog_days)} days without smog</b><div class="days">{squares(int(m.FP), AMBER)}{squares(clear, PALE)}</div>'
                f'<div class="key">Amber: false alarm ({int(m.FP)}). Grey: correctly quiet ({clear}).</div>', unsafe_allow_html=True)

tabs = st.tabs(['All methods', 'Other stations', 'Hourly forecast', 'Ablations', 'Sensor outages', 'What we fixed'])

with tabs[0]:
    t = daily.reset_index()[['Model', 'Precision', 'Recall', 'F1', 'AP', 'TP', 'FP', 'FN']]
    t.Model = t.Model.map(NAMES)
    ui.table(t.rename(columns={'Model': 'Method', 'TP': 'Caught', 'FP': 'False alarms', 'FN': 'Missed'}), highlight=NAMES[method], **SCORES)
    st.write(f"The LSTM is our main model. On this station it is level with the 24-hour mean rule: the F1 difference is {primary['difference']:.3f}, "
             f"with a 95% interval from {primary['low']:.3f} to {primary['high']:.3f}.".replace('-0.', '−0.'))
    left, right = st.columns(2, gap='large')
    with left:
        st.subheader('F1 with 95% intervals')
        i = read('17/daily_intervals.csv').query("Measure == 'F1'").set_index('Model')
        order = list(daily.index)[::-1]
        fig = go.Figure(go.Scatter(
            x=daily.F1[order], y=[NAMES[m] for m in order], mode='markers', marker=dict(size=14, color=[BLUE if m == method else GRAY for m in order]),
            error_x=dict(array=i.High[order] - daily.F1[order], arrayminus=daily.F1[order] - i.Low[order], color=GRAY, thickness=2.5, width=0),
            hovertemplate='%{y}<br>F1 %{x:.3f}<extra></extra>'))
        fig.update_xaxes(range=[.6, 1])
        show(fig, legend=False)
    with right:
        st.subheader(f'{NAMES[method]}, month by month')
        g = read('17/daily_by_month.csv').query('Model == @method')
        fig = go.Figure()
        for column, label, color in [('TP', 'Caught', BLUE), ('FN', 'Missed', BRICK), ('FP', 'False alarm', AMBER)]:
            fig.add_bar(x=pd.to_datetime(g.Month).dt.strftime('%b %y'), y=g[column], name=label, marker_color=color)
        fig.update_layout(barmode='group', bargap=.3, barcornerradius=3)
        fig.update_yaxes(title='Days')
        fig.update_xaxes(showgrid=False)
        show(fig)

with tabs[1]:
    st.subheader('The same model on twelve stations it never saw')
    st.write('We trained on one station that stopped reporting in March 2025. These stations cover November 2025 to November 2026. '
             'We had looked at that period before, so this is a transfer check and not an independent test.')
    v = read('17/v2_transfer.csv').query("Group == 'All stations'").copy()
    d = read('17/v2_transfer_differences.csv').query("Group == 'All stations' and Reference == 'Mean rule'").iloc[0]
    left, right = st.columns([1, 1.1])
    with left:
        v.Model = v.Model.map(NAMES)
        ui.table(v[['Model', 'Precision', 'Recall', 'F1']].rename(columns={'Model': 'Method'}), highlight='LSTM', **SCORES)
        st.write(f'Here the LSTM beats the 24-hour mean rule by {d.F1_difference:.3f} in F1 (95% interval {d.Low:.3f} to {d.High:.3f}).')
    with right:
        s = read('17/v2_transfer_stations.csv')
        s = s.pivot(index='Station', columns='Model', values='F1').sort_values('LSTM')
        fig = go.Figure()
        fig.add_scatter(x=s['Mean rule'], y=s.index, mode='markers', name='24-hour mean', marker=dict(size=11, color=GRAY))
        fig.add_scatter(x=s.LSTM, y=s.index, mode='markers', name='LSTM', marker=dict(size=11, color=BLUE))
        fig.update_xaxes(title='F1 by station')
        show(fig, 430)

with tabs[2]:
    st.subheader('PM2.5 at 6, 12 and 24 hours')
    h = read('17/hourly_test.csv').set_index('Model')
    keep = ['Persistence', 'Same hour yesterday', 'XGBoost', 'XGBoost + weather', 'LSTM', 'Transformer', 'Ensemble', 'Quantile warning'][::-1]
    left, right = st.columns([1.1, 1])
    with left:
        fig = go.Figure()
        fig.add_scatter(x=h.Validation_MAE[keep], y=keep, mode='markers', name='Validation', marker=dict(size=11, color='white', line=dict(color=GRAY, width=2)))
        fig.add_scatter(x=h.Test_MAE[keep], y=keep, mode='markers', name='Final V1 test', marker=dict(size=12, color=BLUE))
        fig.update_xaxes(title='Mean absolute error (µg/m³). Lower is better')
        show(fig, 380)
    with right:
        t = h.loc[keep[::-1], ['Test_MAE', 'Test_Precision', 'Test_Recall', 'Test_F1']].reset_index()
        t.columns = ['Model', 'MAE', 'Precision', 'Recall', 'F1']
        ui.table(t, **SCORES)
        st.caption(f"Averages over three horizons. The quantile model's P10 to P90 range covered {h.Test_Coverage['Quantile warning']:.1f}% of readings. The target was 80%.")
    b = read('14/v2_baselines.csv').set_index('Method')
    st.write(f"On ten V2 stations the PatchTST ensemble reached an MAE of **{b.MAE['SmogSense']:.1f}**, against {b.MAE['Same hour yesterday']:.1f} for the same hour yesterday.")

with tabs[3]:
    st.subheader('What happens when we remove a part?')
    a = read('17/hourly_ablations.csv').query("Period == 'Test'").iloc[::-1]
    y = [f'{r.Ablation} ({r.Model})' for r in a.itertuples()]
    fig = go.Figure(go.Scatter(x=a.Difference, y=y, mode='markers', marker=dict(size=13, color=BLUE),
                               error_x=dict(array=a.High - a.Difference, arrayminus=a.Difference - a.Low, color=BLUE, thickness=2, width=0),
                               hovertemplate='%{y}<br>%{x:+.2f} µg/m³<extra></extra>'))
    fig.add_vline(x=0, line_color=ui.INK, line_width=1.5)
    fig.update_xaxes(title='Change in MAE (µg/m³). Right of zero means the part helped')
    show(fig, 340, legend=False)
    st.write('Missing-reading flags helped. Archived weather helped XGBoost slightly and hurt the Transformer. The robust loss made no clear difference.')
    g = read('16/training_against_new.csv').groupby('Model')[['Training_days', 'New_season']].mean()
    st.write(f"Weather made the daily Transformer overfit. Its average precision was {g.Training_days['Full']:.2f} on training days and "
             f"{g.New_season['Full']:.2f} on new seasons. Without weather the values were {g.Training_days['No weather']:.2f} and {g.New_season['No weather']:.2f}.")

with tabs[4]:
    st.subheader('When the sensor goes silent before the decision')
    left, right = st.columns(2)
    with left:
        st.write('**Daily warning, F1**')
        o = read('17/daily_outage.csv').pivot(index='Hidden_hours', columns='Model', values='F1')
        fig = go.Figure()
        for name, color in [('Mean rule', GRAY), ('Transformer', AMBER), ('LSTM', BLUE)]:
            fig.add_scatter(x=o.index, y=o[name], mode='lines+markers', name=NAMES[name], line=dict(color=color, width=3), marker=dict(size=9))
        fig.update_xaxes(title='Hours hidden before 18:00', tickvals=list(o.index))
        fig.update_yaxes(range=[.7, .9])
        show(fig)
    with right:
        st.write('**Hourly forecast error with and without flags (µg/m³)**')
        f = read('17/hourly_flags_outage.csv')
        fig = go.Figure()
        fig.add_scatter(x=f.Hidden_hours, y=f.MAE_changed, mode='lines+markers', name='Without flags', line=dict(color=AMBER, width=3), marker=dict(size=9))
        fig.add_scatter(x=f.Hidden_hours, y=f.MAE_reference, mode='lines+markers', name='With flags', line=dict(color=BLUE, width=3), marker=dict(size=9))
        fig.update_xaxes(title='Hours hidden before the forecast', tickvals=list(f.Hidden_hours))
        show(fig)

with tabs[5]:
    st.subheader('Why our first warnings failed')
    w = read('14/v2_warning_rules.csv').iloc[[0, 1, 3]][['Rule', 'FP', 'Precision', 'Recall', 'F1']]
    ui.table(w.rename(columns={'FP': 'False alarms'}), **SCORES)
    st.write('Same 33,533 hourly forecasts in every row. The first system used the wrong output for warnings, and its cutoff came from models with other class weights. '
             'Its validation period held only three extreme readings, so the problem stayed hidden.')
    st.caption('These hourly scores answer a harder question than the daily warning. The two should not be compared.')

st.divider()
st.caption('Research prototype. It is not a public health service. Threshold: 270 µg/m³, the 90th percentile of the training data.')
st.download_button('Download the daily test scores', (RESULTS / '17' / 'daily_test.csv').read_bytes(), 'daily_test.csv', 'text/csv')
