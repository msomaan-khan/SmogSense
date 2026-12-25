"""Final scores. Every number is read from the result files of Notebooks 14, 16 and 17."""
from pathlib import Path
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

RESULTS = Path(__file__).resolve().parents[2] / 'results'
TEAL, GRAY, LIGHT, ORANGE = '#007568', '#8A9AA3', '#C9D3D8', '#BB572E'
read = lambda name: pd.read_csv(RESULTS / name)
NAMES = {'Yesterday ≥ 270': 'Smog in the last 24 h', 'Mean rule': '24-hour mean', 'Logistic regression': 'Logistic regression',
         'LSTM': 'LSTM (main model)', 'Transformer': 'Transformer'}


def show(fig, height=330):
    fig.update_layout(height=height, margin=dict(t=20, l=10, r=20, b=10), plot_bgcolor='white', paper_bgcolor='rgba(0,0,0,0)',
                      legend=dict(orientation='h', y=1.12, x=0), hoverlabel=dict(bgcolor='white'))
    fig.update_xaxes(gridcolor='#E6ECEC', zeroline=False)
    fig.update_yaxes(gridcolor='#E6ECEC', zeroline=False)
    st.plotly_chart(fig, config={'displayModeBar': False})


def percent_table(frame, columns):
    frame = frame.assign(**{c: 100 * frame[c] for c in columns})
    st.dataframe(frame, hide_index=True, column_config={c: st.column_config.NumberColumn(format='%.1f%%') for c in columns}
                 | {c: st.column_config.NumberColumn(format='%.3f') for c in ['F1', 'AP'] if c in frame})


st.title('Final results')
st.caption('Every evening at 18:00 the system answers one question. Will at least one of the next 24 hours reach 270 µg/m³?')
daily = read('17/daily_test.csv').set_index('Model')
primary = json.loads((RESULTS / '17' / 'primary_result.json').read_text())
main = daily.loc[primary['main']]
for col, (label, value, note) in zip(st.columns(4), [
        ('Precision', f'{main.Precision:.1%}', f'{int(main.FP)} false alarms'),
        ('Recall', f'{main.Recall:.1%}', f'{int(main.TP)} of {int(main.Smog_days)} smog days caught'),
        ('F1 score', f'{main.F1:.3f}', f"24-hour mean rule: {primary['F1_reference']:.3f}"),
        ('Average precision', f'{main.AP:.3f}', f'{int(main.Days)} scored evenings')]):
    with col.container(border=True):
        st.metric(label, value)
        st.caption(note)
st.caption('LSTM on the final V1 test. The scored evenings run from July 2024 to February 2025. Models and cutoffs were fixed and published before the test was opened.')

tabs = st.tabs(['Daily warning', 'Other stations', 'Hourly forecast', 'Ablations', 'Sensor outages', 'What we fixed'])

with tabs[0]:
    st.subheader('All methods on the same evenings')
    t = daily.reset_index()[['Model', 'Precision', 'Recall', 'F1', 'AP', 'TP', 'FP', 'FN']]
    t.Model = t.Model.map(NAMES)
    percent_table(t.rename(columns={'Model': 'Method', 'TP': 'Caught', 'FP': 'False alarms', 'FN': 'Missed'}), ['Precision', 'Recall'])
    st.info(f"The LSTM and the 24-hour mean rule are level here. Their F1 difference is {primary['difference']:.3f}, "
            f"with a 95% interval from {primary['low']:.3f} to {primary['high']:.3f}.")
    left, right = st.columns(2)
    with left:
        st.subheader('F1 with 95% intervals')
        i = read('17/daily_intervals.csv').query("Measure == 'F1'").set_index('Model')
        order = list(daily.index)[::-1]
        fig = go.Figure(go.Scatter(
            x=daily.F1[order], y=[NAMES[m] for m in order], mode='markers+text', text=[f'{v:.2f}' for v in daily.F1[order]],
            textposition='top center', marker=dict(size=13, color=[TEAL if m == primary['main'] else GRAY for m in order]),
            error_x=dict(array=i.High[order] - daily.F1[order], arrayminus=daily.F1[order] - i.Low[order], color=GRAY, thickness=2, width=0),
            hovertemplate='%{y}<br>F1 %{x:.3f}<extra></extra>'))
        fig.update_xaxes(range=[.6, 1], title='F1')
        show(fig)
    with right:
        st.subheader('Month by month')
        m = read('17/daily_by_month.csv').query('Model == @primary["main"]')
        fig = go.Figure()
        for column, label, color in [('TP', 'Caught', TEAL), ('FN', 'Missed', ORANGE), ('FP', 'False alarm', LIGHT)]:
            fig.add_bar(x=pd.to_datetime(m.Month).dt.strftime('%b'), y=m[column], name=label, marker_color=color)
        fig.update_layout(barmode='group', bargap=.3)
        fig.update_xaxes(title='July 2024 to February 2025')
        fig.update_yaxes(title='Days')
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
        percent_table(v[['Model', 'Precision', 'Recall', 'F1']].rename(columns={'Model': 'Method'}), ['Precision', 'Recall'])
        st.success(f'Here the LSTM beats the 24-hour mean rule by {d.F1_difference:.3f} in F1 (95% interval {d.Low:.3f} to {d.High:.3f}).')
    with right:
        s = read('17/v2_transfer_stations.csv')
        s = s.pivot(index='Station', columns='Model', values='F1').sort_values('LSTM')
        fig = go.Figure()
        fig.add_scatter(x=s['Mean rule'], y=s.index, mode='markers', name='24-hour mean', marker=dict(size=11, color=GRAY))
        fig.add_scatter(x=s.LSTM, y=s.index, mode='markers', name='LSTM', marker=dict(size=11, color=TEAL))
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
        fig.add_scatter(x=h.Test_MAE[keep], y=keep, mode='markers', name='Final V1 test', marker=dict(size=12, color=TEAL))
        fig.update_xaxes(title='Mean absolute error (µg/m³). Lower is better')
        show(fig, 380)
    with right:
        t = h.loc[keep[::-1], ['Test_MAE', 'Test_Precision', 'Test_Recall', 'Test_F1']].reset_index()
        t.columns = ['Model', 'MAE', 'Precision', 'Recall', 'F1']
        t.MAE = t.MAE.round(1)
        percent_table(t, ['Precision', 'Recall'])
        st.caption(f"Averages over three horizons. The quantile model's P10 to P90 range covered {h.Test_Coverage['Quantile warning']:.1f}% of readings. The target was 80%.")
    b = read('14/v2_baselines.csv').set_index('Method')
    st.write(f"On ten V2 stations the PatchTST ensemble reached an MAE of **{b.MAE['SmogSense']:.1f}**, against {b.MAE['Same hour yesterday']:.1f} for the same hour yesterday.")

with tabs[3]:
    st.subheader('What happens when we remove a part?')
    a = read('17/hourly_ablations.csv').query("Period == 'Test'").iloc[::-1]
    y = [f'{r.Ablation} · {r.Model}' for r in a.itertuples()]
    fig = go.Figure(go.Scatter(x=a.Difference, y=y, mode='markers', marker=dict(size=13, color=TEAL),
                               error_x=dict(array=a.High - a.Difference, arrayminus=a.Difference - a.Low, color=TEAL, thickness=2, width=0),
                               hovertemplate='%{y}<br>%{x:+.2f} µg/m³<extra></extra>'))
    fig.add_vline(x=0, line_color=GRAY)
    fig.update_xaxes(title='Change in MAE (µg/m³). Right of zero means the part helped')
    show(fig, 340)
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
        for name, color in [('Mean rule', GRAY), ('Transformer', '#536DB7'), ('LSTM', TEAL)]:
            fig.add_scatter(x=o.index, y=o[name], mode='lines+markers', name=NAMES[name], line=dict(color=color, width=3), marker=dict(size=9))
        fig.update_xaxes(title='Hours hidden before 18:00', tickvals=list(o.index))
        fig.update_yaxes(range=[.7, .9])
        show(fig)
    with right:
        st.write('**Hourly forecast error with and without flags (µg/m³)**')
        f = read('17/hourly_flags_outage.csv')
        fig = go.Figure()
        fig.add_scatter(x=f.Hidden_hours, y=f.MAE_changed, mode='lines+markers', name='Without flags', line=dict(color=ORANGE, width=3), marker=dict(size=9))
        fig.add_scatter(x=f.Hidden_hours, y=f.MAE_reference, mode='lines+markers', name='With flags', line=dict(color=TEAL, width=3), marker=dict(size=9))
        fig.update_xaxes(title='Hours hidden before the forecast', tickvals=list(f.Hidden_hours))
        show(fig)

with tabs[5]:
    st.subheader('Why our first warnings failed')
    w = read('14/v2_warning_rules.csv').iloc[[0, 1, 3]][['Rule', 'FP', 'Precision', 'Recall', 'F1']]
    percent_table(w.rename(columns={'FP': 'False alarms'}), ['Precision', 'Recall'])
    st.write('Same 33,533 hourly forecasts in every row. The first system used the wrong output for warnings, and its cutoff came from models with other class weights. '
             'Its validation period held only three extreme readings, so the problem stayed hidden.')
    st.caption('These hourly scores answer a harder question than the daily warning. The two should not be compared.')

st.divider()
st.caption('Research prototype. It is not a public health service. Threshold: 270 µg/m³, the 90th percentile of the training data.')
st.download_button('Download the daily test scores', (RESULTS / '17' / 'daily_test.csv').read_bytes(), 'daily_test.csv', 'text/csv')
