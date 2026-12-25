"""The system explained for a visitor who has not read the report."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import daily
import ui

st.title('How it works')
st.markdown('<p class="lead">At 18:00 the system reads three days of one sensor and decides whether to warn for the next day.</p>', unsafe_allow_html=True)
st.markdown(f'''<ol class="steps"><li><b>Read 72 hours</b>Hourly PM2.5 from one sensor. A value that repeats for 24 hours or more counts as a broken sensor.</li>
<li><b>Mark the gaps</b>A missing hour gets the training mean and a flag, so the model knows that it is not a real reading.</li>
<li><b>Run the LSTM</b>Two layers with 64 units read the hours in order. Three networks vote through their average score.</li>
<li><b>Decide</b>A score of {daily.CUT["LSTM"]:.2f} or more gives a warning. We fixed this cutoff on earlier smog seasons.</li></ol>''', unsafe_allow_html=True)

left, right = st.columns(2, gap='large')
with left:
    st.subheader('What the LSTM sees each hour')
    ui.table(pd.DataFrame([('PM2.5, scaled with training data', '1'), ('Missing-reading flag', '1'), ('Hour of the day, as sine and cosine', '2'), ('Day of the year, as sine and cosine', '2')], columns=['Input', 'Values']))
    st.write('Sine and cosine keep 23:00 next to 00:00 and December next to January.')
with right:
    st.subheader('Why 270 µg/m³?')
    st.write('It is the 90th percentile of the training readings, so one training hour in ten reached it. We never moved it. It is not an official health limit.')
    st.subheader('Why a daily question?')
    st.write('Our first system tried to name the exact extreme hour, and only 14.2% of its warnings were right. A school needs to know about tomorrow, which is an easier question.')

st.subheader('Training always comes before testing')
SPLITS = [('V1, one station', 'Training', '2019-05-22', '2023-06-09', '35,492 h'), ('V1, one station', 'Validation', '2023-06-09', '2024-04-21', '7,605 h'),
          ('V1, one station', 'Final test', '2024-04-21', '2025-03-04', '7,606 h'), ('V2, twelve stations', 'Training', '2025-11-18', '2026-08-03', '6,196 h each'),
          ('V2, twelve stations', 'Validation', '2026-08-03', '2026-09-28', '1,328 h each'), ('V2, twelve stations', 'Final test', '2026-09-28', '2026-11-22', '1,328 h each')]
fig = go.Figure()
for part, color in [('Training', ui.PALE), ('Validation', ui.BLUE), ('Final test', ui.AMBER)]:
    rows = [s for s in SPLITS if s[1] == part]
    fig.add_bar(y=[s[0] for s in rows], base=[s[2] for s in rows], x=[(pd.Timestamp(s[3]) - pd.Timestamp(s[2])).total_seconds() * 1000 for s in rows], orientation='h', name=part, marker_color=color, width=.5,
                customdata=[f'{pd.Timestamp(s[2]):%b %Y} to {pd.Timestamp(s[3]):%b %Y}, {s[4]}' for s in rows], hovertemplate=part + '<br>%{customdata}<extra></extra>')
fig.update_layout(barmode='overlay')
fig.update_xaxes(type='date', dtick='M12', tickformat='%Y')
fig.update_yaxes(autorange='reversed', showgrid=False)
ui.show(fig, 240)
st.markdown('V1 has 35,492 training hours, 7,605 validation hours and 7,606 test hours. The daily warning was trained on V1 only. V2 trained the first hourly system and later showed whether the daily warning works at other stations.')

left, right = st.columns(2, gap='large')
with left:
    st.subheader('How we kept the test honest')
    st.markdown('- We scored no forecast on the test year until models, cutoffs and the main comparison were published.\n- Scaling uses training readings only.\n- Inputs end at 18:00. Changing later readings does not change the decision.\n- All methods are scored on the same evenings.')
with right:
    st.subheader('What it cannot do')
    st.markdown('- It follows recent pollution and can miss a sudden spike.\n- It was trained on one station.\n- It uses no weather. Archived weather made our Transformer worse in new seasons.\n- It is not a public health service.')
