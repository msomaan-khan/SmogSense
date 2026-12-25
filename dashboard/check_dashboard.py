"""Open every page and check the daily warning. Private parts run when installed."""
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import daily

HERE = Path(__file__).parent
app = AppTest.from_file(str(HERE / 'app.py'), default_timeout=90).run()
clean = lambda: not app.exception and not app.error
page_text = lambda: ' '.join(m.value for m in app.markdown)
app.switch_page('views/results_view.py').run()
assert clean() and all(v in page_text() for v in ['79.6%', '88.7%', '0.839'])
app.pills[0].set_value('Mean rule').run()
assert clean() and '0.833' in page_text() and app.header[0].value.startswith('92 of 97')
app.switch_page('views/method_view.py').run()
assert clean() and '35,492' in page_text()
app.switch_page('views/hourly_view.py').run()
assert clean()
if app.radio:
    app.toggle[0].set_value(True).run()
    assert clean()
    app.radio[0].set_value('CSV forecast').run()
    assert clean()
    app.radio[0].set_value('Model evaluation').run()
for split in ['Temporal', 'Spatial', 'Spatial_future']:
    app.selectbox[0].set_value(split).run()
    assert clean() and 'warning precision' in page_text()
print('Results, method and hourly pages open.')

hours = pd.date_range('2026-01-01 18:00', periods=96, freq='h', tz=daily.TZ)
clean_air, smog = (pd.Series(level + (hours.hour % 12), hours, dtype=float) for level in (30, 330))
assert not daily.predict(clean_air)['warn']['Logistic regression'] and daily.predict(smog)['warn']['Logistic regression']
assert daily.predict(pd.Series(float('nan'), hours)) is None
tested = daily.influence(smog.iloc[-72:], None)
assert len(tested) == 12 and daily.rescale(smog.iloc[-72:], None, 0)['scores'] == daily.predict(smog)['scores']
print('Daily warning reacts to clean air, smog and a silent sensor.')
if daily.installed():
    app.switch_page('views/warning_view.py').run()
    assert clean() and app.sidebar.radio[0].value == 'Final test year'
    app.toggle(key='reveal').set_value(True).run()
    assert clean() and 'Smog caught.' in page_text()
    season = daily.season(daily.remove_stuck(daily.read_upload(HERE / 'data' / 'daily_test_readings.csv')), daily.load_networks())
    assert season.Outcome.value_counts().loc[['Caught', 'False alarm', 'Missed', 'Clear day']].tolist() == [86, 22, 11, 110]
    networks = daily.load_networks()
    assert daily.predict(smog, networks)['warn']['LSTM'] and not daily.predict(clean_air, networks)['warn']['LSTM']
    print('LSTM weights verified and the test replay works.')
print('Dashboard checks passed.')
