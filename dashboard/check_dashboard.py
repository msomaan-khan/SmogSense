"""Open every page and check the daily warning. Private parts run when installed."""
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import daily

HERE = Path(__file__).parent
app = AppTest.from_file(str(HERE / 'app.py'), default_timeout=90).run()
clean = lambda: not app.exception and not app.error
assert clean() and [m.value for m in app.metric[:3]] == ['79.6%', '88.7%', '0.839']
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
    assert clean() and len(app.metric) == 4
print('Results and hourly pages open.')

hours = pd.date_range('2026-01-01 18:00', periods=96, freq='h', tz=daily.TZ)
clean_air, smog = (pd.Series(level + (hours.hour % 12), hours, dtype=float) for level in (30, 330))
assert not daily.predict(clean_air)['warn']['Logistic regression'] and daily.predict(smog)['warn']['Logistic regression']
assert daily.predict(pd.Series(float('nan'), hours)) is None
print('Daily warning reacts to clean air, smog and a silent sensor.')
if daily.installed():
    app.switch_page('views/warning_view.py').run()
    assert clean() and app.sidebar.radio[0].value == 'Final test replay'
    app.sidebar.toggle[0].set_value(True).run()
    assert clean() and 'Correct warning' in app.success[0].value
    networks = daily.load_networks()
    assert daily.predict(smog, networks)['warn']['LSTM'] and not daily.predict(clean_air, networks)['warn']['LSTM']
    print('LSTM weights verified and the test replay works.')
print('Dashboard checks passed.')
