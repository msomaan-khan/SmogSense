"""Smoke test the public results and, when installed, the private views."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

app = AppTest.from_file(str(Path(__file__).with_name('app.py')), default_timeout=60).run()
assert not app.exception and not app.error
if app.radio:
    app.toggle[0].set_value(True).run()
    assert not app.exception and not app.error
    app.radio[0].set_value('CSV forecast').run()
    assert not app.exception and not app.error
    app.radio[0].set_value('Model evaluation').run()
for split in ['Temporal', 'Spatial', 'Spatial_future']:
    app.selectbox[0].set_value(split).run()
    assert not app.exception and not app.error
    assert len(app.metric) == 4
print('Dashboard checks passed.')
