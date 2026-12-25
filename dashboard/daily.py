"""Daily smog warning from Notebooks 16 and 17. Runs without PyTorch."""
from datetime import timedelta
from io import BytesIO
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SYSTEM = json.loads((ROOT.parent / 'results' / '16' / 'frozen_system.json').read_text(encoding='utf-8'))
STATIONS = json.loads((ROOT / 'stations.json').read_text(encoding='utf-8'))
FILES = json.loads((ROOT / 'daily_manifest.json').read_text(encoding='utf-8'))
LIMIT, TZ, HISTORY = 270., 'Asia/Karachi', 72
CUT = {name: values['cutoff'] for name, values in SYSTEM['cutoffs'].items()}
ARCHIVE = 'https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/'


def installed():
    """True when the private LSTM weights and test readings are present and unchanged."""
    for name, digest in FILES.items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            return False
    return True


def load_networks():
    return [dict(np.load(ROOT / 'weights' / f'daily_lstm_{seed}.npz')) for seed in SYSTEM['seeds']]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def lstm_score(weights, x):
    """Two-layer LSTM with a linear output, equal to the PyTorch model in evaluation mode."""
    for layer in range(2):
        wi, wh = weights[f'lstm.weight_ih_l{layer}'], weights[f'lstm.weight_hh_l{layer}']
        bias = weights[f'lstm.bias_ih_l{layer}'] + weights[f'lstm.bias_hh_l{layer}']
        h = c = np.zeros(wh.shape[1])
        out = []
        for step in x:
            i, f, g, o = np.split(wi @ step + wh @ h + bias, 4)
            c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
            h = sigmoid(o) * np.tanh(c)
            out.append(h)
        x = np.array(out)
    return float(sigmoid(weights['head.weight'] @ x[-1] + weights['head.bias'])[0])


def calendar(index):
    t = index.tz_convert(TZ)
    return np.stack([np.sin(2 * np.pi * t.hour / 24), np.cos(2 * np.pi * t.hour / 24),
                     np.sin(2 * np.pi * t.dayofyear / 365.25), np.cos(2 * np.pi * t.dayofyear / 365.25)], 1)


def remove_stuck(x):
    """Identical readings for 24 hours or more count as missing."""
    group = x.ne(x.shift()).cumsum()[x.notna()]
    length = group.map(group.value_counts())
    x = x.copy()
    x.loc[length[length >= SYSTEM['protocol']['stuck_run_hours']].index] = np.nan
    return x


def features(x):
    f = {f'lag_{k}': x.shift(k) for k in [0, 1, 2, 3, 6, 12, 18, 23]}
    for w in [3, 6, 12, 24, 48, 72]:
        r = x.rolling(w, min_periods=1)
        f[f'mean_{w}'], f[f'max_{w}'], f[f'min_{w}'] = r.mean(), r.max(), r.min()
    f['max_day_2'] = x.shift(24).rolling(24, min_periods=1).max()
    f['max_day_3'] = x.shift(48).rolling(24, min_periods=1).max()
    f['daily_change'] = f['mean_24'] - x.shift(24).rolling(24, min_periods=1).mean()
    f['missing_72'] = x.isna().rolling(72, min_periods=1).mean()
    t = pd.DataFrame(f, index=x.index)
    t[['hour_sin', 'hour_cos', 'year_sin', 'year_cos']] = calendar(x.index)
    return t[SYSTEM['logistic']['features']].iloc[-1]


def predict(series, networks=None, hidden=0):
    """Decide at the last timestamp of the series. Returns None after 24 hours without data."""
    x = remove_stuck(series).iloc[-HISTORY:].copy()
    if len(x) != HISTORY:
        raise ValueError('Provide at least 72 hours of history.')
    if hidden:
        x.iloc[-hidden:] = np.nan
    recent = x.iloc[-24:]
    if recent.notna().sum() == 0:
        return None
    s, g = SYSTEM['scaling'], SYSTEM['logistic']
    row = features(x)
    v = (row.fillna(pd.Series(g['median'], row.index)).to_numpy(float) - g['mean']) / g['scale']
    result = {'Mean rule': float(recent.mean()), 'Logistic regression': float(sigmoid(v @ np.array(g['weights']) + g['intercept']))}
    if networks:
        z = np.column_stack([((x - s['pm_mean']) / s['pm_sd']).fillna(0), x.isna(), calendar(x.index)]).astype(float)
        result['LSTM'] = float(np.mean([lstm_score(w, z) for w in networks]))
    last = x.last_valid_index()
    return dict(scores=result, warn={m: v >= CUT[m] for m, v in result.items()}, main='LSTM' if networks else 'Logistic regression',
                highest=float(recent.max()), missing=int(x.isna().sum()), history=x, last=last,
                age=int((x.index[-1] - last) / timedelta(hours=1)))


def read_upload(source):
    """A CSV with a timestamp column that includes a UTC offset and a pm25 column in µg/m³."""
    d = pd.read_csv(source, dtype=str)
    d.columns = [c.strip().lower() for c in d.columns]
    if not {'timestamp', 'pm25'} <= set(d.columns):
        raise ValueError('The file needs the columns timestamp and pm25.')
    if not d.timestamp.str.contains(r'(?:Z|[+-]\d\d:?\d\d)$', na=False).all():
        raise ValueError('Add a UTC offset to every timestamp, for example 2026-12-20T18:00:00+05:00.')
    t = pd.to_datetime(d.timestamp, utc=True)
    if t.duplicated().any() or (t != t.dt.floor('h')).any():
        raise ValueError('Use one row per whole hour.')
    y = pd.to_numeric(d.pm25, errors='coerce')
    if (d.pm25.notna() & d.pm25.str.strip().ne('') & y.isna()).any() or np.isinf(y).any() or (y < 0).any():
        raise ValueError('PM2.5 must be a number of at least 0. Leave missing hours blank.')
    y.index = pd.DatetimeIndex(t)
    y = y.sort_index()
    if len(y) < 1 or y.index[-1] - y.index[0] < timedelta(hours=HISTORY - 1):
        raise ValueError('Provide at least 72 hours of history.')
    return y.reindex(pd.date_range(y.index[0], y.index[-1], freq='h'))


def fetch(sensor, day):
    """Hourly readings from the public OpenAQ archive: three days before the decision and one day after."""
    end = pd.Timestamp(day).tz_localize(TZ) + timedelta(hours=18)
    parts = []
    for offset in range(-4, 2):
        d = pd.Timestamp(day) + timedelta(days=offset)
        location = STATIONS[sensor]['location']
        url = f'{ARCHIVE}locationid={location}/year={d.year}/month={d.month:02}/location-{location}-{d:%Y%m%d}.csv.gz'
        try:
            raw = urllib.request.urlopen(url, timeout=20).read()
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):
                continue
            raise
        parts.append(pd.read_csv(BytesIO(gzip.decompress(raw))))
    grid = pd.date_range((end - timedelta(hours=95)).tz_convert('UTC'), (end + timedelta(hours=24)).tz_convert('UTC'), freq='h')
    if not parts:
        return pd.Series(np.nan, grid), end.tz_convert('UTC')
    d = pd.concat(parts)
    d = d[(d.sensors_id == int(sensor)) & (d.parameter == 'pm25')]
    y = pd.Series(d.value.to_numpy(float), pd.to_datetime(d.datetime, utc=True)).where(lambda v: v >= 0)
    return y[~y.index.duplicated()].reindex(grid), end.tz_convert('UTC')


def outcome(series, origin):
    """What happened in the next 24 hours, when at least 18 of them were recorded."""
    ahead = series[origin + timedelta(hours=1):origin + timedelta(hours=24)]
    if ahead.notna().sum() < SYSTEM['protocol']['minimum_target_hours']:
        return ahead, None
    return ahead, float(ahead.max())


def fetch_all(day):
    """The same day for every station. A station that can't be read gives None."""
    def one(sensor):
        try:
            return fetch(sensor, day)
        except (OSError, ValueError):
            return None
    with ThreadPoolExecutor(12) as pool:
        return dict(zip(STATIONS, pool.map(one, STATIONS)))


def verdict(warned, peak):
    """Name the outcome of one decision."""
    if peak is None:
        return 'Not scored'
    return {(True, True): 'Caught', (True, False): 'False alarm', (False, True): 'Missed', (False, False): 'Clear day'}[bool(warned), peak >= LIMIT]


def season(series, networks):
    """Every evening of a record with its score and outcome. Uses the test rules of Notebook 17."""
    rows = []
    for origin in series.index[95:-24]:
        if origin.tz_convert(TZ).hour != 18:
            continue
        result, peak = predict(series[:origin], networks), outcome(series, origin)[1]
        score = result['scores'][result['main']] if result else np.nan
        rows.append(dict(Evening=origin.tz_convert(TZ).date(), Score=score, Peak=peak,
                         Outcome=verdict(result['warn'][result['main']], peak) if result else 'Not scored'))
    return pd.DataFrame(rows)


def influence(history, networks, block=6):
    """Hide six hours at a time. A positive change means those hours raised the score."""
    base = predict(history, networks)
    main = base['main']
    rows = []
    for start in range(0, HISTORY, block):
        x = history.copy()
        seen = int(x.iloc[start:start + block].notna().sum())
        x.iloc[start:start + block] = np.nan
        changed = predict(x, networks)
        rows.append(dict(Start=history.index[start], Seen=seen, Change=base['scores'][main] - changed['scores'][main] if changed and seen else 0.))
    return pd.DataFrame(rows)


def rescale(history, networks, percent):
    """Decide again with the last 24 readings changed by a percentage."""
    x = history.astype(float).copy()
    x.iloc[-24:] *= 1 + percent / 100
    return predict(x, networks)
