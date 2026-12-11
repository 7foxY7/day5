"""Почасовой ряд UCI и окна без использования будущего."""
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = 'https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip'
SOURCE = 'https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption'


def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def prepare_series(archive=None):
    """Сохранить среднюю мощность за час, если измерено хотя бы 54 минуты."""
    archive = Path(archive or 'data/household.zip')
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        frame = pd.read_csv(z.open('household_power_consumption.txt'), sep=';',
                            usecols=['Date', 'Time', 'Global_active_power'], na_values=['?'])
    frame['timestamp'] = pd.to_datetime(frame.Date + ' ' + frame.Time,
                                         format='%d/%m/%Y %H:%M:%S')
    frame = frame[(frame.timestamp >= '2008-01-01') & (frame.timestamp < '2008-07-01')]
    duplicates = int(frame.timestamp.duplicated().sum())
    power = frame.groupby('timestamp').Global_active_power.mean().sort_index()
    hourly = power.resample('h').agg(['mean', 'count'])
    series = hourly['mean'].where(hourly['count'] >= 54).rename('value')
    out = series.to_frame().assign(valid_minutes=hourly['count'])
    out.to_csv('series.csv', index_label='timestamp', float_format='%.10f')
    save_json('results/data_quality.json', {
        'source': SOURCE, 'download_url': URL,
        'citation': 'Hebrail, G. & Berard, A. (2006). Individual Household Electric Power Consumption. UCI. DOI: 10.24432/C58K54.',
        'license': 'CC BY 4.0', 'license_url': 'https://creativecommons.org/licenses/by/4.0/',
        'raw_archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
        'series_sha256': hashlib.sha256(Path('series.csv').read_bytes()).hexdigest(),
        'raw_selected_rows': len(frame), 'duplicate_minutes': duplicates,
        'missing_minute_values': int(frame.Global_active_power.isna().sum()),
        'hourly_rows': len(out), 'hours_below_54_valid_minutes': int(series.isna().sum()),
        'start': str(out.index[0]), 'end': str(out.index[-1]),
        'frequency': '1 hour', 'units': 'kW (hourly mean active power)',
        'timezone': 'Not specified in source; naive source clock retained. No UTC/DST conversion assumed.',
        'aggregation': 'Mean of available minutes, at least 54/60 required; duplicate minutes averaged.',
    })


def load_series(path='series.csv'):
    frame = pd.read_csv(path, parse_dates=['timestamp']).set_index('timestamp')
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError('Timestamps must be unique and sorted')
    if not (frame.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError('Do not compress time gaps: retain the hourly grid')
    observed = frame.value.notna().to_numpy()
    # Только прошлые значения; восстановленные точки не используются как targets.
    values = frame.value.ffill(limit=3).to_numpy(dtype=np.float32)
    return frame, values, observed


def train_scaler(values, observed, train_end):
    train = values[:train_end][observed[:train_end]]
    if not len(train) or not np.isfinite(train).all():
        raise ValueError('No valid train values')
    mean, std = float(train.mean()), float(train.std())
    return mean, std if std > 0 else 1.0


def robust_bounds(values):
    median = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - median)))
    if scale == 0:
        scale = float(np.subtract(*np.quantile(values, [0.75, 0.25])) / 1.349)
    if scale == 0:
        raise ValueError('Constant training signal has no robust anomaly scale')
    return median, scale


def target_ids(values, observed, start, end, common_lookback=168):
    return np.array([t for t in range(max(start, common_lookback), end)
                     if observed[t] and np.isfinite(values[t-common_lookback:t+1]).all()], dtype=int)


def make_windows(scaled, ids, lookback, labels=None):
    if not len(ids) or min(ids) < lookback:
        raise ValueError('Empty split or insufficient history')
    x = np.stack([scaled[t-lookback:t] for t in ids]).astype(np.float32)[..., None]
    y = (scaled if labels is None else labels)[ids].astype(np.float32).reshape(-1, 1)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Non-finite window')
    return x, y


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive')
    prepare_series(parser.parse_args().archive)
