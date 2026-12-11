from io import BytesIO

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler

CAT = ['customer_state', 'purchase_weekday', 'has_interstate_seller']
NUM = ['promised_delivery_days', 'item_count', 'seller_count', 'total_item_price', 'total_freight_value']
SPLITS = ['train', 'validation', 'test']
APPROACHES = {'Regresi Logistik C': 'skor_model', 'Aturan bisnis': 'skor_aturan'}


def load_csv(content):
    frame = pd.read_csv(BytesIO(content), dtype={'order_id': str})
    required = ['order_id', 'order_purchase_timestamp', 'late_flag', 'split', *CAT, *NUM]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError('Kolom wajib belum tersedia — ' + ', '.join(missing))
    frame = frame[required].copy()
    frame['order_purchase_timestamp'] = pd.to_datetime(frame['order_purchase_timestamp'], utc=True, errors='coerce')
    frame[NUM] = frame[NUM].apply(pd.to_numeric, errors='coerce')
    if frame.isna().any().any() or not np.isfinite(frame[NUM]).all().all() or (frame[NUM] < 0).any().any():
        raise ValueError('CSV perlu berisi tanggal valid dan fitur lengkap dengan nilai numerik nonnegatif.')
    if not frame.order_id.is_unique or frame.order_id.str.strip().eq('').any() or not frame.late_flag.isin([0, 1]).all():
        raise ValueError('Gunakan ID pesanan unik dan label biner 0/1.')
    if set(frame.split) != set(SPLITS):
        raise ValueError('CSV perlu memuat split train, validation, dan test.')
    frame['hari'] = frame.order_purchase_timestamp.dt.normalize()
    ranges = frame.groupby('split').hari.agg(['min', 'max'])
    if any(ranges.loc[a, 'max'] >= ranges.loc[b, 'min'] for a, b in zip(SPLITS, SPLITS[1:])):
        raise ValueError('Rentang hari tiap split perlu kronologis tanpa tumpang tindih.')
    frame['bulan'] = frame.hari.dt.strftime('%Y-%m')
    return frame


def score(frame):
    train = frame[frame.split.eq('train')]
    if train.late_flag.nunique() < 2:
        raise ValueError('Data latih perlu berisi kedua kelas.')
    remaining = frame[frame.split.ne('train')].copy()
    x = pd.get_dummies(train[CAT + NUM], columns=CAT, dtype=int)
    future = pd.get_dummies(remaining[CAT + NUM], columns=CAT, dtype=int).reindex(columns=x.columns, fill_value=0)
    scaler = MinMaxScaler()
    x = x.astype(float)
    future = future.astype(float)
    x[NUM] = scaler.fit_transform(x[NUM])
    future[NUM] = scaler.transform(future[NUM])
    model = LogisticRegression(max_iter=1000, random_state=42).fit(x, train.late_flag)
    remaining['skor_model'] = model.predict_proba(future)[:, 1]
    remaining['skor_aturan'] = -remaining.promised_delivery_days
    return remaining


def rank(frame, score_column):
    ranked = frame.sort_values(['hari', score_column, 'order_id'], ascending=[True, False, True]).copy()
    daily = ranked.groupby('hari', sort=False)
    ranked['peringkat'] = daily.cumcount() + 1
    ranked['volume_harian'] = daily.order_id.transform('size')
    return ranked


def evaluate(ranked, quota):
    chosen = ranked.peringkat.le(ranked.volume_harian * quota // 100)
    actual = ranked.late_flag.eq(1)
    tp = int((chosen & actual).sum())
    fp = int((chosen & ~actual).sum())
    fn = int((~chosen & actual).sum())
    tn = int((~chosen & ~actual).sum())
    ratio = lambda a, b: a / b if b else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, monitored=tp+fp, recall=ratio(tp,tp+fn),
                precision=ratio(tp,tp+fp), f1=ratio(2*tp,2*tp+fp+fn), accuracy=ratio(tp+tn,len(ranked))), ranked[chosen]
