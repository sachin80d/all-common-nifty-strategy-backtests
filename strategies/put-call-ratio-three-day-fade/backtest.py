"""Volume PCR z-score extreme, contrarian, 3-session hold — NIFTY near-month futures, positional.

Rules (defaults in strategy.json; PCR_TYPE volume, SIGN contrarian): at each session's close, PCR = total put
traded quantity / total call traded quantity over the nearest PCR_EXPIRIES (3) NIFTY expiries that have data (the options lake stores the
nearest two, so two). z = (today's PCR − mean of the last WINDOW (250) sessions' PCR) / their st.dev. (today included). z ≥ Z_TH (1.5)
→ long, ≤ −1.5 → short (momentum flips both). Buy / sell 1 lot of NIFTY_F1 at the next session's first print; exit at the close of the
HOLD_SESSIONS (3)-th session (the entry session is 1). A signal while holding is ignored. A futures expiry inside the hold closes at its
close ('expiry') and the rest is carried in the next month from the next session's first print (fut_common.hold_rolled). The daily PCR is
cached in data_cache/nifty_volume_pcr.csv. Options data start 2021-08-02, so the 250-session window first fills in Aug 2022.
PCR_TYPE oi is not implemented.

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)

import intra_options as io                    # noqa: E402
from listed_expiries import options_lake_for_date   # noqa: E402
from nsefo_lake import options as lake_options  # noqa: E402

CACHE = os.path.join(os.path.dirname(HERE), 'data_cache', 'nifty_volume_pcr.csv')


@dataclass
class Config:
    name: str = 'pcr_volume_vs_oi_horizon_signal'
    pcr_type: str = os.environ.get('PCR_TYPE', 'volume')
    sign: str = os.environ.get('SIGN', 'contrarian')
    z_th: float = float(os.environ.get('Z_TH', 1.5))
    hold_sessions: int = int(os.environ.get('HOLD_SESSIONS', 3))
    window: int = int(os.environ.get('WINDOW', 250))
    pcr_expiries: int = int(os.environ.get('PCR_EXPIRIES', 3))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def pcr_on(d, n):
    labs = io.labels_from(d)[:n] if n else io.labels_from(d)
    _, ch = lake_options.load_day(d, user_filters=[('symbol', '>=', 'NIFTY0'), ('symbol', '<', 'NIFTYZ')])
    if ch.empty:
        return np.nan
    ch = ch[ch.symbol.str[:12].isin({io.prefix(l) for l in labs})]
    v = ch.groupby(ch.symbol.str[-2:]).Volume.sum()
    return float(v.get('PE', 0) / v.get('CE', np.nan)) if v.get('CE', 0) > 0 else np.nan


def pcr_series(cfg, until):
    s = pd.read_csv(CACHE, parse_dates=['date']).set_index('date').pcr if os.path.exists(CACHE) else pd.Series(dtype=float)
    s.index = pd.to_datetime(s.index).date
    new = {d: pcr_on(d, cfg.pcr_expiries) for d in io.sessions(datetime.date(2021, 8, 1), until) if d not in set(s.index)}
    if new:
        s = pd.concat([s, pd.Series(new)]).sort_index()
        pd.DataFrame({'date': s.index, 'pcr': s.values}).to_csv(CACHE, index=False)
    return s.dropna()


def run_period(cfg, start, end):
    assert cfg.pcr_type == 'volume'
    pcr = pcr_series(cfg, end)
    z = (pcr - pcr.rolling(cfg.window).mean()) / pcr.rolling(cfg.window).std()
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end + datetime.timedelta(days=20))]
    rolls = set(fc.f1_roll_days())
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    trades, free = [], start
    for d, v in z.items():
        if d < max(start, free) or d > end or not np.isfinite(v) or abs(v) < cfg.z_th or d not in days:
            continue
        side = 1 if v >= cfg.z_th else -1
        if cfg.sign == 'momentum':
            side = -side
        k = days.index(d)
        if k + cfg.hold_sessions >= len(days):
            break
        e, x = days[k + 1], days[k + cfg.hold_sessions]
        g = by_day[e]
        trades += fc.hold_rolled(CHARGES, by_day, days, rolls, side, g.index[0], float(g.Open.iloc[0]), x,
                                 f'held {cfg.hold_sessions} sessions', fc.lot(e, cfg.lot_mode))
        free = x + datetime.timedelta(days=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
