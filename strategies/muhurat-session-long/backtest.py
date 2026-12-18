"""Diwali Muhurat seasonality long — NIFTY near-month futures, once a year.

Rules (defaults in strategy.json):
    Session: the Muhurat session = the year's session whose first bar is after SESSION_AFTER (12:00) and that lasts
            under MAX_SESSION_HOURS (2.5). Its bars: the futures lake (the 1-min cache drops these evening sessions),
            else NIFTY spot + the previous session's futures basis (2025); 2023's (a Sunday) is in neither.
    Entry : VARIANT A — buy 1 at the last bar of the last regular session before it; B — at the last bar of the session
            PRE_WINDOW_DAYS (20) sessions before it; C — at the Muhurat session's first bar.
    Exit  : A and C — the Muhurat session's last bar; B — the last regular session before it. Variant A is skipped
            when its entry session is itself the futures expiry day (the source cannot carry that contract).

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import os
import sys
from dataclasses import dataclass

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc
from nsefo_lake import config  # noqa: E402                       # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'diwali_muhurat_seasonality_long'
    variant: str = os.environ.get('VARIANT', 'A')
    pre_window_days: int = int(os.environ.get('PRE_WINDOW_DAYS', 20))
    session_after: str = os.environ.get('SESSION_AFTER', '12:00')
    max_session_hours: float = float(os.environ.get('MAX_SESSION_HOURS', 2.5))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


FUT_LAKE = os.path.join(config.lake(config.FUTURES), 'NIFTY_F1', '1min')


def session_bars(d, f1, spot):
    """The session's NIFTY_F1 1-min bars in IST: the cache, else the futures lake (UTC, which keeps the evening
    Muhurat sessions the cache drops), else NIFTY spot shifted by the previous session's F1 − spot basis."""
    g = f1[f1.index.date == d]
    if len(g):
        return g, 'F1'
    path = os.path.join(FUT_LAKE, f'{d}.parquet')
    if os.path.exists(path):
        t = pd.read_parquet(path)
        t.index = pd.to_datetime(t.timestamp) + pd.Timedelta(hours=5, minutes=30)
        return t.rename(columns=str.capitalize)[['Open', 'High', 'Low', 'Close']], 'F1 lake'
    sp = spot[spot.index.date == d]
    pf, ps = f1[f1.index.date < d], spot[spot.index.date < d]
    if len(sp) and len(pf) and len(ps):
        return sp[['Open', 'High', 'Low', 'Close']] + (float(pf.Close.iloc[-1]) - float(ps.Close.iloc[-1])), 'spot + basis'
    return None, None


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    spot = fc.load_cached('NIFTY')
    spot.index = pd.to_datetime(spot.index)
    rolls = set(fc.f1_roll_days())
    days = sorted(set(f1.index.date))
    t_after = datetime.time.fromisoformat(cfg.session_after)
    trades = []
    for d in [x for x in MUHURAT if start <= x <= end]:
        g, src = session_bars(d, f1, spot)
        if g is None or not len(g) or g.index[0].time() <= t_after or len(g) >= cfg.max_session_hours * 60:   # bar count: the lake's evening bars are not contiguous
            print(f'  skipped {d}: no Muhurat session in the data'); continue
        prev = [x for x in days if x < d]
        reg = prev[-1]
        pg = f1[f1.index.date == reg]
        if cfg.variant == 'A':
            if reg in rolls:
                print(f'  skipped {d}: entry session {reg} is the futures expiry'); continue
            et, ep = pg.index[-1], float(pg.Close.iloc[-1])
            xt, xp = g.index[-1], float(g.Close.iloc[-1])
        elif cfg.variant == 'B':
            bg = f1[f1.index.date == prev[-1 - cfg.pre_window_days]]
            et, ep, xt, xp = bg.index[-1], float(bg.Close.iloc[-1]), pg.index[-1], float(pg.Close.iloc[-1])
        else:
            et, ep, xt, xp = g.index[0], float(g.Open.iloc[0]), g.index[-1], float(g.Close.iloc[-1])
        trades.append(fc.trade_row(CHARGES, et, xt, 1, ep, xp, 'Muhurat close', fc.lot(d, cfg.lot_mode), muhurat_source=src))
    return pd.DataFrame(trades)


# Muhurat trading sessions (NSE): 2021-11-04, 2022-10-24, 2023-11-12 (a Sunday), 2024-11-01, 2025-10-21.
MUHURAT = [datetime.date(2021, 11, 4), datetime.date(2022, 10, 24), datetime.date(2023, 11, 12), datetime.date(2024, 11, 1), datetime.date(2025, 10, 21)]


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
