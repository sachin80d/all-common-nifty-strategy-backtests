"""EMA(9) / VWAP cross with an EMA(21) and VWAP-slope filter — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (5) bars of NIFTY_F1 from 09:15; EMA(FAST 9), EMA(SLOW 21) across sessions; session
            VWAP read at each bar's close; VWAP slope = its change over SLOPE_BARS (3) bars in % ("flat" if
            |slope| < VWAP_FLAT_PCT 0.01 %).
    Entry : EMA9 crosses above the VWAP at a bar close (at / below it the bar before), EMA9 > EMA21, VWAP not
            flat → long at the next trade; mirror → short. Signal bars ENTRY_FROM..LAST_ENTRY (09:30-14:45);
            one trade at a time.
    Exits : stop ATR_MULT (1.5) × ATR(14) of the signal bar, target RR (2) × that (fut_common.exit_scan);
            SQUARE_OFF 15:15.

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


@dataclass
class Config:
    name: str = 'ema9_vwap_cross_ema21_slope_filter'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    fast: int = int(os.environ.get('FAST', 9))
    slow: int = int(os.environ.get('SLOW', 21))
    slope_bars: int = int(os.environ.get('SLOPE_BARS', 3))
    vwap_flat_pct: float = float(os.environ.get('VWAP_FLAT_PCT', 0.01))
    atr_period: int = int(os.environ.get('ATR_PERIOD', 14))
    atr_mult: float = float(os.environ.get('ATR_MULT', 1.5))
    rr: float = float(os.environ.get('RR', 2.0))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    square_off: str = os.environ.get('SQUARE_OFF', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=10)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    f, s = ta.ema(b.Close, cfg.fast), ta.ema(b.Close, cfg.slow)
    v = ta.vwap(m1).reindex(b.close_ts - pd.Timedelta(minutes=1)).values
    a = ta.atr(b, cfg.atr_period)
    t0, t1 = datetime.time.fromisoformat(cfg.entry_from), datetime.time.fromisoformat(cfg.last_entry)
    trades, busy = [], None
    for i in range(cfg.slope_bars, len(b)):
        ct = b.close_ts.iloc[i]
        if ct.date() < start or not t0 <= ct.time() <= t1 or (busy is not None and ct < busy):
            continue
        if b.index[i].date() != b.index[i - cfg.slope_bars].date():
            continue
        slope = (v[i] - v[i - cfg.slope_bars]) / v[i - cfg.slope_bars] * 100
        if abs(slope) < cfg.vwap_flat_pct:
            continue
        up = f.iloc[i] > v[i] and f.iloc[i - 1] <= v[i - 1] and f.iloc[i] > s.iloc[i]
        dn = f.iloc[i] < v[i] and f.iloc[i - 1] >= v[i - 1] and f.iloc[i] < s.iloc[i]
        if not (up or dn):
            continue
        side = 1 if up else -1
        d = ct.date()
        g = m1[m1.index.date == d]
        ep, et = fc.price_at(g, ct)
        if ep is None:
            continue
        r = cfg.atr_mult * a.iloc[i]
        xt, xp, why = fc.exit_scan(g, et, side, ep - side * r, ep + side * cfg.rr * r, pd.Timestamp(f'{d} {cfg.square_off}'),
                                   'ATR stop', f'{cfg.rr:g}R target', f'time {cfg.square_off}')
        trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
        busy = xt
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
