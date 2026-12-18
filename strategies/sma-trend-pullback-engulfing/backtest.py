"""SMA20 / SMA200 pullback with a candle trigger (VARIANT goldmine) — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (5) bars of NIFTY_F1 from 09:15, continuous; SMA(SMA_FAST 20), SMA(SMA_SLOW 200), Wilder ATR(ATR_N 14).
    Trend : long — close > SMA200, SMA20 > SMA200 and SMA20 above its value 3 bars earlier; short the mirror (DIRECTION both).
    Pullback: the bar's range touches SMA20, or it closes within PULLBACK_ATR (0.5) × ATR of it.
    Trigger (goldmine): ≥ 2 of the 3 bars before closed lower than their previous close, and a green bar whose body engulfs
            the previous red bar's body (shorts mirror).
    Entry : the next minute's open after the trigger bar; triggers close ENTRY_FROM..ENTRY_TO (09:30-14:45); one trade at a time.
    Exits : stop at the lower low of the trigger bar and the one before (at the level or the worse open); target TARGET_ATR (2)
            × ATR; or MAX_BARS (6) bars after entry ("6-bar time exit"); EXIT_TIME 15:15.
The source skips ROLL_SKIP_SESSIONS (3) sessions after each roll (its SMA200 restarts per contract); here the bars are
NIFTY_F1's continuous series and those sessions are skipped too.

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import os
import sys
from dataclasses import dataclass

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'sma20_sma200_pullback_candle_pattern'
    direction: str = os.environ.get('DIRECTION', 'both')
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    sma_fast: int = int(os.environ.get('SMA_FAST', 20))
    sma_slow: int = int(os.environ.get('SMA_SLOW', 200))
    atr_n: int = int(os.environ.get('ATR_N', 14))
    pullback_atr: float = float(os.environ.get('PULLBACK_ATR', 0.5))
    target_atr: float = float(os.environ.get('TARGET_ATR', 2.0))
    max_bars: int = int(os.environ.get('MAX_BARS', 6))
    roll_skip_sessions: int = int(os.environ.get('ROLL_SKIP_SESSIONS', 3))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    entry_to: str = os.environ.get('ENTRY_TO', '14:45')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=20)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    f, sl, a = ta.sma(b.Close, cfg.sma_fast), ta.sma(b.Close, cfg.sma_slow), ta.atr(b, cfg.atr_n)
    days = sorted(set(m1.index.date))
    rolls = sorted(fc.f1_roll_days())
    skip = {days[days.index(r) + j] for r in rolls if r in days for j in range(1, cfg.roll_skip_sessions + 1) if days.index(r) + j < len(days)}
    t0, t1 = datetime.time.fromisoformat(cfg.entry_from), datetime.time.fromisoformat(cfg.entry_to)
    O, H, L, C = b.Open.values, b.High.values, b.Low.values, b.Close.values
    trades, busy = [], None
    for i in range(4, len(b)):
        ct = b.close_ts.iloc[i]
        d = ct.date()
        if d < start or d in skip or not t0 <= ct.time() <= t1 or (busy is not None and ct < busy):
            continue
        for side in ((1, -1) if cfg.direction == 'both' else (1,)):
            trend = (C[i] > sl.iloc[i] and f.iloc[i] > sl.iloc[i] and f.iloc[i] > f.iloc[i - 3]) if side > 0 else \
                (C[i] < sl.iloc[i] and f.iloc[i] < sl.iloc[i] and f.iloc[i] < f.iloc[i - 3])
            pull = (L[i] <= f.iloc[i] <= H[i]) or abs(C[i] - f.iloc[i]) <= cfg.pullback_atr * a.iloc[i]
            back = sum((C[j] < C[j - 1]) if side > 0 else (C[j] > C[j - 1]) for j in range(i - 3, i))
            if side > 0:
                engulf = C[i] > O[i] and C[i - 1] < O[i - 1] and C[i] >= O[i - 1] and O[i] <= C[i - 1]
            else:
                engulf = C[i] < O[i] and C[i - 1] > O[i - 1] and C[i] <= O[i - 1] and O[i] >= C[i - 1]
            if not (trend and pull and back >= 2 and engulf):
                continue
            g = m1[m1.index.date == d]
            ep, et = fc.price_at(g, ct)
            if ep is None:
                break
            stop = min(L[i], L[i - 1]) if side > 0 else max(H[i], H[i - 1])
            if (ep - stop) * side <= 0:
                break
            tgt = ep + side * cfg.target_atr * a.iloc[i]
            t_lim = min(ct + pd.Timedelta(minutes=cfg.bar_minutes * cfg.max_bars), pd.Timestamp(f'{d} {cfg.exit_time}'))
            xt, xp, why = fc.exit_scan(g, et, side, stop, tgt, t_lim, 'stop (goldmine)', f'target {cfg.target_atr:g} ATR',
                                       f'{cfg.max_bars}-bar time exit' if t_lim < pd.Timestamp(f'{d} {cfg.exit_time}') else f'time {cfg.exit_time}')
            trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
            busy = xt
            break
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
