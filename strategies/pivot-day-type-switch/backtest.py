"""CPR day type → Stoch-RSI (sideways) or VWAP reclaim (trend) — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json; EXIT_MODE TARGET):
    Levels: previous session floor pivots and CPR; zone = [min(S1, PDL), max(R1, PDH)].
    Day type: the 5-min bar ending at DAY_TYPE_TIME (09:25) closes inside the zone → SIDEWAYS, above → TREND UP, below → DOWN.
    Sideways: Stoch-RSI(14,14,3,3) %K crosses above %D with both ≤ SRSI_OS (20) → long; below with both ≥ SRSI_OB (80) → short;
            stop = today's latest confirmed 2-bar fractal swing low (high).
    Trend : TREND UP — the previous bar closed below the session VWAP, this green bar closes above it with ≥ BODY_BEYOND_VWAP_PCT
            (40) % of its body above, RSI(14) > RSI_LONG_MIN (50), EMA5 > EMA20 and both rising → long, stop the bar's low; DOWN
            mirrors → short. Only the trend's direction.
    Entry : the next trade after the signal bar (bars closing ENTRY_FROM..before ENTRY_TO 09:30-15:00); skipped when the stop is 0
            or > MAX_STOP_PTS (30) away, or the next pivot-ladder level (S2, S1, PDL, BC, P, TC, PDH, R1, R2) less LEVEL_BUFFER (2)
            is nearer than 1R. One at a time, ≤ MAX_TRADES_PER_DAY (3).
    Exits : stop at the level; target TARGET_R (1) × risk; EXIT_TIME 15:15.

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
    name: str = 'cpr_day_type_stochrsi_vwap_reclaim'
    day_type_time: str = os.environ.get('DAY_TYPE_TIME', '09:25')
    srsi_os: float = float(os.environ.get('SRSI_OS', 20))
    srsi_ob: float = float(os.environ.get('SRSI_OB', 80))
    body_beyond_vwap_pct: float = float(os.environ.get('BODY_BEYOND_VWAP_PCT', 40))
    rsi_long_min: float = float(os.environ.get('RSI_LONG_MIN', 50))
    rsi_short_max: float = float(os.environ.get('RSI_SHORT_MAX', 50))
    max_stop_pts: float = float(os.environ.get('MAX_STOP_PTS', 30))
    level_buffer: float = float(os.environ.get('LEVEL_BUFFER', 2))
    target_r: float = float(os.environ.get('TARGET_R', 1.0))
    max_trades_per_day: int = int(os.environ.get('MAX_TRADES_PER_DAY', 3))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    entry_to: str = os.environ.get('ENTRY_TO', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def stoch_rsi(c, n=14, k=3, d=3):
    r = ta.rsi(c, n)
    s = (r - r.rolling(n).min()) / (r.rolling(n).max() - r.rolling(n).min()) * 100
    K = s.rolling(k).mean()
    return K, K.rolling(d).mean()


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=10)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, 5)
    K, D = stoch_rsi(b.Close)
    rsi, e5, e20 = ta.rsi(b.Close), ta.ema(b.Close, 5), ta.ema(b.Close, 20)
    vw = ta.vwap(m1).reindex(b.close_ts - pd.Timedelta(minutes=1)).values
    dd = ta.daily(m1)
    pv = ta.pivots(dd)
    pv.index = pv.index.date
    t0, t1 = datetime.time.fromisoformat(cfg.entry_from), datetime.time.fromisoformat(cfg.entry_to)
    trades = []
    for d, bd_idx in pd.Series(range(len(b)), index=b.index).groupby(b.index.date):
        if d < start or d not in pv.index:
            continue
        L = pv.loc[d]
        zlo, zhi = min(L.S1, L.PDL), max(L.R1, L.PDH)
        ix = list(bd_idx.values)
        dt_bar = [i for i in ix if b.close_ts.iloc[i] == pd.Timestamp(f'{d} {cfg.day_type_time}')]
        if not dt_bar:
            continue
        c0 = b.Close.iloc[dt_bar[0]]
        dtype = 0 if zlo <= c0 <= zhi else (1 if c0 > zhi else -1)
        ladder = sorted([L.S2, L.S1, L.PDL, L.BC, L.P, L.TC, L.PDH, L.R1, L.R2])
        g = m1[m1.index.date == d]
        n, busy = 0, None
        for i in ix:
            ct = b.close_ts.iloc[i]
            if n >= cfg.max_trades_per_day or not (t0 <= ct.time() < t1) or (busy is not None and ct < busy) or i < 2:
                continue
            side, stop, kind = 0, None, ''
            if dtype == 0:
                if K.iloc[i] > D.iloc[i] and K.iloc[i - 1] <= D.iloc[i - 1] and K.iloc[i] <= cfg.srsi_os and D.iloc[i] <= cfg.srsi_os:
                    side = 1
                elif K.iloc[i] < D.iloc[i] and K.iloc[i - 1] >= D.iloc[i - 1] and K.iloc[i] >= cfg.srsi_ob and D.iloc[i] >= cfg.srsi_ob:
                    side = -1
                if side:
                    fr = [j for j in ix if j <= i - 2 and j >= ix[0] + 2 and
                          ((b.Low.iloc[j] < b.Low.iloc[j - 1] and b.Low.iloc[j] < b.Low.iloc[j - 2] and b.Low.iloc[j] < b.Low.iloc[j + 1] and b.Low.iloc[j] < b.Low.iloc[j + 2])
                           if side > 0 else
                           (b.High.iloc[j] > b.High.iloc[j - 1] and b.High.iloc[j] > b.High.iloc[j - 2] and b.High.iloc[j] > b.High.iloc[j + 1] and b.High.iloc[j] > b.High.iloc[j + 2]))]
                    if not fr:
                        continue
                    stop, kind = (b.Low.iloc[fr[-1]] if side > 0 else b.High.iloc[fr[-1]]), 'srsi'
            else:
                o, c, v, vp = b.Open.iloc[i], b.Close.iloc[i], vw[i], vw[i - 1]
                body = abs(c - o) or 1e-9
                if dtype > 0 and b.Close.iloc[i - 1] < vp and c > o and c > v and (c - max(o, v)) / body * 100 >= cfg.body_beyond_vwap_pct \
                        and rsi.iloc[i] > cfg.rsi_long_min and e5.iloc[i] > e20.iloc[i] and e5.iloc[i] > e5.iloc[i - 1] and e20.iloc[i] > e20.iloc[i - 1]:
                    side, stop, kind = 1, b.Low.iloc[i], 'vwap reclaim'
                elif dtype < 0 and b.Close.iloc[i - 1] > vp and c < o and c < v and (min(o, v) - c) / body * 100 >= cfg.body_beyond_vwap_pct \
                        and rsi.iloc[i] < cfg.rsi_short_max and e5.iloc[i] < e20.iloc[i] and e5.iloc[i] < e5.iloc[i - 1] and e20.iloc[i] < e20.iloc[i - 1]:
                    side, stop, kind = -1, b.High.iloc[i], 'vwap reclaim'
            if not side:
                continue
            ep, et = fc.price_at(g, ct)
            if ep is None:
                continue
            R = (ep - stop) * side
            if R <= 0 or R > cfg.max_stop_pts:
                continue
            nxt = [x for x in ladder if (x > ep if side > 0 else x < ep)]
            if nxt:
                lvl = min(nxt) - cfg.level_buffer if side > 0 else max(nxt) + cfg.level_buffer
                if (lvl - ep) * side < R:
                    continue
            xt, xp, why = fc.exit_scan(g, et, side, stop, ep + side * cfg.target_r * R, pd.Timestamp(f'{d} {cfg.exit_time}'),
                                       f'stop ({kind})', f'target {cfg.target_r:g}R', f'time {cfg.exit_time}')
            trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
            n += 1
            busy = xt
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
