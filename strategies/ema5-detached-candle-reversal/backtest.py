"""5-EMA alert candle — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Bars  : SHORT_TF (5) and LONG_TF (15) minute bars of NIFTY_F1 anchored at 09:15; EMA(EMA_LEN 5)
            of each timeframe's closes, continuous across sessions.
    Short : a completed 5-min bar whose low is above its EMA is the alert (a newer qualifying bar
            replaces it). Sell at the first trade below the alert low; stop = alert high; target =
            entry − RR (2) × (stop − entry).
    Long  : a completed 15-min bar whose high is below its EMA; buy at the first trade above the
            alert high; stop = alert low; target = entry + RR × (entry − stop).
    Limits: one trade at a time, triggers SIGNAL_FROM..SIGNAL_TO (09:20-15:00), square off at
            EXIT_TIME (15:20). Alerts don't carry over sessions; an entry clears both alerts.

Fills on 1-min bars: entry at the alert level (or the bar's open if it opened through it); stop and
target likewise, a bar touching both is a stop, and the entry bar itself is checked for the stop.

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
    name: str = 'five_ema_alert_candle_power_of_stocks'
    ema_len: int = int(os.environ.get('EMA_LEN', 5))
    short_tf: int = int(os.environ.get('SHORT_TF', 5))
    long_tf: int = int(os.environ.get('LONG_TF', 15))
    rr: float = float(os.environ.get('RR', 2.0))
    signal_from: str = os.environ.get('SIGNAL_FROM', '09:20')
    signal_to: str = os.environ.get('SIGNAL_TO', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:20')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def alerts(m1, tf, n, short):
    b = fc.session_bars(m1, tf)
    e = ta.ema(b.Close, n)
    q = (b.Low > e) if short else (b.High < e)
    b = b[q]
    return {d: list(zip(g.close_ts, g.High, g.Low)) for d, g in b.groupby(b.index.date)}


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=10)) & (m1.index.date <= end)]
    sa, la = alerts(m1, cfg.short_tf, cfg.ema_len, True), alerts(m1, cfg.long_tf, cfg.ema_len, False)
    t_from, t_to, t_x = (datetime.time.fromisoformat(x) for x in (cfg.signal_from, cfg.signal_to, cfg.exit_time))
    trades = []
    for d, g in m1[m1.index.date >= start].groupby(m1[m1.index.date >= start].index.date):
        S, L = sa.get(d, []), la.get(d, [])
        si = li = 0
        s_al = l_al = None
        cleared_at = None
        pos = None
        qty = fc.lot(d, cfg.lot_mode)
        for ts, o, h, lo, c in zip(g.index, g.Open, g.High, g.Low, g.Close):
            while si < len(S) and S[si][0] <= ts:
                if cleared_at is None or S[si][0] > cleared_at:
                    s_al = S[si]
                si += 1
            while li < len(L) and L[li][0] <= ts:
                if cleared_at is None or L[li][0] > cleared_at:
                    l_al = L[li]
                li += 1
            if pos:
                side, et, ep, stop, tgt = pos
                if ts.time() >= t_x:
                    trades.append(fc.trade_row(CHARGES, et, ts, side, ep, o, f'time {cfg.exit_time}', qty)); pos = None; continue
                hit_s = h >= stop if side < 0 else lo <= stop
                hit_t = lo <= tgt if side < 0 else h >= tgt
                if hit_s:
                    trades.append(fc.trade_row(CHARGES, et, ts, side, ep, max(stop, o) if side < 0 else min(stop, o), 'stop (alert candle)', qty)); pos = None
                elif hit_t:
                    trades.append(fc.trade_row(CHARGES, et, ts, side, ep, min(tgt, o) if side < 0 else max(tgt, o), f'target 1:{cfg.rr:g}', qty)); pos = None
                continue
            if not t_from <= ts.time() <= t_to:
                continue
            for side, al in ((-1, s_al), (1, l_al)):
                if al is None:
                    continue
                _, ah, alo = al
                if side < 0 and lo < alo:
                    ep = min(alo, o); stop = ah; tgt = ep - cfg.rr * (stop - ep)
                elif side > 0 and h > ah:
                    ep = max(ah, o); stop = alo; tgt = ep + cfg.rr * (ep - stop)
                else:
                    continue
                pos = (side, ts, ep, stop, tgt)
                s_al = l_al = None
                cleared_at = ts
                if (h >= stop) if side < 0 else (lo <= stop):          # the entry bar itself reaches the stop
                    trades.append(fc.trade_row(CHARGES, ts, ts, side, ep, stop, 'stop (alert candle)', qty)); pos = None
                break
        if pos:
            side, et, ep, _, _ = pos
            trades.append(fc.trade_row(CHARGES, et, g.index[-1], side, ep, float(g.Close.iloc[-1]), f'time {cfg.exit_time}', qty))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
