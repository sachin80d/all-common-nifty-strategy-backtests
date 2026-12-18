"""Parabolic SAR stop-and-reverse — NIFTY near-month futures, always in.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (30) bars of the rolled future, anchored at 09:15, continuous across
            sessions. Wilder's SAR, AF_START / AF_STEP / AF_MAX (0.02 / 0.02 / 0.2); the SAR
            for bar i is fixed from the bars before it (never inside the prior two bars'
            range), a resting stop order for bar i.
    Trade : long while the trend is up; the first trade through the SAR closes the position
            and opens the other side at that price (a gap through it reverses at the bar's
            first trade). The first trade opens at the start of the test in the SAR's direction.
    Roll  : on a monthly futures expiry day the position closes at ROLL_TIME (15:15) and the same
            side reopens at the next session's first trade (on the side the SAR then says).
    End   : whatever is open closes at the last bar of the window.

Execution on 1-minute bars: within a 30-minute bar, the first 1-minute bar whose low (high)
reaches the SAR fills at the SAR, or at that minute's open if it opened through it.

    python backtest.py 2021-10-01 2026-09-30
"""
import argparse
import datetime
import json
import os
import sys
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'parabolic_sar_stop_and_reverse'
    af_start: float = float(os.environ.get('AF_START', 0.02))
    af_step: float = float(os.environ.get('AF_STEP', 0.02))
    af_max: float = float(os.environ.get('AF_MAX', 0.2))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 30))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    warmup_days: int = int(os.environ.get('WARMUP_DAYS', 10))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def psar(b, cfg):
    """(sar for each bar, trend in force at the bar's start) — Wilder."""
    h, l = b.High.values, b.Low.values
    n = len(b)
    sar, trend = np.full(n, np.nan), np.zeros(n, dtype=int)
    up = True
    s, ep, af = l[0], h[0], cfg.af_start
    for i in range(1, n):
        s = s + af * (ep - s)
        s = min(s, l[i - 1], l[i - 2] if i > 1 else l[i - 1]) if up else max(s, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
        sar[i], trend[i] = s, 1 if up else -1
        if up and l[i] <= s:
            up, s, ep, af = False, ep, l[i], cfg.af_start
        elif not up and h[i] >= s:
            up, s, ep, af = True, ep, h[i], cfg.af_start
        elif up and h[i] > ep:
            ep, af = h[i], min(af + cfg.af_step, cfg.af_max)
        elif not up and l[i] < ep:
            ep, af = l[i], min(af + cfg.af_step, cfg.af_max)
    return sar, trend


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=cfg.warmup_days + 5)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    b['sar'], b['trend'] = psar(b, cfg)
    b = b[b.index.date >= start]
    m1 = m1[m1.index.date >= start]
    expiry_days = fc.f1_roll_days()                 # the day NIFTY_F1's contract ends
    t_roll = datetime.time.fromisoformat(cfg.roll_time)
    trades, pos = [], None                       # (side, ts, px)

    def close(ts, px, why):
        side, ets, epx = pos
        trades.append(fc.trade_row(CHARGES, ets, ts, side, epx, px, why, fc.lot(ets.date(), cfg.lot_mode)))

    for ts, r in b.iterrows():
        day = ts.date()
        roll_ts = pd.Timestamp.combine(day, t_roll) if day in expiry_days else None
        if roll_ts is not None and ts >= roll_ts:
            continue                                   # after the roll: flat until the next session
        sub = m1[(m1.index >= ts) & (m1.index < r.close_ts)]
        if roll_ts is not None:
            sub = sub[sub.index < roll_ts]
        if sub.empty:
            continue
        if pos is None:
            pos = (int(r.trend), sub.index[0], float(sub.Open.iloc[0]))
        side = pos[0]
        hit = sub[(sub.Low <= r.sar) if side > 0 else (sub.High >= r.sar)]
        if len(hit) and hit.index[0] > pos[1]:
            o = float(hit.Open.iloc[0])
            px = min(r.sar, o) if side > 0 else max(r.sar, o)
            close(hit.index[0], px, 'SAR reverse')
            pos = (-side, hit.index[0], px)
        if roll_ts is not None and r.close_ts >= roll_ts:
            px, at = fc.price_at(m1, roll_ts)
            close(at, px, 'monthly roll'); pos = None
    if pos:
        close(m1.index[-1], float(m1.Close.iloc[-1]), 'end of test')
    return pd.DataFrame(trades)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('start', nargs='?', default='2021-10-01')
    ap.add_argument('end', nargs='?', default='2026-09-30')
    a = ap.parse_args()
    cfg = Config()
    print(f'{cfg.name}: {asdict(cfg)}')
    out_dir = os.path.join(HERE, 'trade_logs')
    start, end = datetime.date.fromisoformat(a.start), datetime.date.fromisoformat(a.end)
    fc.report(run_period(cfg, start, end), cfg.name, start, end, out_dir, run_tag=cfg.run_tag)


if __name__ == '__main__':
    main()
