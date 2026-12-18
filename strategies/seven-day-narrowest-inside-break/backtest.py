"""NR7 inside-day breakout — NIFTY near-month futures.

Rules (defaults in strategy.json):
    Setup : a completed session whose range is the narrowest of the last NR_LOOKBACK (7) (itself
            included) and, with REQUIRE_INSIDE, an inside day; NIFTY_F1 daily bars.
    Entry : next session, the first trade above the setup high buys, below the setup low sells (resting
            stops; at the level or the minute's open), up to LAST_ENTRY (15:00). Skip the long side if the
            session opens above the setup high, the short side if it opens below the low.
    Stop  : long — the setup low; short — the setup high (fill at it or the worse open).
    Exit  : HOLD intraday → EXIT_TIME (15:15) that session ('next_day' / '5_days' hold longer, with the
            expiry-day roll of fut_common.run_schedule).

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
    name: str = 'nr7_inside_bar_pdhl_breakout'
    nr_lookback: int = int(os.environ.get('NR_LOOKBACK', 7))
    require_inside: bool = os.environ.get('REQUIRE_INSIDE', '1') != '0'
    hold: str = os.environ.get('HOLD', 'intraday')
    last_entry: str = os.environ.get('LAST_ENTRY', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=20)) & (m1.index.date <= end + datetime.timedelta(days=10))]
    d = ta.daily(m1)
    rng = d.High - d.Low
    nr = rng <= rng.rolling(cfg.nr_lookback).min()
    inside = (d.High < d.High.shift()) & (d.Low > d.Low.shift())
    setup = nr & (inside if cfg.require_inside else True)
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    hold_n = {'intraday': 1, 'next_day': 2, '5_days': 5}[cfg.hold]
    sched = []
    for t in d.index[setup]:
        sd = t.date()
        k = days.index(sd)
        if k + 1 >= len(days) or not start <= days[k + 1] <= end:
            continue
        nd = days[k + 1]
        hi, lo = d.High[t], d.Low[t]
        g = by_day[nd]
        o0 = float(g.Open.iloc[0])
        w = g[g.index <= pd.Timestamp(f'{nd} {cfg.last_entry}')]
        up = w[w.High > hi] if o0 <= hi else w.iloc[0:0]
        dn = w[w.Low < lo] if o0 >= lo else w.iloc[0:0]
        cand = [(x.index[0], s) for x, s in ((up, 1), (dn, -1)) if len(x)]
        if not cand:
            continue
        ts, side = min(cand)
        o = float(g.loc[ts].Open)
        ep = max(hi, o) if side > 0 else min(lo, o)
        stop = lo if side > 0 else hi
        last = days[min(k + hold_n, len(days) - 1)]
        out = None
        for x in [y for y in days if nd <= y <= last]:
            gg = by_day[x]
            gg = gg[(gg.index >= ts) & (gg.index < pd.Timestamp(f'{x} {cfg.exit_time}'))]
            hit = gg[(gg.Low <= stop) if side > 0 else (gg.High >= stop)]
            if len(hit):
                oo = float(hit.Open.iloc[0])
                fill = stop if hit.index[0] == ts else (min(stop, oo) if side > 0 else max(stop, oo))
                out = (hit.index[0], fill, 'stop (setup low)' if side > 0 else 'stop (setup high)'); break
        sched.append((ts, side, 'entry', ep))
        if out:
            sched.append((out[0], 0, out[2], out[1]))
        else:
            sched.append((pd.Timestamp(f'{last} {cfg.exit_time}'), 0, f'time {cfg.exit_time}'))
    return fc.run_schedule(m1[m1.index.date >= start], sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
