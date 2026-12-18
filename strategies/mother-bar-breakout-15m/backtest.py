"""Inside-bar / mother-bar breakout — NIFTY near-month futures, intraday, two 1-lot positions.

Rules (defaults in strategy.json):
    Setup : the FIRST inside bar of the session on BAR_MINUTES (15) bars of NIFTY_F1 (high ≤ previous
            high, low ≥ previous low; the previous bar is the mother, both today). Skipped if the mother's
            range > MAX_MOTHER_RANGE_PCT (0.8) % of price.
    Entry : after the inside bar closes, until ENTRY_UNTIL (14:30): first trade above mother high +
            ENTRY_BUFFER_PTS (3) buys, below mother low − 3 sells (at the level, or the minute's open if
            it opened through it). One setup a day.
    Exits : two positions: T1 = trigger ± T1_MULT (1) × mother range, T2 = ± T2_MULT (1.5) ×; stop for
            both = the mother's other side (STOP_MODE mother; 'inside' = the inside bar's). Checked on
            1-min bars (a bar touching both is a stop; the entry minute is checked for the stop); 15:15.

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
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'inside_bar_mother_bar_breakout'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 15))
    entry_buffer_pts: float = float(os.environ.get('ENTRY_BUFFER_PTS', 3))
    t1_mult: float = float(os.environ.get('T1_MULT', 1.0))
    t2_mult: float = float(os.environ.get('T2_MULT', 1.5))
    max_mother_range_pct: float = float(os.environ.get('MAX_MOTHER_RANGE_PCT', 0.8))
    stop_mode: str = os.environ.get('STOP_MODE', 'mother')
    entry_until: str = os.environ.get('ENTRY_UNTIL', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def manage(g, ts, side, ep, stop, tgt, t_end):
    """First exit after entry minute ts: (exit_ts, px, reason)."""
    w = g[(g.index >= ts) & (g.index < t_end)]
    for t, o, h, l in zip(w.index, w.Open, w.High, w.Low):
        if (l <= stop) if side > 0 else (h >= stop):
            return t, (min(stop, o) if side > 0 else max(stop, o)) if t != ts else stop, 'stop'
        if t != ts and ((h >= tgt) if side > 0 else (l <= tgt)):
            return t, max(tgt, o) if side > 0 else min(tgt, o), None
    x = g[g.index >= t_end]
    return (x.index[0], float(x.Open.iloc[0])) if len(x) else (g.index[-1], float(g.Close.iloc[-1])), None, 'time'


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end)]
    trades = []
    for d, g in m1.groupby(m1.index.date):
        b = fc.session_bars(g, cfg.bar_minutes)
        setup = None
        for i in range(1, len(b)):
            if b.High.iloc[i] <= b.High.iloc[i - 1] and b.Low.iloc[i] >= b.Low.iloc[i - 1]:
                setup = i; break
        if setup is None:
            continue
        mh, ml = b.High.iloc[setup - 1], b.Low.iloc[setup - 1]
        if (mh - ml) / b.Close.iloc[setup - 1] * 100 > cfg.max_mother_range_pct:
            continue
        rng = mh - ml
        up, dn = mh + cfg.entry_buffer_pts, ml - cfg.entry_buffer_pts
        w = g[(g.index >= b.close_ts.iloc[setup]) & (g.index <= pd.Timestamp(f'{d} {cfg.entry_until}'))]
        br = w[(w.High > up) | (w.Low < dn)]
        if br.empty:
            continue
        ts, o = br.index[0], float(br.Open.iloc[0])
        side = 1 if br.High.iloc[0] > up and not (br.Low.iloc[0] < dn and o < (up + dn) / 2) else -1
        lvl = up if side > 0 else dn
        ep = max(lvl, o) if side > 0 else min(lvl, o)
        si = setup if cfg.stop_mode == 'inside' else setup - 1
        stop = b.Low.iloc[si] if side > 0 else b.High.iloc[si]
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        qty = fc.lot(d, cfg.lot_mode)
        for name, mult in (('T1', cfg.t1_mult), ('T2', cfg.t2_mult)):
            tgt = lvl + side * mult * rng
            r = manage(g, ts, side, ep, stop, tgt, t_end)
            if len(r) == 3 and r[2] == 'stop':
                xt, xp, why = r
            elif len(r) == 3 and r[2] is None:
                xt, xp, why = r[0], r[1], f'target {name} ({mult:g}x mother)'
            else:
                (xt, xp), _, why = r
                why = f'time {cfg.exit_time}'
            trades.append(fc.trade_row(CHARGES, ts, xt, side, ep, xp, why, qty))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
