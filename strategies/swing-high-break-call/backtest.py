"""Rising swing structure (higher lows / higher highs) → buy a 0.5-delta call on the break of the last swing high — NIFTY weekly options.

Rules (defaults in strategy.json): BAR_MINUTES (5) bars of NIFTY_F1 (this session and the one before). A bar is a
swing high when its high is above the highs of the FRACTAL (2) bars on each side (a swing low likewise); it is known once those 2 later
bars have closed; consecutive swings of the same kind keep the more extreme, so highs and lows alternate. Setup: the last six swings L1,
H1, A, B, C, D (low, high, low, high, low, high) with A > L1, B > H1, C > A, and the bar confirming D closed ≤ D. Between ENTRY_START and
LAST_ENTRY (09:45..14:30), the first minute whose high trades above D: buy 1 lot of the nearest-weekly call whose Black-76 delta is nearest
CALL_DELTA (0.5) (AVOID_0DTE: the next weekly on an expiry day), at that minute's close. Exits on the future: below C (stop) or entry +
RR (2) × (entry − C) (target), the future's entry = D (or the open beyond it); the call is sold at the next minute's open; EXIT_TIME 15:15.
One trade a day.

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
import intra_options as io                    # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)

from greeks import b76_delta, years_to        # noqa: E402


@dataclass
class Config:
    name: str = 'swing_structure_breakout_call_buy'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    fractal: int = int(os.environ.get('FRACTAL', 2))
    call_delta: float = float(os.environ.get('CALL_DELTA', 0.5))
    rr: float = float(os.environ.get('RR', 2.0))
    entry_start: str = os.environ.get('ENTRY_START', '09:45')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    avoid_0dte: bool = os.environ.get('AVOID_0DTE', '1') != '0'
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def swings_until(b, fr, t):
    """Alternating swing list [(kind, price, bar index, confirm close_ts)] known by instant t."""
    out = []
    H, L, ct = b.High.values, b.Low.values, b.close_ts.values
    for j in range(fr, len(b) - fr):
        if ct[j + fr] > np.datetime64(t):
            break
        kind = None
        if H[j] > H[j - fr:j].max() and H[j] > H[j + 1:j + fr + 1].max():
            kind, p = 'H', H[j]
        elif L[j] < L[j - fr:j].min() and L[j] < L[j + 1:j + fr + 1].min():
            kind, p = 'L', L[j]
        if kind is None:
            continue
        if out and out[-1][0] == kind:
            if (kind == 'H' and p > out[-1][1]) or (kind == 'L' and p < out[-1][1]):
                out[-1] = (kind, p, j)
            continue
        out.append((kind, p, j))
    return out


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start - datetime.timedelta(days=7)) & (f1.index.date <= end)]
    days = sorted(set(f1.index.date))
    trades = []
    for k, d in enumerate(days):
        if d < start or k == 0:
            continue
        g2 = f1[(f1.index.date == days[k - 1]) | (f1.index.date == d)]
        b = fc.session_bars(g2, cfg.bar_minutes)
        g = f1[f1.index.date == d]
        lo, hi, t_end = pd.Timestamp(f'{d} {cfg.entry_start}'), pd.Timestamp(f'{d} {cfg.last_entry}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        pos = None
        last_n = -1
        for t, o, h in zip(g.index, g.Open.values, g.High.values):
            if t < lo or t > hi:
                continue
            nconf = int((b.close_ts <= t).sum())
            if nconf != last_n:
                sw = swings_until(b, cfg.fractal, t)
                last_n = nconf
                setup = None
                if len(sw) >= 6 and [x[0] for x in sw[-6:]] == ['L', 'H', 'L', 'H', 'L', 'H']:
                    L1, H1, A, B, C, D = sw[-6:]
                    conf = D[2] + cfg.fractal
                    if A[1] > L1[1] and B[1] > H1[1] and C[1] > A[1] and b.Close.iloc[conf] <= D[1]:
                        setup = (C[1], D[1])
            if setup and h > setup[1]:
                pos = (t, max(setup[1], o), setup[0]); break
        if pos is None:
            continue
        t, fe, C = pos
        labs = io.labels_from(d)
        if cfg.avoid_0dte and labs and (io.last_session(labs[0]) or labs[0]) == d:
            labs = labs[1:]
        day = io.Day(d, label=labs[0]) if labs else None
        if day is None or not day.ok:
            continue
        tc = t
        if tc not in day.close.index:
            continue
        F = day.fwd(t + pd.Timedelta(minutes=1))
        if F is None:
            continue
        T = years_to(t + pd.Timedelta(minutes=1), day.expiry)
        row = day.close.loc[tc]
        best = None
        for kk in day.strikes:
            px = row.get(day.sym(kk, 'CE'), np.nan)
            if np.isfinite(px):
                dl = b76_delta(F, kk, T, px, 'CE')
                if np.isfinite(dl) and (best is None or abs(dl - cfg.call_delta) < best[0]):
                    best = (abs(dl - cfg.call_delta), kk, px)
        if best is None:
            continue
        sy, e = day.sym(best[1], 'CE'), float(best[2])
        xt, _, why = fc.exit_scan(g, t + pd.Timedelta(minutes=1), 1, C, fe + cfg.rr * (fe - C), t_end, 'below C', f'1:{cfg.rr:g} target', 'time')
        bb = day.bars(sy)
        if why != 'time':
            xt = min(xt + pd.Timedelta(minutes=1), t_end)
        x = day.at(sy, xt) if xt < t_end else None
        x = x if x is not None else io.price_at_or_before(bb, xt)
        if x is None:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = (x - e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=x * qty, buy=e * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=t, exit_time=xt, side='long', exit_reason=why, symbol=sy, qty=qty, orders=2, entry_px=round(e, 2),
                           exit_px=round(x, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
