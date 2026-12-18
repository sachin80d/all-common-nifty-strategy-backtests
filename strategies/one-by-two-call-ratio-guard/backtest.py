"""Weekly 1x2 front ratio call spread, converted to a butterfly when NIFTY approaches the shorts — NIFTY weekly options, positional.

Rules (defaults in strategy.json; ADJUST_MODE wing): at ENTRY_TIME (15:00), ENTRY_SESSIONS_BEFORE_EXPIRY (3) sessions
before the nearest weekly's last session: buy 1 ATM call (strike nearest the parity forward), sell RATIO (2) calls nearest ATM +
OFFSET_PTS (150). Every minute on NIFTY spot (1-min bars), once: when spot reaches short − APPROACH_FRAC (0.3) × (short − long), buy 1 call
one strike gap (short − long) above the short (a long butterfly) at the next minute's open; buyback mode instead buys back the extra short.
Stop (STOP_ABOVE_BREAKEVEN), while unadjusted: spot above the upper breakeven (2 × short − long + net credit) → close everything at the next
minute's open. Exit EXIT_TIME (15:15) on the expiry day.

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
import pos_options as po                      # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'front_ratio_call_spread_1x2_convert_on_approach'
    entry_sessions_before_expiry: int = int(os.environ.get('ENTRY_SESSIONS_BEFORE_EXPIRY', 3))
    entry_time: str = os.environ.get('ENTRY_TIME', '15:00')
    offset_pts: int = int(os.environ.get('OFFSET_PTS', 150))
    ratio: int = int(os.environ.get('RATIO', 2))
    approach_frac: float = float(os.environ.get('APPROACH_FRAC', 0.3))
    adjust_mode: str = os.environ.get('ADJUST_MODE', 'wing')
    stop_above_breakeven: bool = os.environ.get('STOP_ABOVE_BREAKEVEN', '1') != '0'
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    spot = fc.load('NIFTY')
    sess = io.sessions(start - datetime.timedelta(days=10), end + datetime.timedelta(days=20))
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        j = sess.index(d)
        if j + cfg.entry_sessions_before_expiry >= len(sess) or sess[j + cfg.entry_sessions_before_expiry] != day.expiry:
            continue
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        A = day.atm(ts)
        if A is None:
            continue
        S = min(day.strikes, key=lambda k: abs(k - (A + cfg.offset_pts)))
        W = S + (S - A)
        pos = {day.sym(A, 'CE'): 1, day.sym(S, 'CE'): -cfg.ratio}
        ent = {s: day.at(s, ts) for s in pos}
        if any(not v for v in ent.values()):
            continue
        cash = -sum(n * ent[s] for s, n in pos.items())            # + credit received
        sells = sum(-n * ent[s] for s, n in pos.items() if n < 0)
        buys = sum(n * ent[s] for s, n in pos.items() if n > 0)
        credit0 = cash
        upper = (cfg.ratio * S - A + credit0) / (cfg.ratio - 1)
        adjusted, out, orders = False, None, 2 + 2 * cfg.ratio
        for x in [y for y in sess if d <= y <= day.expiry]:
            dd = day if x == d else io.Day(x, label=day.label)
            sx = spot[spot.index.date == x]
            hi = pd.Timestamp(f'{x} {cfg.exit_time}') if x == day.expiry else pd.Timestamp(f'{x} 15:30')
            sx = sx[(sx.index > ts) & (sx.index < hi)]
            for t, h in zip(sx.index, sx.High.values):
                t1 = t + pd.Timedelta(minutes=1)
                if not adjusted and h >= S - cfg.approach_frac * (S - A):
                    if cfg.adjust_mode == 'wing':
                        s = dd.sym(W, 'CE')
                        p = dd.at(s, t1)
                        if p is not None:
                            pos[s] = pos.get(s, 0) + 1; cash -= p; buys += p; orders += 2
                    else:
                        s = dd.sym(S, 'CE')
                        p = dd.at(s, t1)
                        if p is not None:
                            pos[s] += cfg.ratio - 1; cash -= (cfg.ratio - 1) * p; buys += (cfg.ratio - 1) * p; orders += 2 * (cfg.ratio - 1)
                    adjusted = True
                if not adjusted and cfg.stop_above_breakeven and h > upper:
                    out = (t1, 'above upper breakeven'); break
            if out:
                break
            if x == day.expiry:
                out = (hi, 'expiry')
        if out is None:
            continue
        xd = io.Day(out[0].date(), label=day.label) if out[0].date() != d else day
        val, ok = 0.0, True
        for s, n in pos.items():
            if n == 0:
                continue
            p = xd.at(s, out[0]) if out[1] != 'expiry' else None
            p = p if p is not None else io.price_at_or_before(xd.bars(s), out[0])
            if p is None:
                ok = False; break
            val += n * p
            if n > 0:
                sells += n * p
            else:
                buys += -n * p
        if not ok:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = (cash + val) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sells * qty, buy=buys * qty, orders=orders, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=out[0], side='ratio', exit_reason=out[1], long_k=A, short_k=S, adjusted=adjusted,
                           qty=qty, orders=orders, entry_px=round(credit0, 2), exit_px=round(-val, 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
