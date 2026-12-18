"""Max-OI strike shift — NIFTY intraday ATM option buy when the OI walls move.

Rules (defaults in strategy.json):
    Walls : nearest expiry (≥ MIN_DTE 0); CALL wall = strike with the most call OI, PUT wall = most put
            OI, among strikes within STRIKE_WINDOW (5) steps of ATM, OI as of each checkpoint (the last
            1-min bar before it, options archive).
    Checks: every BAR_MIN (15) minutes FIRST_CHECK..LAST_CHECK (09:45-14:30) vs the previous checkpoint:
            BULLISH = put wall up ≥ 1 step and call wall not down; BEARISH = call wall down ≥ 1 step and
            put wall not up.
    Entry : when flat, BULLISH → buy the ATM call, BEARISH → the ATM put (the checkpoint minute's open).
    Exits : the opposite signal at a later checkpoint (reversing at once); premium down SL_PCT (30) %
            (at the level, or the worse open); EXIT_TIME (15:15).

    python backtest.py 2021-10-01 2026-09-30
"""
import os
import sys
from dataclasses import dataclass

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'max_oi_strike_shift_signal'
    strike_window: int = int(os.environ.get('STRIKE_WINDOW', 5))
    bar_min: int = int(os.environ.get('BAR_MIN', 15))
    first_check: str = os.environ.get('FIRST_CHECK', '09:45')
    last_check: str = os.environ.get('LAST_CHECK', '14:30')
    min_dte: int = int(os.environ.get('MIN_DTE', 0))
    sl_pct: float = float(os.environ.get('SL_PCT', 30))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    step: int = 50
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def walls(day, oi, ts, cfg):
    k0 = day.atm(ts)
    if k0 is None:
        return None
    t = oi.index[oi.index < ts]
    if not len(t):
        return None
    row = oi.loc[t[-1]]
    ks = [k for k in day.strikes if abs(k - k0) <= cfg.strike_window * cfg.step]
    c = {k: row.get(day.sym(k, 'CE')) for k in ks}
    p = {k: row.get(day.sym(k, 'PE')) for k in ks}
    c = {k: v for k, v in c.items() if v == v and v is not None}
    p = {k: v for k, v in p.items() if v == v and v is not None}
    if not c or not p:
        return None
    return max(c, key=c.get), max(p, key=p.get)


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d, min_dte=cfg.min_dte)
        if not day.ok or 'OI' not in day.ch:
            continue
        oi = day.ch.pivot_table(index=day.ch.index, columns='symbol', values='OI').ffill()
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        checks = pd.date_range(f'{d} {cfg.first_check}', f'{d} {cfg.last_check}', freq=f'{cfg.bar_min}min')
        qty = fc.lot(d, cfg.lot_mode)
        prev, pos = None, None                         # pos = (typ, sym, entry_ts, entry_px)

        def close(ts, px, why):
            typ, s, et, ep = pos
            gross = (px - ep) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=px * qty, buy=ep * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=et, exit_time=ts, side='long', exit_reason=why, symbol=s, qty=qty, orders=2,
                               entry_px=round(ep, 2), exit_px=round(px, 2), gross_pnl=round(gross, 2), slippage=slip,
                               brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(ep * qty)))

        last_t = checks[0] - pd.Timedelta(minutes=cfg.bar_min)
        for ts in list(checks) + [t_end]:
            if pos:                                    # premium stop between checkpoints
                hit = io.long_leg_exit(day.bars(pos[1]), pos[3], max(pos[2], last_t), ts, pos[3] * (1 - cfg.sl_pct / 100))
                if hit:
                    close(hit[1], hit[0], 'stop'); pos = None
            last_t = ts
            if ts == t_end:
                break
            w = walls(day, oi, ts, cfg)
            sig = None
            if w and prev:
                (c0, p0), (c1, p1) = prev, w
                if p1 >= p0 + cfg.step and c1 >= c0:
                    sig = 'CE'
                elif c1 <= c0 - cfg.step and p1 <= p0:
                    sig = 'PE'
            prev = w or prev
            if sig and pos and pos[0] != sig:
                px = io.price_at_or_before(day.bars(pos[1]), ts)
                close(ts, px, 'opposite shift'); pos = None
            if sig and pos is None:
                k = day.atm(ts)
                s = day.sym(k, sig) if k else None
                e = day.at(s, ts) if s else None
                if e:
                    pos = (sig, s, ts, e)
        if pos:
            px = io.price_at_or_before(day.bars(pos[1]), t_end)
            if px is not None:
                close(t_end, px, 'time')
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
