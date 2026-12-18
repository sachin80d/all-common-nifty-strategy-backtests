"""Expiry-day hedged straddles, adding a new one each ATM step — NIFTY weekly expiry day.

Rules (defaults in strategy.json):
    Entry : on the weekly's expiry day at ENTRY_TIME (09:30): sell the ATM call and put, buy a call HEDGE_DISTANCE (500) above
            and a put 500 below ATM, 1 each.
    Step  : STEP_LOW_VIX (50) points if yesterday's India VIX < VIX_STEP_THRESHOLD (14), else STEP_HIGH_VIX (100).
    Adjust: each minute until LAST_NEW_ENTRY (15:10), when the ATM strike is a full step or more from the nearest strike already
            sold, sell another hedged ATM straddle, ≤ MAX_STRADDLES (6) in all. A stopped short is sold again at the same strike
            once it trades back at / below its first sale price and still above LEAVE_BELOW (₹5).
    Stop  : each short leg at LEG_SL_MULT (2.25) × its sale price (at the level, or the worse open).
    Exit  : EXIT_TIME (15:17) everything, except shorts at or below ₹5, held to the session's last print ("settlement").
One trade row per day (all legs).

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
    name: str = 'expiry_day_hedged_straddle_atm_roll_vix_step'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:30')
    vix_step_threshold: float = float(os.environ.get('VIX_STEP_THRESHOLD', 14.0))
    step_low_vix: int = int(os.environ.get('STEP_LOW_VIX', 50))
    step_high_vix: int = int(os.environ.get('STEP_HIGH_VIX', 100))
    hedge_distance: int = int(os.environ.get('HEDGE_DISTANCE', 500))
    leg_sl_mult: float = float(os.environ.get('LEG_SL_MULT', 2.25))
    leave_below: float = float(os.environ.get('LEAVE_BELOW', 5.0))
    max_straddles: int = int(os.environ.get('MAX_STRADDLES', 6))
    last_new_entry: str = os.environ.get('LAST_NEW_ENTRY', '15:10')
    exit_time: str = os.environ.get('EXIT_TIME', '15:17')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def short_leg(b, e, t0, t_end, cfg):
    """[(sell_px, buy_px)] fills of one short strike: stop at 2.25×, re-sold at ≤ first price (> ₹5), settled or bought at t_end."""
    out, t, px = [], t0, e
    while True:
        hit = io.short_leg_exit(b, px, t, t_end, px * cfg.leg_sl_mult)
        if hit is None:
            last = io.price_at_or_before(b, t_end)
            last = px if last is None else last
            if last <= cfg.leave_below:
                s = b[b.index.date == t_end.date()]
                last = float(s.Close.iloc[-1]) if len(s) else last
            out.append((px, last))
            return out
        out.append((px, hit[0]))
        w = b[(b.index > hit[1]) & (b.index < t_end)]
        back = w[(w.Low <= e) & (w.High > cfg.leave_below)]
        if back.empty:
            return out
        t, px = back.index[0], min(e, float(back.Open.iloc[0]))


def run_period(cfg, start, end):
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or day.dte != 0:
            continue
        pv = vc[vc.index < d]
        step = cfg.step_low_vix if len(pv) and pv.iloc[-1] < cfg.vix_step_threshold else cfg.step_high_vix
        t0, t_last, t_end = (pd.Timestamp(f'{d} {x}') for x in (cfg.entry_time, cfg.last_new_entry, cfg.exit_time))
        sold, entries = [], []
        for ts in pd.date_range(t0, t_last, freq='1min'):
            if len(entries) >= cfg.max_straddles:
                break
            k = day.atm(ts)
            if k is None or (sold and min(abs(k - s) for s in sold) < step):
                continue
            sold.append(k)
            entries.append((ts, k))
        if not entries:
            continue
        sell = buy = 0.0
        orders = 0
        for ts, k in entries:
            for typ in ('CE', 'PE'):
                s = day.sym(k, typ)
                e = day.at(s, ts)
                if e is None:
                    continue
                for a, x in short_leg(day.bars(s), e, ts, t_end, cfg):
                    sell += a; buy += x; orders += 2
                hk = k + cfg.hedge_distance if typ == 'CE' else k - cfg.hedge_distance
                hs = day.sym(hk, typ)
                he = day.at(hs, ts)
                if he is not None:
                    hx = io.price_at_or_before(day.bars(hs), t_end)
                    hx = he if hx is None else hx
                    sell += hx; buy += he; orders += 2
        qty = fc.lot(d, cfg.lot_mode)
        gross = (sell - buy) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell * qty, buy=buy * qty, orders=orders, qty=qty)
        trades.append(dict(date=d, entry_time=t0, exit_time=t_end, side='short', exit_reason='settlement', straddles=len(entries), qty=qty,
                           orders=orders, entry_px=0.0, exit_px=0.0, gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=65_000 * len(entries)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
