"""Expiry-day max-pain reversion option buy at midday — NIFTY weekly expiry day.

Rules (defaults in strategy.json):
    Entry : on the weekly's expiry day at ENTRY_TIME (12:00). Max pain of the expiring weekly from OI as of OI_DELAY_SECS (120 s)
            before. Spot (NIFTY) ≥ MIN_DISTANCE_PTS (100) below max pain → buy the ATM call; ≥ 100 above → the ATM put. 1 lot.
    Stop  : the option down STOP_PCT (30) % (at the level or the worse open).
    Target: spot covers TARGET_FRACTION (0.5) of the distance toward max pain (the option sold at the next minute's open).
    Exit  : EXIT_TIME (13:30).

    python backtest.py 2021-10-01 2026-09-30
"""
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'expiry_day_max_pain_reversion_buy_midday'
    entry_time: str = os.environ.get('ENTRY_TIME', '12:00')
    min_distance_pts: float = float(os.environ.get('MIN_DISTANCE_PTS', 100))
    target_fraction: float = float(os.environ.get('TARGET_FRACTION', 0.5))
    stop_pct: float = float(os.environ.get('STOP_PCT', 30))
    oi_delay_secs: int = int(os.environ.get('OI_DELAY_SECS', 120))
    exit_time: str = os.environ.get('EXIT_TIME', '13:30')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def max_pain(day, t):
    o = day.ch[day.ch.index < t]
    if o.empty:
        return None
    o = o[o.index == o.index.max()]
    ks = np.array(day.strikes, float)
    c = np.array([o[o.symbol == day.sym(k, 'CE')].OI.sum() for k in day.strikes])
    p = np.array([o[o.symbol == day.sym(k, 'PE')].OI.sum() for k in day.strikes])
    return float(ks[int(np.argmin([(c * np.maximum(s - ks, 0) + p * np.maximum(ks - s, 0)).sum() for s in ks]))])


def run_period(cfg, start, end):
    spot = fc.load('NIFTY')
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or day.dte != 0 or 'OI' not in day.ch:
            continue
        ts, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        mp = max_pain(day, ts - pd.Timedelta(seconds=cfg.oi_delay_secs))
        sp = spot[spot.index.date == d].Close
        s0 = sp[sp.index < ts]
        if mp is None or s0.empty:
            continue
        S = float(s0.iloc[-1])
        if abs(S - mp) < cfg.min_distance_pts:
            continue
        typ, side = ('CE', 1) if S < mp else ('PE', -1)
        k = day.atm(ts)
        s = day.sym(k, typ) if k else None
        e = day.at(s, ts) if s else None
        if e is None:
            continue
        b = day.bars(s)
        tgt = S + cfg.target_fraction * (mp - S)
        st = io.long_leg_exit(b, e, ts, t_end, e * (1 - cfg.stop_pct / 100))
        w = sp[(sp.index >= ts) & (sp.index < t_end)]
        hit = w[(w >= tgt) if side > 0 else (w <= tgt)]
        tg = hit.index[0] + pd.Timedelta(minutes=1) if len(hit) else None
        if st and (tg is None or st[1] < tg):
            xp, xt, why = st[0], st[1], 'premium stop'
        elif tg is not None and tg < t_end:
            xp, xt, why = io.price_at_or_before(b, tg), tg, 'toward max pain'
        else:
            xp, xt, why = io.price_at_or_before(b, t_end), t_end, 'time'
        qty = fc.lot(d, cfg.lot_mode)
        gross = (xp - e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='long', exit_reason=why, symbol=s, max_pain=mp, qty=qty, orders=2,
                           entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
