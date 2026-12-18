"""ATM straddle with a call / put skew filter that relaxes over ten minutes — NIFTY intraday.

Rules (defaults in strategy.json):
    Skew  : |ATM call − ATM put| / the smaller × 100, ATM re-read at each check (the minute's open prices).
    Entry : from START_TIME (09:20), once a minute for SKEW_WINDOW_MIN (10): the first half needs skew ≤ MAX_SKEW_PCT (10) %,
            then the limit rises linearly to THRESHOLD_SKEW_PCT (20) % at the window's end; the first pass sells the ATM call
            and put, 1 each. No pass → no trade (TAKE_TRADE_IRRESPECTIVE off). HEDGE_DISTANCE (0) off.
    Stop  : each short leg SLM_PCT (50) % above its fill (at the level or the worse open); the other rides on.
    Exit  : EXIT_TIME (15:20).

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
    name: str = 'atm_straddle_skew_filter_decaying_threshold'
    start_time: str = os.environ.get('START_TIME', '09:20')
    skew_window_min: int = int(os.environ.get('SKEW_WINDOW_MIN', 10))
    max_skew_pct: float = float(os.environ.get('MAX_SKEW_PCT', 10))
    threshold_skew_pct: float = float(os.environ.get('THRESHOLD_SKEW_PCT', 20))
    take_trade_irrespective: bool = os.environ.get('TAKE_TRADE_IRRESPECTIVE', '0') == '1'
    slm_pct: float = float(os.environ.get('SLM_PCT', 50))
    exit_time: str = os.environ.get('EXIT_TIME', '15:20')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        t0, t_end = pd.Timestamp(f'{d} {cfg.start_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        W = cfg.skew_window_min
        pick = None
        for m in range(W + 1):
            t = t0 + pd.Timedelta(minutes=m)
            k = day.atm(t)
            if k is None:
                continue
            c, p = day.at(day.sym(k, 'CE'), t), day.at(day.sym(k, 'PE'), t)
            if not c or not p:
                continue
            lim = cfg.max_skew_pct if m <= W / 2 else cfg.max_skew_pct + (cfg.threshold_skew_pct - cfg.max_skew_pct) * (m - W / 2) / (W / 2)
            if abs(c - p) / min(c, p) * 100 <= lim or (m == W and cfg.take_trade_irrespective):
                pick = (t, k); break
        if pick is None:
            continue
        t, k = pick
        qty = fc.lot(d, cfg.lot_mode)
        legs = []
        for typ in ('CE', 'PE'):
            sy = day.sym(k, typ)
            bb = day.bars(sy)
            e = day.at(sy, t)
            hit = io.short_leg_exit(bb, e, t, t_end, e * (1 + cfg.slm_pct / 100))
            legs.append((e,) + ((hit[0], hit[1], 'leg stop') if hit else (io.price_at_or_before(bb, t_end), t_end, 'time')))
        E, X = sum(x[0] for x in legs), sum(x[1] for x in legs)
        gross = (E - X) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=E * qty, buy=X * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=t, exit_time=max(x[2] for x in legs), side='short',
                           exit_reason='leg stop' if any(x[3] == 'leg stop' for x in legs) else 'time', strike=k, qty=qty, orders=4,
                           entry_px=round(E, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                           taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
