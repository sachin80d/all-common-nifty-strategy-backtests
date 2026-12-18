"""ATM call / put, own 15-minute high break, one-cancels-other buy — NIFTY intraday.

Rules (defaults in strategy.json):
    Range : the ATM strike of the nearest weekly at ATM_TIME (09:15); for its call and put separately, the high / low of the option's
            own price over the first OR_MINUTES (15).
    Entry : buy-stops above each option's range high; the first to trade above is bought (at its high, or the minute's open on a
            gap), the other cancelled; none after LAST_ENTRY (14:30). One trade a day.
    Exits : the option back to its range low (at that level or the worse open); target TARGET_R (2) × (entry − range low); 15:15.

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
    name: str = 'atm_ce_pe_own_15min_high_break_oco_buy'
    atm_time: str = os.environ.get('ATM_TIME', '09:15')
    or_minutes: int = int(os.environ.get('OR_MINUTES', 15))
    target_r: float = float(os.environ.get('TARGET_R', 2.0))
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        t0 = pd.Timestamp(f'{d} {cfg.atm_time}')
        t_or, t_last, t_end = t0 + pd.Timedelta(minutes=cfg.or_minutes), pd.Timestamp(f'{d} {cfg.last_entry}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        F = day.fwd(t0 + pd.Timedelta(minutes=1))
        if F is None:
            continue
        k = min(day.strikes, key=lambda x: abs(x - F))
        cand = []
        for typ in ('CE', 'PE'):
            b = day.bars(day.sym(k, typ))
            r = b[b.index < t_or]
            if r.empty:
                continue
            hi, lo = r.High.max(), r.Low.min()
            w = b[(b.index >= t_or) & (b.index <= t_last)]
            h = w[w.High > hi]
            if len(h):
                cand.append((h.index[0], typ, max(hi, float(h.Open.iloc[0])), lo, b))
        if not cand:
            continue
        ts, typ, e, lo, b = min(cand, key=lambda x: x[0])
        R = e - lo
        if R <= 0:
            continue
        st = io.long_leg_exit(b, e, ts, t_end, lo)
        w = b[(b.index > ts) & (b.index < t_end)]
        hh = w[w.High >= e + cfg.target_r * R]
        tg = (max(e + cfg.target_r * R, float(hh.Open.iloc[0])), hh.index[0]) if len(hh) else None
        if st and (tg is None or st[1] <= tg[1]):
            xp, xt, why = st[0], st[1], 'range low'
        elif tg:
            xp, xt, why = tg[0], tg[1], f'{cfg.target_r:g}R target'
        else:
            xp, xt, why = io.price_at_or_before(b, t_end), t_end, 'time'
        qty = fc.lot(d, cfg.lot_mode)
        gross = (xp - e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='long', exit_reason=why, symbol=day.sym(k, typ), qty=qty, orders=2,
                           entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
