"""Short straddle, per-leg 30 % stop with re-entry — NIFTY intraday.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (09:20) sell the ATM call and put of the nearest weekly, 1 each.
    Stop  : each leg at LEG_SL_PCT (30) % above its own fill (stop or the worse open).
    Re-entry (per leg, ≤ MAX_REENTRIES 2, never after NO_REENTRY_AFTER 14:30), REENTRY_MODE:
            RE_COST     - when the SAME strike trades back down to the leg's ORIGINAL entry price, sell
                          it again there (or at the open if it opened below);
            RE_EXECUTE  - at once sell the new ATM option of that type (the next minute's open);
            RE_MOMENTUM - note the new ATM option's price when the stop fills; sell it once it has
                          fallen MOMENTUM_PCT (10) % below that.
            Each re-entry has the same stop on its own fill. Each leg instance is its own trade.
    Exit  : everything open at EXIT_TIME (15:15) (that bar's open).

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
    name: str = 'short_straddle_leg_sl_reentry_modes'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    leg_sl_pct: float = float(os.environ.get('LEG_SL_PCT', 30))
    reentry_mode: str = os.environ.get('REENTRY_MODE', 'RE_COST')
    max_reentries: int = int(os.environ.get('MAX_REENTRIES', 2))
    momentum_pct: float = float(os.environ.get('MOMENTUM_PCT', 10))
    no_reentry_after: str = os.environ.get('NO_REENTRY_AFTER', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def leg_trade(d, s, t0, e, t1, x, why, qty):
    gross = (e - x) * qty
    brk, tax, slip = trade_costs(CHARGES, d, sell=e * qty, buy=x * qty, orders=2, qty=qty)
    return dict(date=d, entry_time=t0, exit_time=t1, side='short', exit_reason=why, symbol=s, qty=qty, orders=2,
                entry_px=round(e, 2), exit_px=round(x, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=70_000)


def run_leg(day, typ, k, cfg, qty):
    d = day.d
    t, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
    t_last = pd.Timestamp(f'{d} {cfg.no_reentry_after}')
    s = day.sym(k, typ)
    b = day.bars(s)
    e = day.at(s, t)
    if e is None:
        return []
    orig, out, n = e, [], 0
    while True:
        hit = io.short_leg_exit(b, e, t, t_end, e * (1 + cfg.leg_sl_pct / 100))
        if hit is None:
            x = io.price_at_or_before(b, t_end)
            out.append(leg_trade(d, s, t, e, t_end, x, 'time', qty))
            return out
        x, xt = hit
        out.append(leg_trade(d, s, t, e, xt, x, 'stop', qty))
        if n >= cfg.max_reentries:
            return out
        n += 1
        after = xt + pd.Timedelta(minutes=1)
        if cfg.reentry_mode == 'RE_COST':
            w = b[(b.index >= after) & (b.index <= t_last)]
            back = w[w.Low <= orig]
            if back.empty:
                return out
            t, e = back.index[0], min(orig, float(back.Open.iloc[0]))
        else:
            k2 = day.atm(after)
            if k2 is None:
                return out
            s, b = day.sym(k2, typ), day.bars(day.sym(k2, typ))
            if cfg.reentry_mode == 'RE_EXECUTE':
                if after > t_last or day.at(s, after) is None:
                    return out
                t, e = after, day.at(s, after)
            else:
                ref = day.at(s, after)
                w = b[(b.index >= after) & (b.index <= t_last)]
                lvl = ref * (1 - cfg.momentum_pct / 100) if ref else None
                dn = w[w.Low <= lvl] if lvl else w.iloc[0:0]
                if dn.empty:
                    return out
                t, e = dn.index[0], min(lvl, float(dn.Open.iloc[0]))


def run_period(cfg, start, end):
    trades, skips = [], 0
    for d in io.sessions(start, end):
        day = io.Day(d)
        k = day.atm(pd.Timestamp(f'{d} {cfg.entry_time}')) if day.ok else None
        if k is None:
            skips += 1; continue
        qty = fc.lot(d, cfg.lot_mode)
        for typ in ('CE', 'PE'):
            trades += run_leg(day, typ, k, cfg, qty)
    if skips:
        print(f'  skipped {skips} days (no chain)')
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
