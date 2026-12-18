"""Weekly iron condor at 1.5 SD, 3 sessions out, 3x-credit stop — NIFTY, positional.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (15:25) on the session ENTRY_DTE_TRADING_DAYS (3) sessions before the
            nearest weekly's last session; one condor at a time. F = parity forward, IV = mean of the
            ATM call / put Black-76 IVs; d = SD_MULT × IV × sqrt(3 / 252); short put = F·e^−d rounded
            down to a listed strike, short call = F·e^d rounded up, wings W = WING_PCT (2) % of F
            rounded to 50 beyond each. Skip the week if a strike has no price.
    Stop  : at CHECK_TIME (15:25) on each session after entry and before expiry day, close all if
            the cost to close ≥ STOP_MULT (3) × the entry credit (daily mark only).
    Exit  : otherwise the expiry session's last print.

Prices: the open of the ENTRY_TIME / CHECK_TIME bar (intra_options), last close if that bar is empty.

    python backtest.py 2021-10-01 2026-09-30
"""
import math
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
from greeks import b76_iv, years_to           # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'nifty_weekly_iron_condor_1p5sd_3dte_3x_stop'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:25')
    check_time: str = os.environ.get('CHECK_TIME', '15:25')
    entry_dte_trading_days: int = int(os.environ.get('ENTRY_DTE_TRADING_DAYS', 3))
    sd_mult: float = float(os.environ.get('SD_MULT', 1.5))
    wing_pct: float = float(os.environ.get('WING_PCT', 2.0))
    stop_mult: float = float(os.environ.get('STOP_MULT', 3.0))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def px(day, s, ts):
    b = day.bars(s)
    return io.price_at_or_before(b, ts) if len(b) else None


def run_period(cfg, start, end):
    days = io.sessions(start, end + pd.Timedelta(days=10))
    labels = sorted({l for d in days for l in io.lx()[d][:1]})
    trades, skips = [], {}
    for lab in labels:
        xd = io.last_session(lab)
        if xd not in days:
            continue
        i = days.index(xd) - cfg.entry_dte_trading_days
        if i < 0 or not start <= days[i] <= end:
            continue
        d = days[i]
        day = io.Day(d, label=lab)
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        F, k0 = (day.fwd(ts), day.atm(ts)) if day.ok else (None, None)
        if F is None:
            skips['no chain'] = skips.get('no chain', 0) + 1; continue
        T = years_to(ts, day.expiry)
        ivs = [b76_iv(F, k0, T, p, t) for t in ('CE', 'PE') for p in [px(day, day.sym(k0, t), ts)] if p]
        ivs = [x for x in ivs if np.isfinite(x)]
        if not ivs:
            skips['no ATM IV'] = skips.get('no ATM IV', 0) + 1; continue
        dd = cfg.sd_mult * np.mean(ivs) * math.sqrt(cfg.entry_dte_trading_days / 252)
        W = round(F * cfg.wing_pct / 100 / 50) * 50
        sp = max([k for k in day.strikes if k <= F * math.exp(-dd)], default=None)
        sc = min([k for k in day.strikes if k >= F * math.exp(dd)], default=None)
        if sp is None or sc is None:
            skips['short strike beyond stored chain'] = skips.get('short strike beyond stored chain', 0) + 1; continue
        legs = {'SP': (sp, 'PE', -1), 'LP': (sp - W, 'PE', 1), 'SC': (sc, 'CE', -1), 'LC': (sc + W, 'CE', 1)}
        e = {n: px(day, day.sym(k, t), ts) for n, (k, t, _) in legs.items()}
        if any(v is None or v <= 0 for v in e.values()):
            skips['a strike has no price'] = skips.get('a strike has no price', 0) + 1; continue
        credit = sum(-sg * e[n] for n, (_, _, sg) in legs.items())
        x, xt, why = None, None, 'expiry settle'
        for d2 in days[i + 1: days.index(xd) + 1]:
            dy = io.Day(d2, label=lab)
            if not dy.ok:
                continue
            if d2 == xd:
                t2 = dy.close.index[-1] + pd.Timedelta(minutes=1)
                x = {n: px(dy, dy.sym(k, t), t2) for n, (k, t, _) in legs.items()}
                xt = t2
                break
            t2 = pd.Timestamp(f'{d2} {cfg.check_time}')
            m = {n: px(dy, dy.sym(k, t), t2) for n, (k, t, _) in legs.items()}
            if None not in m.values() and sum(-sg * m[n] for n, (_, _, sg) in legs.items()) >= cfg.stop_mult * credit:
                x, xt, why = m, t2, f'{cfg.stop_mult:g}x credit stop'
                break
        if x is None or any(v is None for v in x.values()):
            skips['no exit price'] = skips.get('no exit price', 0) + 1; continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(-sg * (e[n] - x[n]) for n, (_, _, sg) in legs.items()) * qty
        sell = sum(e[n] if sg < 0 else x[n] for n, (_, _, sg) in legs.items()) * qty
        buy = sum(x[n] if sg < 0 else e[n] for n, (_, _, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='short', exit_reason=why, expiry=xd, short_put=sp, short_call=sc,
                           wing=W, qty=qty, orders=8, entry_px=round(credit, 2), exit_px=round(sum(-sg * x[n] for n, (_, _, sg) in legs.items()), 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
    if skips:
        print('  skipped:', skips)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
