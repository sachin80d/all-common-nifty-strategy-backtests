"""Monthly iron condor, 45 DTE in, 0.30-delta shorts / 0.16-delta wings, out at 15 DTE — NIFTY.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (15:00) on the first session a monthly is ENTRY_DTE ± DTE_WINDOW (45 ± 3)
            days away, when flat: buy the WING_DELTA (0.16) call and put, sell the SHORT_DELTA (0.30)
            call and put of that monthly, 1 each.
    Exits : profit ≥ TP_PCT (50) % of the net credit (target), loss ≥ SL_PCT (100) % of it (stop) —
            pos_options.walk on 1-min bars, realistic fills; otherwise EXIT_TIME (15:00) on the last
            session with ≥ EXIT_DTE (15) calendar days left.

Data: next monthly via far_month.py (options lake once current, the Dhan far-month lake before,
Black-76 estimates for minutes a strike has no print); est_pct per trade. Strikes by delta from the
same model (far_month.strike_for_delta).

    python backtest.py 2021-10-01 2026-10-30
"""
import datetime
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import far_month as fm                        # noqa: E402
import fut_common as fc                       # noqa: E402
import pos_options as po                      # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'monthly_iron_condor_45dte_30d_short_16d_wings_exit_15dte'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:00')
    entry_dte: int = int(os.environ.get('ENTRY_DTE', 45))
    dte_window: int = int(os.environ.get('DTE_WINDOW', 3))
    short_delta: float = float(os.environ.get('SHORT_DELTA', 0.3))
    wing_delta: float = float(os.environ.get('WING_DELTA', 0.16))
    tp_pct: float = float(os.environ.get('TP_PCT', 50))
    sl_pct: float = float(os.environ.get('SL_PCT', 100))
    exit_dte: int = int(os.environ.get('EXIT_DTE', 15))
    exit_time: str = os.environ.get('EXIT_TIME', '15:00')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=10), end + datetime.timedelta(days=60))
    fm.setup(days)
    trades, free_from = [], start
    for E in fm.monthly_expiries(days):
        win = [d for d in days if abs((E - d).days - cfg.entry_dte) <= cfg.dte_window and d >= free_from and start <= d <= end and d.weekday() < 5]
        if not win:
            continue
        d = win[0]
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        xd = [x for x in days if (E - x).days >= cfg.exit_dte and pd.Timestamp(f'{x} {cfg.exit_time}') in fm.SPOT.index]
        t_end = pd.Timestamp(f'{xd[-1]} {cfg.exit_time}')
        if xd[-1] >= days[-1] or t_end <= ts:
            continue
        legs, entry, est0 = {}, {}, 0
        for n, dl, typ, sg in (('LC', cfg.wing_delta, 'CE', 1), ('LP', cfg.wing_delta, 'PE', 1), ('SC', cfg.short_delta, 'CE', -1), ('SP', cfg.short_delta, 'PE', -1)):
            K, _, _ = fm.strike_for_delta(d, E, ts, dl, typ)
            px, est = fm.quote(d, E, K, typ, ts) if K else (None, None)
            if px is None:
                break
            legs[n] = (f'{po.prefix(E)}{K}{typ}', sg)
            entry[n] = px
            est0 += bool(est)
        if len(legs) < 4:
            print(f'  skipped {d}: a strike has no price'); continue
        credit = sum(-sg * entry[n] for n, (_, sg) in legs.items())
        if credit <= 0:
            print(f'  skipped {d}: no net credit'); continue
        r = po.walk(legs, entry, ts, t_end, stop_value=credit * (1 + cfg.sl_pct / 100), target_value=credit * (1 - cfg.tp_pct / 100),
                    time_reason=f'{cfg.exit_dte} DTE exit')
        if r is None:
            print(f'  skipped {d}: exit could not be priced'); continue
        held = [fm.EST[(x, s)][(fm.EST[(x, s)].index >= ts) & (fm.EST[(x, s)].index <= r['exit_ts'])]
                for x in po.sessions(d, r['exit_ts'].date()) for s, _ in legs.values() if (x, s) in fm.EST]
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(-sg * (entry[n] - r['exit_px'][n]) for n, (_, sg) in legs.items()) * qty
        sell = sum(entry[n] if sg < 0 else r['exit_px'][n] for n, (_, sg) in legs.items()) * qty
        buy = sum(r['exit_px'][n] if sg < 0 else entry[n] for n, (_, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], expiry=E,
                           strikes='/'.join(s[len(po.prefix(E)):] for s, _ in legs.values()), qty=qty, orders=8,
                           entry_px=round(credit, 2), exit_px=round(sum(-sg * r['exit_px'][n] for n, (_, sg) in legs.items()), 2),
                           entry_est_legs=est0, est_pct=round(100 * float(pd.concat(held).mean()), 1) if held else np.nan,
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
        free_from = r['exit_ts'].date() + datetime.timedelta(days=1)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period, note='next-monthly legs partly model-priced, see est_pct')
