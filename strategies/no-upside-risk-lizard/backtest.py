"""Jade lizard (credit ≥ the call spread's width) — NIFTY monthly, positional.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (09:30) on the first session with the monthly ≤ ENTRY_DTE (14) calendar days away: sell the put with |delta| nearest
            PUT_DELTA (0.2) and the call nearest CALL_DELTA (0.3), and buy the call at the narrowest width MIN_CALL_WIDTH..MAX_CALL_WIDTH
            (100-300) above the short call for which credit = short put + short call − long call ≥ the width. None → no trade. 1 each.
    Exits : TARGET_PCT (50) % of the credit captured, loss STOP_X_CREDIT (2) × the credit (pos_options.walk, realistic fills); else
            EXIT_TIME (15:15) EXIT_DTE (2) calendar days before the expiry (the session before if that is a holiday).

Options: far_month.py (current monthly from the options lake / Dhan MONTH/1; deltas from far_month.strike_for_delta).

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import os
import sys
from dataclasses import dataclass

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
    name: str = 'jade_lizard_nifty_credit_exceeds_call_width'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:30')
    entry_dte: int = int(os.environ.get('ENTRY_DTE', 14))
    put_delta: float = float(os.environ.get('PUT_DELTA', 0.2))
    call_delta: float = float(os.environ.get('CALL_DELTA', 0.3))
    min_call_width: int = int(os.environ.get('MIN_CALL_WIDTH', 100))
    max_call_width: int = int(os.environ.get('MAX_CALL_WIDTH', 300))
    target_pct: float = float(os.environ.get('TARGET_PCT', 50))
    stop_x_credit: float = float(os.environ.get('STOP_X_CREDIT', 2.0))
    exit_dte: int = int(os.environ.get('EXIT_DTE', 2))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=40), end + datetime.timedelta(days=45))
    fm.setup(days)
    trades = []
    for E in fm.monthly_expiries(days):
        win = [d for d in days if 0 < (E - d).days <= cfg.entry_dte and d.weekday() < 5 and start <= d <= end]
        if not win:
            continue
        d = win[0]
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        kp, _, _ = fm.strike_for_delta(d, E, ts, cfg.put_delta, 'PE')
        kc, _, _ = fm.strike_for_delta(d, E, ts, cfg.call_delta, 'CE')
        if kp is None or kc is None:
            continue
        sp, _ = fm.quote(d, E, kp, 'PE', ts)
        sc, _ = fm.quote(d, E, kc, 'CE', ts)
        if sp is None or sc is None:
            continue
        pick = None
        for w in range(cfg.min_call_width, cfg.max_call_width + 1, 50):
            lc, _ = fm.quote(d, E, kc + w, 'CE', ts)
            if lc is not None and sp + sc - lc >= w:
                pick = (w, lc); break
        if pick is None:
            continue
        w, lc = pick
        p = po.prefix(E)
        legs = {'SP': (f'{p}{kp}PE', -1), 'SC': (f'{p}{kc}CE', -1), 'LC': (f'{p}{kc + w}CE', 1)}
        for s, _ in legs.values():
            fm.CTX[s] = E
        entry = {'SP': sp, 'SC': sc, 'LC': lc}
        credit = sp + sc - lc
        xday = max(x for x in days if x <= E - datetime.timedelta(days=cfg.exit_dte) and x.weekday() < 5)
        if xday <= d:
            continue
        r = po.walk(legs, entry, ts, pd.Timestamp(f'{xday} {cfg.exit_time}'), stop_value=credit * (1 + cfg.stop_x_credit),
                    target_value=credit * (1 - cfg.target_pct / 100), time_reason=f'{cfg.exit_dte} DTE exit')
        if r is None:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(-sg * (entry[n] - r['exit_px'][n]) for n, (_, sg) in legs.items()) * qty
        sell = sum(entry[n] if sg < 0 else r['exit_px'][n] for n, (_, sg) in legs.items()) * qty
        buy = sum(r['exit_px'][n] if sg < 0 else entry[n] for n, (_, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=6, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], expiry=E, put_strike=kp,
                           call_strike=kc, call_width=w, qty=qty, orders=6, entry_px=round(credit, 2),
                           exit_px=round(sum(-sg * r['exit_px'][n] for n, (_, sg) in legs.items()), 2), gross_pnl=round(gross, 2),
                           slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
