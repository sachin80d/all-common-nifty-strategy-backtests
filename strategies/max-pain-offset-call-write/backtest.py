"""Max-pain-buffered monthly call writing — NIFTY current monthly, held to expiry.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (15:00) on the first session with ≤ ENTRY_CAL_DTE (15) and ≥ MIN_DTE (3) calendar days to the
            monthly expiry, once per monthly. Max pain from that monthly's OI over the ATM ± STRIKES_EACH_SIDE (12)
            strikes as of that moment (then frozen). Sell the call at the first strike ≥ max pain × (1 + BUFFER_PCT 5 %);
            WRITE_PUTS (off) would also sell the put at the first strike ≤ max pain × (1 − 5 %). 1 each.
    Stop  : STOP_MULT (0 = none). Exit: EXIT_TIME (15:15) on the monthly expiry day.

Options: far_month.py (options lake / Dhan MONTH/1 for the current monthly; Black-76 estimates where a strike
has no print — call_est flags estimated prices).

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
import far_month as fm                        # noqa: E402
import fut_common as fc                       # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'max_pain_buffered_call_writing_monthly'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:00')
    entry_cal_dte: int = int(os.environ.get('ENTRY_CAL_DTE', 15))
    min_dte: int = int(os.environ.get('MIN_DTE', 3))
    strikes_each_side: int = int(os.environ.get('STRIKES_EACH_SIDE', 12))
    buffer_pct: float = float(os.environ.get('BUFFER_PCT', 5.0))
    write_puts: bool = os.environ.get('WRITE_PUTS', '0') == '1'
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def max_pain(ch, ts, spot, n):
    at = ch[ch.index < ts]
    if at.empty or 'OI' not in at:
        return None
    at = at[at.index == at.index.max()]
    ks = sorted(k for k in set(at.strike) if abs(k - spot) <= n * 50)
    if len(ks) < 3:
        return None
    ce = np.array([at[(at.strike == k) & (at.typ == 'CE')].OI.sum() for k in ks], float)
    pe = np.array([at[(at.strike == k) & (at.typ == 'PE')].OI.sum() for k in ks], float)
    a = np.array(ks, float)
    loss = [(ce * np.maximum(s - a, 0) + pe * np.maximum(a - s, 0)).sum() for s in a]
    return float(a[int(np.argmin(loss))])


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=40), end + datetime.timedelta(days=45))
    fm.setup(days)
    spot = fc.load('NIFTY')
    trades = []
    for E in fm.monthly_expiries(days):
        win = [d for d in days if cfg.min_dte <= (E - d).days <= cfg.entry_cal_dte and d.weekday() < 5 and start <= d <= end]
        if not win:
            continue
        d = win[0]
        xd = max(x for x in days if x <= E and x.weekday() < 5)
        ts, tx = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{xd} {cfg.exit_time}')
        S = spot[spot.index < ts].Close.iloc[-1]
        mp = max_pain(fm.chain_day(d, E), ts, S, cfg.strikes_each_side)
        if mp is None:
            print(f'  skipped {d}: no OI'); continue
        legs = [('CE', int(np.ceil(mp * (1 + cfg.buffer_pct / 100) / 50) * 50))]
        if cfg.write_puts:
            legs.append(('PE', int(np.floor(mp * (1 - cfg.buffer_pct / 100) / 50) * 50)))
        e, x, est = {}, {}, False
        for typ, k in legs:
            e[typ], a = fm.quote(d, E, k, typ, ts)
            x[typ], b = fm.quote(xd, E, k, typ, tx)
            est = est or bool(a) or bool(b)
        if None in e.values() or None in x.values():
            print(f'  skipped {d}: no price'); continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(e[t] - x[t] for t in e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sum(e.values()) * qty, buy=sum(x.values()) * qty, orders=2 * len(legs), qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=tx, side='short', exit_reason='monthly expiry', expiry=E, max_pain=mp,
                           call_strike=legs[0][1], qty=qty, orders=2 * len(legs), entry_px=round(sum(e.values()), 2), exit_px=round(sum(x.values()), 2),
                           call_est=est, gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
                           margin=140_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
