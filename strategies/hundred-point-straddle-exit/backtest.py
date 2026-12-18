"""Monthly ATM short straddle with a 100-point per-leg stop / target, joint exit — NIFTY intraday.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (09:17) sell the call and put at the strike nearest the near-month future, current MONTHLY expiry
            (the future's series), 1 each; no chain by ENTRY_DEADLINE (09:18) → no trade.
    Exits : either leg POINTS (100) above its fill → both close ("leg stop"); either leg 100 below its fill → both close
            ("leg target"); the trigger leg at its level (or the worse / better open), the other at that minute's close.
            EXIT_TIME 14:55.

The current monthly comes from far_month.chain_day (options lake, or Dhan MONTH/1 where the lake lacks it).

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
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'short_straddle_point_sl_target_joint_exit'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:17')
    entry_deadline: str = os.environ.get('ENTRY_DEADLINE', '09:18')
    points: float = float(os.environ.get('POINTS', 100))
    exit_time: str = os.environ.get('EXIT_TIME', '14:55')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=5), end + datetime.timedelta(days=45))
    monthly = fm.monthly_expiries(days)
    f1 = fc.load('NIFTY_F1')
    trades = []
    for d in [x for x in days if start <= x <= end and x.weekday() < 5]:
        E = next((m for m in monthly if m >= d), None)
        ch = fm.chain_day(d, E) if E else pd.DataFrame()
        if ch.empty:
            continue
        t0, t1, t_end = (pd.Timestamp(f'{d} {x}') for x in (cfg.entry_time, cfg.entry_deadline, cfg.exit_time))
        F, _ = fc.price_at(f1, t0)
        at = ch[(ch.index >= t0) & (ch.index <= t1)]
        if F is None or at.empty:
            continue
        ts = at.index.min()
        ks = sorted(set(at[at.index == ts].strike))
        k = min(ks, key=lambda x: abs(x - F))
        rows = {t: ch[(ch.strike == k) & (ch.typ == t)][['Open', 'High', 'Low', 'Close']] for t in ('CE', 'PE')}
        if any(r[r.index == ts].empty for r in rows.values()):
            continue
        e = {t: float(r.loc[ts].Open) for t, r in rows.items()}
        idx = pd.date_range(ts, t_end - pd.Timedelta(minutes=1), freq='1min')
        cols = {t: r.reindex(idx).ffill().fillna(e[t]) for t, r in rows.items()}
        out = None
        for i, t in enumerate(idx):
            for typ, other in (('CE', 'PE'), ('PE', 'CE')):
                c = cols[typ]
                if c.High.iloc[i] >= e[typ] + cfg.points:
                    out = (t, {typ: max(e[typ] + cfg.points, c.Open.iloc[i]), other: cols[other].Close.iloc[i]}, 'leg stop'); break
                if c.Low.iloc[i] <= e[typ] - cfg.points:
                    out = (t, {typ: min(e[typ] - cfg.points, c.Open.iloc[i]), other: cols[other].Close.iloc[i]}, 'leg target'); break
            if out:
                break
        if out is None:
            out = (t_end, {t: float(cols[t].Close.iloc[-1]) for t in cols}, 'time')
        xt, x, why = out
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(e[t] - x[t] for t in e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sum(e.values()) * qty, buy=sum(x.values()) * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='short', exit_reason=why, expiry=E, strike=k, qty=qty, orders=4,
                           entry_px=round(sum(e.values()), 2), exit_px=round(sum(x.values()), 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
