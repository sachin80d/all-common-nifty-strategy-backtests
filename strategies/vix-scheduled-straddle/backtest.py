"""VIX-regime-routed straddle: entry time and points stop by yesterday's VIX — NIFTY intraday.

Rules (defaults in strategy.json):
    Regime: previous India VIX close < VIX_LOW (12) → enter ENTRY_LOW (10:45), stop SL_POINTS_LOW (20); < VIX_HIGH (16) →
            ENTRY_MID (11:45), 60; else ENTRY_HIGH (12:45), 60. SKIP_WEEKDAY none.
    Entry : sell the ATM call and put of the nearest weekly, 1 each.
    Stop  : call + put cost the regime's SL points more than the premium sold → both close, at that level (or the open on a
            gap); combined value read at each minute's open and close. Exit: EXIT_TIME 15:15.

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
    name: str = 'vix_regime_routed_straddle_entry_time_points_sl'
    vix_low: float = float(os.environ.get('VIX_LOW', 12))
    vix_high: float = float(os.environ.get('VIX_HIGH', 16))
    entry_low: str = os.environ.get('ENTRY_LOW', '10:45')
    entry_mid: str = os.environ.get('ENTRY_MID', '11:45')
    entry_high: str = os.environ.get('ENTRY_HIGH', '12:45')
    sl_points_low: float = float(os.environ.get('SL_POINTS_LOW', 20))
    sl_points_mid: float = float(os.environ.get('SL_POINTS_MID', 60))
    sl_points_high: float = float(os.environ.get('SL_POINTS_HIGH', 60))
    skip_weekday: str = os.environ.get('SKIP_WEEKDAY', 'none')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    trades = []
    for d in io.sessions(start, end):
        if cfg.skip_weekday != 'none' and d.strftime('%a') == cfg.skip_weekday[:3]:
            continue
        pv = vc[vc.index < d]
        if pv.empty:
            continue
        v = pv.iloc[-1]
        t_in, sl = (cfg.entry_low, cfg.sl_points_low) if v < cfg.vix_low else (cfg.entry_mid, cfg.sl_points_mid) if v < cfg.vix_high else (cfg.entry_high, cfg.sl_points_high)
        day = io.Day(d)
        t0, t_end = pd.Timestamp(f'{d} {t_in}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        k = day.atm(t0) if day.ok else None
        if k is None:
            continue
        s = {c: day.sym(k, c) for c in ('CE', 'PE')}
        e = {c: day.at(s[c], t0) for c in s}
        if None in e.values():
            continue
        C = sum(e.values())
        idx = pd.date_range(t0, t_end - pd.Timedelta(minutes=1), freq='1min')
        cols = {c: day.bars(s[c]).reindex(idx).ffill().fillna(e[c]) for c in s}
        out = None
        for i, ts in enumerate(idx):
            for f in ('Open', 'Close'):
                val = cols['CE'][f].iloc[i] + cols['PE'][f].iloc[i]
                if val >= C + sl:
                    out = (ts, C + sl if f == 'Close' else val, f'{sl:g}-point stop'); break
            if out:
                break
        if out is None:
            out = (t_end, sum(io.price_at_or_before(day.bars(s[c]), t_end) or e[c] for c in s), 'time')
        xt, X, why = out
        qty = fc.lot(d, cfg.lot_mode)
        gross = (C - X) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=C * qty, buy=X * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=t0, exit_time=xt, side='short', exit_reason=why, strike=k, vix_prev=v, qty=qty, orders=4,
                           entry_px=round(C, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
