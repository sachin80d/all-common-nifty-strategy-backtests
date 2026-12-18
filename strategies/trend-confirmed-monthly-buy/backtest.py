"""Trend-filtered monthly long option — NIFTY, the current monthly, ~12 days before expiry.

Rules (defaults in strategy.json):
    Window: once per monthly — the first session with the monthly ≤ DAYS_BEFORE_EXPIRY (12) and ≥ MIN_DTE (3) calendar days away.
    Entry : ENTRY_TIME (09:20), with daily NIFTY_F1 indicators as of the previous close: close > EMA(TREND_EMA 200), EMA(20) > EMA(50),
            RSI(14) in BULL_RSI_LO..HI (40-75) → buy the ATM call; close < EMA200, EMA20 < EMA50, RSI in 25..60 → the ATM put
            (OTM_PCT 0). 1 lot, the monthly.
    Exits : premium down SL_PCT (45) % / up TGT_PCT (100) % (pos_options.walk); else EXIT_TIME (15:15) on expiry day.

Options: far_month.py (current monthly from the options lake / Dhan MONTH/1).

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
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'trend_filtered_monthly_long_option'
    days_before_expiry: int = int(os.environ.get('DAYS_BEFORE_EXPIRY', 12))
    min_dte: int = int(os.environ.get('MIN_DTE', 3))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    sl_pct: float = float(os.environ.get('SL_PCT', 45))
    tgt_pct: float = float(os.environ.get('TGT_PCT', 100))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=40), end + datetime.timedelta(days=45))
    fm.setup(days)
    adj, _ = fc.load_adjusted()
    dd = ta.daily(adj)
    dd.index = dd.index.date
    e200, e20, e50, rsi = ta.ema(dd.Close, 200), ta.ema(dd.Close, 20), ta.ema(dd.Close, 50), ta.rsi(dd.Close)
    trades = []
    for E in fm.monthly_expiries(days):
        win = [d for d in days if cfg.min_dte <= (E - d).days <= cfg.days_before_expiry and d.weekday() < 5 and start <= d <= end]
        if not win:
            continue
        d = win[0]
        prev = [x for x in dd.index if x < d]
        if not prev:
            continue
        p = prev[-1]
        c = dd.Close[p]
        bull = c > e200[p] and e20[p] > e50[p] and 40 <= rsi[p] <= 75
        bear = c < e200[p] and e20[p] < e50[p] and 25 <= rsi[p] <= 60
        if not (bull or bear):
            continue
        typ = 'CE' if bull else 'PE'
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        ch = fm.chain_day(d, E)
        ms = fm.minute_state(ch, d, E) if not ch.empty else None
        F = ms.F.get(ts - pd.Timedelta(minutes=1)) if ms is not None else None
        if F is None or F != F:
            continue
        K = int(round(F / 50) * 50)
        e, _ = fm.quote(d, E, K, typ, ts)
        if e is None:
            continue
        s = f'{po.prefix(E)}{K}{typ}'
        fm.CTX[s] = E
        xd = max(x for x in days if x <= E and x.weekday() < 5)
        r = po.walk({'O': (s, 1)}, {'O': e}, ts, pd.Timestamp(f'{xd} {cfg.exit_time}'), stop_value=-e * (1 - cfg.sl_pct / 100),
                    target_value=-e * (1 + cfg.tgt_pct / 100), stop_reason='premium stop', target_reason='premium target', time_reason='expiry')
        if r is None:
            continue
        xp = r['exit_px']['O']
        qty = fc.lot(d, cfg.lot_mode)
        gross = (xp - e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='long', exit_reason=r['reason'], symbol=s, qty=qty, orders=2,
                           entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
