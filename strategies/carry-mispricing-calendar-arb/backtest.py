"""Futures calendar spread vs fair carry — NIFTY near / next month, one trade per near-month series.

Rules (defaults in strategy.json):
    Measure: once a day: spread = next − near; fair = near × (RATE_PCT 6.5 − DIV_YIELD_PCT 0) % × (days between the two
            expiries) / 365; mispricing = spread − fair; threshold = THRESHOLD_PCT (0.15) % of near.
    Entry : mispricing > threshold → sell next, buy near; < −threshold → buy next, sell near; only while more than
            EXIT_SESSIONS_BEFORE_EXPIRY (1) sessions remain to the near expiry; one trade per near series.
    Exit  : the first day the mispricing is back within EXIT_BAND_PCT (0) % of fair → "back to fair"; else 1 session before
            the near expiry → "pre-expiry exit". Both legs together.

Prices: the NSE bhavcopy's daily closes of the near and next futures (our 1-min next-month series starts Aug 2026), so
the daily check is at the 15:30 close rather than the source's 15:15. Costs: 4 futures orders a trade.

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import os
import sys
from dataclasses import dataclass

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
from nse_fo_bhavcopy import load_day          # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'futures_calendar_spread_fair_value_arb'
    check_time: str = os.environ.get('CHECK_TIME', '15:15')
    rate_pct: float = float(os.environ.get('RATE_PCT', 6.5))
    div_yield_pct: float = float(os.environ.get('DIV_YIELD_PCT', 0.0))
    threshold_pct: float = float(os.environ.get('THRESHOLD_PCT', 0.15))
    exit_band_pct: float = float(os.environ.get('EXIT_BAND_PCT', 0.0))
    exit_sessions_before_expiry: int = int(os.environ.get('EXIT_SESSIONS_BEFORE_EXPIRY', 1))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def curve(d):
    b = load_day(d)
    if b is None:
        return None
    f = b[b.kind == 'FUT'].sort_values('expiry')
    if len(f) < 2:
        return None
    return dict(near=float(f.close.iloc[0]), nxt=float(f.close.iloc[1]), e1=f.expiry.iloc[0], e2=f.expiry.iloc[1])


def run_period(cfg, start, end):
    days, d = [], start
    while d <= end + datetime.timedelta(days=40):
        c = curve(d) if d.weekday() < 5 else None
        if c:
            days.append((d, c))
        d += datetime.timedelta(days=1)
    trades, done, i = [], set(), 0
    while i < len(days):
        d, c = days[i]
        if d > end:
            break
        sess_left = sum(1 for x, cc in days if d < x <= c['e1'])
        fair = c['near'] * (cfg.rate_pct - cfg.div_yield_pct) / 100 * (c['e2'] - c['e1']).days / 365
        mis = (c['nxt'] - c['near']) - fair
        th = cfg.threshold_pct / 100 * c['near']
        if c['e1'] in done or sess_left <= cfg.exit_sessions_before_expiry or abs(mis) <= th:
            i += 1; continue
        side = -1 if mis > 0 else 1                    # side of the NEXT-month leg
        done.add(c['e1'])
        out = None
        for j in range(i + 1, len(days)):
            x, cx = days[j]
            if cx['e1'] != c['e1']:
                break
            m2 = (cx['nxt'] - cx['near']) - cx['near'] * (cfg.rate_pct - cfg.div_yield_pct) / 100 * (cx['e2'] - cx['e1']).days / 365
            left = sum(1 for y, _ in days if x < y <= c['e1'])
            if (m2 <= cfg.exit_band_pct / 100 * cx['near']) if side < 0 else (m2 >= -cfg.exit_band_pct / 100 * cx['near']):
                out = (j, 'back to fair'); break
            if left <= cfg.exit_sessions_before_expiry:
                out = (j, 'pre-expiry exit'); break
        if out is None:
            i += 1; continue
        j, why = out
        x, cx = days[j]
        qty = fc.lot(d, cfg.lot_mode)
        gross = (side * (cx['nxt'] - c['nxt']) - side * (cx['near'] - c['near'])) * qty
        sell = (c['nxt'] if side < 0 else cx['nxt']) + (cx['near'] if side < 0 else c['near'])
        buy = (cx['nxt'] if side < 0 else c['nxt']) + (c['near'] if side < 0 else cx['near'])
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell * qty, buy=buy * qty, orders=4, qty=qty, kind='future')
        trades.append(dict(date=d, entry_time=pd.Timestamp(f'{d} {cfg.check_time}'), exit_time=pd.Timestamp(f'{x} {cfg.check_time}'),
                           side='short next' if side < 0 else 'long next', exit_reason=why, mispricing=round(mis, 2), qty=qty, orders=4,
                           entry_px=round(c['nxt'] - c['near'], 2), exit_px=round(cx['nxt'] - cx['near'], 2), gross_pnl=round(gross, 2),
                           slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=60_000))
        i = j + 1
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
