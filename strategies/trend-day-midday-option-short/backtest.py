"""Midday trend-day: sell the opposite ATM option — NIFTY intraday.

Rules (defaults in strategy.json; the index = the near-month future):
    ATR5  : mean daily high − low of the 5 sessions before today.
    Window: 5-min bars starting WINDOW_START..WINDOW_END (11:00-13:30); one entry a session.
    Wide  : session range so far > RANGE_ATR_MULT (1) × ATR5.
    Bull  : bar close in the top OUTER_PCT (15) % of the session range, above VWAP, and ≥ 2 of
            {close > yesterday's floor-pivot R1, gap-up open, close − VWAP > VWAP_CONFLUENCE_ATR (0.35) × ATR5}.
    Bear  : close in the bottom 15 % and below VWAP.
    Entry : ENTRY_DELAY_S (120 s) after the bar closes, sell 1 ATM weekly put on a bull bar, call on a bear one.
    Exits : the future crossing the flagged bar's VWAP against the trade (1-min bar, option sold back at
            the next minute's open); a later 5-min bar closing having given back ≥ RETRACE_PCT (70) % of
            the session move (open → extreme); the option loss reaching MAX_LOSS_PER_LOT (₹5,500), filled
            at that level or the worse open; EXIT_TIME (15:15).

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
import intra_options as io                    # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'midday_trend_day_sell_opposite_atm'
    window_start: str = os.environ.get('WINDOW_START', '11:00')
    window_end: str = os.environ.get('WINDOW_END', '13:30')
    outer_pct: float = float(os.environ.get('OUTER_PCT', 15))
    range_atr_mult: float = float(os.environ.get('RANGE_ATR_MULT', 1.0))
    vwap_confluence_atr: float = float(os.environ.get('VWAP_CONFLUENCE_ATR', 0.35))
    entry_delay_s: int = int(os.environ.get('ENTRY_DELAY_S', 120))
    retrace_pct: float = float(os.environ.get('RETRACE_PCT', 70))
    max_loss_per_lot: float = float(os.environ.get('MAX_LOSS_PER_LOT', 5500))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start - datetime.timedelta(days=15)) & (f1.index.date <= end)]
    dd = ta.daily(f1)
    atr5 = (dd.High - dd.Low).rolling(5).mean().shift()
    piv = ta.pivots(dd)
    atr5.index, piv.index = atr5.index.date, piv.index.date
    vw = ta.vwap(f1)
    trades, skips = [], {}
    w0, w1 = datetime.time.fromisoformat(cfg.window_start), datetime.time.fromisoformat(cfg.window_end)
    for d in io.sessions(start, end):
        g = f1[f1.index.date == d]
        a = atr5.get(d)
        if len(g) < 100 or a is None or not a == a:
            continue
        b5 = fc.session_bars(g, 5)
        sig = None
        for t, r in b5.iterrows():
            if not w0 <= t.time() <= w1:
                continue
            so = g[g.index < r.close_ts]
            hi, lo = so.High.max(), so.Low.min()
            if hi - lo <= cfg.range_atr_mult * a:
                continue
            v = float(vw[vw.index < r.close_ts].iloc[-1])
            pos = (r.Close - lo) / (hi - lo) * 100
            if pos >= 100 - cfg.outer_pct and r.Close > v:
                conf = int(r.Close > piv.R1[d]) + int(g.Open.iloc[0] > piv.PDC[d]) + int(r.Close - v > cfg.vwap_confluence_atr * a)
                if conf >= 2:
                    sig = (1, r.close_ts, v); break
            if pos <= cfg.outer_pct and r.Close < v:
                sig = (-1, r.close_ts, v); break
        if sig is None:
            continue
        side, ct, v = sig
        ts = ct + pd.Timedelta(seconds=cfg.entry_delay_s)
        day = io.Day(d)
        k = day.atm(ts) if day.ok else None
        if k is None:
            skips['no chain'] = skips.get('no chain', 0) + 1; continue
        typ = 'PE' if side > 0 else 'CE'
        s = day.sym(k, typ)
        ob = day.bars(s)
        e = day.at(s, ts)
        if e is None:
            skips['no price'] = skips.get('no price', 0) + 1; continue
        qty = fc.lot(d, cfg.lot_mode)
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        lvl = e + cfg.max_loss_per_lot / qty
        ex = []
        ml = io.short_leg_exit(ob, e, ts, t_end, lvl)
        if ml:
            ex.append((ml[1], ml[0], 'max_loss'))
        fw = g[(g.index >= ts) & (g.index < t_end)]
        vs = fw[(fw.Low < v) if side > 0 else (fw.High > v)]
        if len(vs):
            t2 = vs.index[0] + pd.Timedelta(minutes=1)
            ex.append((t2, io.price_at_or_before(ob, min(t2, t_end)), 'vwap stop'))
        o0 = g.Open.iloc[0]
        for t, r in b5[b5.close_ts > ts].iterrows():
            if r.close_ts >= t_end:
                break
            so = g[g.index < r.close_ts]
            ext = so.High.max() if side > 0 else so.Low.min()
            move = (ext - o0) * side
            if move > 0 and (ext - r.Close) * side >= cfg.retrace_pct / 100 * move:
                ex.append((r.close_ts, io.price_at_or_before(ob, r.close_ts), 'premise failed')); break
        ex = [x for x in ex if x[1] is not None]
        xt, xp, why = min(ex, key=lambda x: x[0]) if ex else (t_end, io.price_at_or_before(ob, t_end), 'time')
        gross = (e - xp) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=e * qty, buy=xp * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='short', exit_reason=why, symbol=s, qty=qty, orders=2,
                           entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                           taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    if skips:
        print('  skipped:', skips)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
