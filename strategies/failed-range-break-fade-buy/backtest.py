"""Opening-range fade with RSI (or volume breakout) — NIFTY intraday ATM option buy.

Rules (defaults in strategy.json; MODE fade):
    Range : NIFTY_F1 high / low over the first OR_MINUTES (15).
    Bars  : BAR_MINUTES (5) bars from the range end to LAST_ENTRY (14:45); RSI(RSI_N 14) of closes, warm from earlier sessions.
    Entry : fade — a bar trading below the range low but closing back above it with RSI ≤ RSI_OS (35) buys the ATM
            call; above the high and closing back below with RSI ≥ RSI_OB (65) buys the ATM put. ('breakout' — a close
            beyond the range on volume ≥ VOL_MULT × the last VOL_BARS bars' average, with the move.) Nearest expiry with
            ≥ MIN_DTE (1) day, 1 lot, at the signal bar's close (the next minute's open).
    Exits : trade down STOP_RS (₹500) / up TARGET_RS (₹1,000), at that level or the worse / better open; EXIT_TIME
            15:14. Re-entry on the next signal until the day's realised loss reaches DAILY_LOSS_RS (₹1,000) or MAX_TRADES (3).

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
    name: str = 'opening_range_fade_rsi_or_volume_breakout'
    or_minutes: int = int(os.environ.get('OR_MINUTES', 15))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    mode: str = os.environ.get('MODE', 'fade')
    rsi_n: int = int(os.environ.get('RSI_N', 14))
    rsi_os: float = float(os.environ.get('RSI_OS', 35))
    rsi_ob: float = float(os.environ.get('RSI_OB', 65))
    vol_mult: float = float(os.environ.get('VOL_MULT', 1.2))
    vol_bars: int = int(os.environ.get('VOL_BARS', 10))
    min_dte: int = int(os.environ.get('MIN_DTE', 1))
    stop_rs: float = float(os.environ.get('STOP_RS', 500))
    target_rs: float = float(os.environ.get('TARGET_RS', 1000))
    daily_loss_rs: float = float(os.environ.get('DAILY_LOSS_RS', 1000))
    max_trades: int = int(os.environ.get('MAX_TRADES', 3))
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    exit_time: str = os.environ.get('EXIT_TIME', '15:14')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start - datetime.timedelta(days=10)) & (f1.index.date <= end)]
    b = fc.session_bars(f1, cfg.bar_minutes)
    b['rsi'] = ta.rsi(b.Close, cfg.rsi_n)
    b['vavg'] = b.Volume.rolling(cfg.vol_bars).mean().shift()
    trades = []
    for d in io.sessions(start, end):
        g = f1[f1.index.date == d]
        t_or = pd.Timestamp(f'{d} 09:15') + pd.Timedelta(minutes=cfg.or_minutes)
        r = g[g.index < t_or]
        if r.empty:
            continue
        hi, lo = r.High.max(), r.Low.min()
        bd = b[(b.index.date == d) & (b.index >= t_or) & (b.close_ts <= pd.Timestamp(f'{d} {cfg.last_entry}'))]
        day = io.Day(d, min_dte=cfg.min_dte)
        if not day.ok:
            continue
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        qty = fc.lot(d, cfg.lot_mode)
        busy, n, lost = None, 0, 0.0
        for _, x in bd.iterrows():
            if n >= cfg.max_trades or lost >= cfg.daily_loss_rs or (busy is not None and x.close_ts < busy):
                continue
            if cfg.mode == 'fade':
                typ = 'CE' if (x.Low < lo and x.Close > lo and x.rsi <= cfg.rsi_os) else 'PE' if (x.High > hi and x.Close < hi and x.rsi >= cfg.rsi_ob) else None
            else:
                big = x.Volume >= cfg.vol_mult * x.vavg
                typ = 'CE' if (x.Close > hi and big) else 'PE' if (x.Close < lo and big) else None
            if typ is None:
                continue
            k = day.atm(x.close_ts)
            s = day.sym(k, typ) if k else None
            e = day.at(s, x.close_ts) if s else None
            if e is None:
                continue
            ob = day.bars(s)
            st = io.long_leg_exit(ob, e, x.close_ts, t_end, e - cfg.stop_rs / qty)
            w = ob[(ob.index >= x.close_ts) & (ob.index < t_end)]
            h = w[w.High >= e + cfg.target_rs / qty]
            tg = (max(e + cfg.target_rs / qty, float(h.Open.iloc[0])), h.index[0]) if len(h) else None
            if st and (tg is None or st[1] <= tg[1]):
                xp, xt, why = st[0], st[1], 'stop'
            elif tg:
                xp, xt, why = tg[0], tg[1], 'target'
            else:
                xp, xt, why = io.price_at_or_before(ob, t_end), t_end, 'time'
            gross = (xp - e) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=x.close_ts, exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty, orders=2,
                               entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
            n += 1
            lost += max(0.0, -gross)
            busy = xt + pd.Timedelta(minutes=1)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
