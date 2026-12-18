"""1-min EMA 9 / RSI 60-40 / MACD-histogram state switch → buy the ATM option, ±20 / 40-point exits — NIFTY weekly options, intraday.

Rules (defaults in strategy.json): 1-min bars of the back-adjusted rolled future, continuous; EMA(EMA_N 9), Wilder
RSI(RSI_N 14), MACD(12, 26, 9) histogram. On a 1-min close ENTRY_START..ENTRY_END (09:20..15:00) where the long state (close > EMA, RSI >
RSI_LONG 60, histogram > 0) switches on after a bar where it was not all true, buy 1 lot of the ATM call (nearest weekly, strike nearest
the parity forward) at that close; the short state (close < EMA, RSI < 40, histogram < 0) buys the ATM put. An ATM option ≤ 20 is skipped.
Stop: SL_POINTS (20) below entry; target: TARGET_POINTS (40) above (the level, or the worse / better open). An open trade closes at a
minute's close where the session's closed P&L plus its own ≤ −DAILY_LOSS_RS (5,000); no new trade once closed P&L ≤ −5,000. One at a
time, ≤ MAX_TRADES (6) a session; EXIT_TIME 15:15.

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
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'ema9_rsi_macd_1min_option_scalp'
    ema_n: int = int(os.environ.get('EMA_N', 9))
    rsi_n: int = int(os.environ.get('RSI_N', 14))
    rsi_long: float = float(os.environ.get('RSI_LONG', 60))
    rsi_short: float = float(os.environ.get('RSI_SHORT', 40))
    macd_fast: int = int(os.environ.get('MACD_FAST', 12))
    macd_slow: int = int(os.environ.get('MACD_SLOW', 26))
    macd_signal: int = int(os.environ.get('MACD_SIGNAL', 9))
    sl_points: float = float(os.environ.get('SL_POINTS', 20))
    target_points: float = float(os.environ.get('TARGET_POINTS', 40))
    entry_start: str = os.environ.get('ENTRY_START', '09:20')
    entry_end: str = os.environ.get('ENTRY_END', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    max_trades: int = int(os.environ.get('MAX_TRADES', 6))
    daily_loss_rs: float = float(os.environ.get('DAILY_LOSS_RS', 5000))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=5)) & (m1.index.date <= end)]
    c = m1.Close
    ema, rsi = ta.ema(c, cfg.ema_n), ta.rsi(c, cfg.rsi_n)
    hist = ta.macd(c, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)[2]
    L = ((c > ema) & (rsi > cfg.rsi_long) & (hist > 0)).astype(int)
    S = ((c < ema) & (rsi < cfg.rsi_short) & (hist < 0)).astype(int)
    sig = pd.Series(np.where((L == 1) & (L.shift() == 0), 1, np.where((S == 1) & (S.shift() == 0), -1, 0)), index=m1.index)
    trades = []
    for d, sg in sig[sig != 0].groupby(sig[sig != 0].index.date):
        if d < start:
            continue
        cts = [(t + pd.Timedelta(minutes=1), v) for t, v in sg.items()
               if pd.Timestamp(f'{d} {cfg.entry_start}') <= t + pd.Timedelta(minutes=1) <= pd.Timestamp(f'{d} {cfg.entry_end}')]
        if not cts:
            continue
        day = io.Day(d)
        if not day.ok:
            continue
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        free, n, closed = None, 0, 0.0
        for ct, side in cts:
            if (free and ct < free) or n >= cfg.max_trades or closed <= -cfg.daily_loss_rs:
                continue
            K = day.atm(ct)
            if K is None:
                continue
            s = day.sym(K, 'CE' if side > 0 else 'PE')
            e = day.at(s, ct)
            if not e or e <= 20:
                continue
            qty = fc.lot(d, cfg.lot_mode)
            bb = day.bars(s)
            w = bb[(bb.index >= ct) & (bb.index < t_end)]
            stop, tgt = e - cfg.sl_points, e + cfg.target_points
            out = None
            for t, o, h, l, cl in zip(w.index, w.Open.values, w.High.values, w.Low.values, w.Close.values):
                if l <= stop:
                    out = (t, stop if t == ct else min(stop, o), 'SL points'); break
                if t != ct and h >= tgt:
                    out = (t, max(tgt, o), 'target points'); break
                if closed + (cl - e) * qty <= -cfg.daily_loss_rs:
                    out = (t + pd.Timedelta(minutes=1), cl, 'daily loss limit'); break
            if out is None:
                px = io.price_at_or_before(bb, t_end)
                if px is None:
                    continue
                out = (t_end, px, 'time')
            gross = (out[1] - e) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=out[1] * qty, buy=e * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=ct, exit_time=out[0], side='long', exit_reason=out[2], symbol=s, qty=qty, orders=2,
                               entry_px=round(e, 2), exit_px=round(out[1], 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
            closed += gross
            n += 1
            free = out[0] + pd.Timedelta(seconds=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
