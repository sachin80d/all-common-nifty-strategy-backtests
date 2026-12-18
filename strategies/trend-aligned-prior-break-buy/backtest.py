"""Prior-day high / low break with EMA / RSI day filter, ATR exits — NIFTY intraday ATM option buy.

Rules (defaults in strategy.json):
    Filter: CALL day — yesterday's close > yesterday's EMA(9), today's open > yesterday's EMA(20), yesterday's RSI(14) ≥ RSI_MID (50);
            PUT day — the mirror. All on NIFTY_F1 daily bars.
    Entry : ENTRY_START..LAST_ENTRY (09:16-14:30): the first minute above yesterday's high × (1 + BREAK_PCT 0.1 %) buys the ATM call
            (CALL day); below yesterday's low × (1 − 0.1 %) the ATM put. Option price: that minute's close (the breaking tick is
            inside it); a gap open already beyond the level buys at 09:16. Nearest weekly, 1 lot, one trade a day.
    Exits : the future SL_ATR (0.25) × yesterday's ATR(14) against / TGT_ATR (0.5) × ATR in favour (the option at that minute's
            close); EXIT_TIME 15:15.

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
    name: str = 'prior_day_high_break_ema_rsi_atr_option_buy'
    ema_fast: int = int(os.environ.get('EMA_FAST', 9))
    ema_slow: int = int(os.environ.get('EMA_SLOW', 20))
    rsi_mid: float = float(os.environ.get('RSI_MID', 50))
    break_pct: float = float(os.environ.get('BREAK_PCT', 0.1))
    tgt_atr: float = float(os.environ.get('TGT_ATR', 0.5))
    sl_atr: float = float(os.environ.get('SL_ATR', 0.25))
    entry_start: str = os.environ.get('ENTRY_START', '09:16')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start - datetime.timedelta(days=60)) & (f1.index.date <= end)]
    dd = ta.daily(f1)
    ef, es, rsi, atr = ta.ema(dd.Close, cfg.ema_fast), ta.ema(dd.Close, cfg.ema_slow), ta.rsi(dd.Close), ta.atr(dd, 14)
    for s in (dd, ef, es, rsi, atr):
        s.index = s.index.date if not isinstance(s.index[0], datetime.date) or isinstance(s.index[0], pd.Timestamp) else s.index
    trades = []
    for d in io.sessions(start, end):
        g = f1[f1.index.date == d]
        prev = [x for x in dd.index if x < d]
        if g.empty or not prev:
            continue
        p = prev[-1]
        o = float(g.Open.iloc[0])
        call = dd.Close[p] > ef[p] and o > es[p] and rsi[p] >= cfg.rsi_mid
        put = dd.Close[p] < ef[p] and o < es[p] and rsi[p] <= cfg.rsi_mid
        if not (call or put):
            continue
        side = 1 if call else -1
        lvl = dd.High[p] * (1 + cfg.break_pct / 100) if side > 0 else dd.Low[p] * (1 - cfg.break_pct / 100)
        w = g[(g.index >= pd.Timestamp(f'{d} {cfg.entry_start}')) & (g.index <= pd.Timestamp(f'{d} {cfg.last_entry}'))]
        hit = w[(w.High > lvl) if side > 0 else (w.Low < lvl)]
        if hit.empty:
            continue
        ts = hit.index[0]
        day = io.Day(d)
        k = day.atm(ts + pd.Timedelta(minutes=1)) if day.ok else None
        if k is None:
            continue
        s = day.sym(k, 'CE' if side > 0 else 'PE')
        b = day.bars(s)
        eb = b[b.index == ts]
        if eb.empty:
            continue
        e = float(eb.Close.iloc[0])
        A = atr[p]
        stop, tgt = lvl - side * cfg.sl_atr * A, lvl + side * cfg.tgt_atr * A
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        after = g[(g.index > ts) & (g.index < t_end)]
        hs = after[(after.Low <= stop) if side > 0 else (after.High >= stop)]
        ht = after[(after.High >= tgt) if side > 0 else (after.Low <= tgt)]
        c = [(hs.index[0], 'ATR stop')] if len(hs) else []
        if len(ht) and (not c or ht.index[0] < c[0][0]):
            c = [(ht.index[0], 'ATR target')]
        if c:
            xt, why = c[0]
            xb = b[b.index <= xt]
            xp = float(xb.Close.iloc[-1]) if len(xb) else None
        else:
            xt, why, xp = t_end, 'time', io.price_at_or_before(b, t_end)
        if xp is None:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = (xp - e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty, orders=2,
                           entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
