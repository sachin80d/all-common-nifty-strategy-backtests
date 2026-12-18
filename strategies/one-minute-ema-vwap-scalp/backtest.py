"""VWAP + EMA 9/21 crossover option scalp (SETUP cross) — NIFTY intraday ATM option buy.

Rules (defaults in strategy.json; SETUP cross, EXIT_MODE vwap):
    Signal: on 1-min NIFTY_F1 candles, EMA(FAST 9) crosses above EMA(SLOW 21) and the candle closes above both and above the session
            VWAP → long; the mirror → short. Signals ENTRY_FROM..LAST_ENTRY (09:20-14:45), one trade at a time, ≤ MAX_TRADES (3) a day.
    Entry : long → the ATM call, short → the ATM put, nearest weekly, 1 lot, at the candle's close (the option's close that minute).
    Exits : the future trades beyond the signal candle's low (high) → stop; the first candle close back across VWAP; EXIT_TIME 15:15.
            The option is sold at that minute's close.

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
    name: str = 'vwap_ema_crossover_and_vwap_pullback_scalp'
    fast: int = int(os.environ.get('FAST', 9))
    slow: int = int(os.environ.get('SLOW', 21))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:20')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    max_trades: int = int(os.environ.get('MAX_TRADES', 3))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start - datetime.timedelta(days=5)) & (f1.index.date <= end)]
    ef, es, vw = ta.ema(f1.Close, cfg.fast), ta.ema(f1.Close, cfg.slow), ta.vwap(f1)
    t0, t1 = datetime.time.fromisoformat(cfg.entry_from), datetime.time.fromisoformat(cfg.last_entry)
    trades = []
    for d in io.sessions(start, end):
        g = f1[f1.index.date == d]
        if g.empty:
            continue
        day = io.Day(d)
        if not day.ok:
            continue
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        qty = fc.lot(d, cfg.lot_mode)
        n, busy = 0, None
        for t in g.index[1:]:
            if n >= cfg.max_trades or not t0 <= t.time() <= t1 or (busy is not None and t <= busy):
                continue
            c, f_, s_, v = g.Close[t], ef[t], es[t], vw[t]
            pf, ps = ef.shift()[t], es.shift()[t]
            side = 1 if (f_ > s_ and pf <= ps and c > max(f_, s_, v)) else -1 if (f_ < s_ and pf >= ps and c < min(f_, s_, v)) else 0
            if not side:
                continue
            k = day.atm(t + pd.Timedelta(minutes=1))
            s = day.sym(k, 'CE' if side > 0 else 'PE') if k else None
            ob = day.bars(s) if s else None
            eb = ob[ob.index == t] if ob is not None else None
            if eb is None or eb.empty:
                continue
            e = float(eb.Close.iloc[0])
            stop = g.Low[t] if side > 0 else g.High[t]
            after = g[(g.index > t) & (g.index < t_end)]
            xt, why = t_end, 'time'
            for tt in after.index:
                if (after.Low[tt] < stop) if side > 0 else (after.High[tt] > stop):
                    xt, why = tt, 'stop (signal candle)'; break
                if (after.Close[tt] < vw[tt]) if side > 0 else (after.Close[tt] > vw[tt]):
                    xt, why = tt, 'close back across VWAP'; break
            xb = ob[ob.index <= xt]
            xp = float(xb.Close.iloc[-1]) if why != 'time' and len(xb) else io.price_at_or_before(ob, t_end)
            if xp is None:
                continue
            gross = (xp - e) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=t + pd.Timedelta(minutes=1), exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty,
                               orders=2, entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
            n += 1
            busy = xt
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
