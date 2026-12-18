"""Index breakout trap: NIFTY above its 15-min high while a heavyweight is below its own low → buy the ATM put — NIFTY weekly options.

Rules (defaults in strategy.json): 15-min bars from 09:15 of NIFTY_F1 and of each of HEAVYWEIGHTS (HDFCBANK,
RELIANCE). Their FUTURES are not in our database, so their CASH 1-min series stand in (the same intraday bar shape). Each minute from the
first completed bar to ENTRY_CUTOFF (14:45), on the last prints (the previous minute's closes): NIFTY_F1 above the high of its latest
completed bar of today AND a heavyweight below the low of its latest completed bar → buy 1 lot of the ATM put (strike nearest the parity
forward), nearest expiry with ≥ MIN_DTE (0) days, at that minute's open. Once the breakout bar (the 15-min bar the signal fired in) has closed, a NIFTY_F1 print
more than STOP_BUFFER_PTS (5) above that bar's high exits (the put at that minute's close). EXIT_TIME 15:15. ≤ MAX_TRADES_PER_DAY (3); a
new trade only COOLDOWN_SECS (300) after the last exit.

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
    name: str = 'index_breakout_heavyweight_divergence_trap'
    heavyweights: str = os.environ.get('HEAVYWEIGHTS', 'HDFCBANK,RELIANCE')
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 15))
    entry_cutoff: str = os.environ.get('ENTRY_CUTOFF', '14:45')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    stop_buffer_pts: float = float(os.environ.get('STOP_BUFFER_PTS', 5))
    cooldown_secs: int = int(os.environ.get('COOLDOWN_SECS', 300))
    max_trades_per_day: int = int(os.environ.get('MAX_TRADES_PER_DAY', 3))
    min_dte: int = int(os.environ.get('MIN_DTE', 0))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    bm = cfg.bar_minutes
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start) & (f1.index.date <= end)]
    hw = {}
    for s in cfg.heavyweights.split(','):
        x = fc.load_cached(s.strip())
        hw[s] = x[(x.index.date >= start) & (x.index.date <= end)]
    trades = []
    for d, g in f1.groupby(f1.index.date):
        hb = {s: fc.session_bars(h[h.index.date == d], bm) for s, h in hw.items()}
        hm = {s: h[h.index.date == d] for s, h in hw.items()}
        if any(b.empty for b in hb.values()):
            continue
        nb = fc.session_bars(g, bm)
        t_end, t_cut = pd.Timestamp(f'{d} {cfg.exit_time}'), pd.Timestamp(f'{d} {cfg.entry_cutoff}')
        day = None
        free, n = None, 0
        for t, h in zip(g.index[1:], g.Close.values[:-1]):     # the check at minute t reads the last prints (closes of t - 1)
            if t > t_cut or n >= cfg.max_trades_per_day or (free and t < free):
                continue
            done = nb[nb.close_ts <= t]
            if done.empty:
                continue
            if not h > done.High.iloc[-1]:
                continue
            div = False
            for s in hb:
                dn = hb[s][hb[s].close_ts <= t]
                ml = hm[s].Close.get(t - pd.Timedelta(minutes=1), np.nan)
                if len(dn) and np.isfinite(ml) and ml < dn.Low.iloc[-1]:
                    div = True
            if not div:
                continue
            if day is None:
                lab = next((l for l in io.labels_from(d, cfg.min_dte)), None)
                day = io.Day(d, label=lab) if lab else None
            if day is None or not day.ok:
                break
            et = t
            K = day.atm(et)
            if K is None:
                continue
            sy = day.sym(K, 'PE')
            e = day.at(sy, et)
            if not e:
                continue
            tp = t - pd.Timedelta(minutes=1)
            lab_bar = pd.Timestamp(f'{d} 09:15') + pd.Timedelta(minutes=((tp.hour * 60 + tp.minute - 555) // bm) * bm)
            bar_close = lab_bar + pd.Timedelta(minutes=bm)
            bar_high = g[(g.index >= lab_bar) & (g.index < bar_close)].High.max()
            w = g[(g.index >= max(bar_close, et)) & (g.index < t_end)]
            hit = w[w.High > bar_high + cfg.stop_buffer_pts]
            bb = day.bars(sy)
            if len(hit):
                xt = hit.index[0]
                xp = bb.Close.get(xt, np.nan)
                xp = xp if np.isfinite(xp) else io.price_at_or_before(bb, xt + pd.Timedelta(minutes=1))
                why, xt = 'stop (above breakout bar high)', xt + pd.Timedelta(minutes=1)
            else:
                xt, xp, why = t_end, io.price_at_or_before(bb, t_end), 'time 15:15'
            if xp is None:
                continue
            qty = fc.lot(d, cfg.lot_mode)
            gross = (xp - e) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=et, exit_time=xt, side='long', exit_reason=why, symbol=sy, qty=qty, orders=2,
                               entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
            n += 1
            free = xt + pd.Timedelta(seconds=cfg.cooldown_secs)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
