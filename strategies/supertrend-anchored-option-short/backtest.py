"""Directional option selling on a 5-minute Supertrend, with re-runs — NIFTY intraday.

Rules (defaults in strategy.json):
    Signal: Supertrend(ST_PERIOD 10, ST_MULTIPLIER 3) on 5-min NIFTY_F1 bars, continuous.
    Entry : at the first 5-min close ≥ START_TIME (09:20): up-trend → sell a put, down-trend → sell a call, at the listed
            strike nearest the Supertrend line, nearest weekly, at the next minute's open; skipped if the option trades
            under MIN_PREMIUM (₹10) (the next bar is tried). HEDGE_DISTANCE (900) > 0 also buys the same type 900 points
            further out.
    Stops : the future touches the last completed bar's Supertrend line ("supertrend stop"; a flip is an immediate touch),
            or the short option SLM_PCT (50) % above its fill ("premium stop") — both legs closed.
    Re-run: after a stop, at the next 5-min close (ENTRY_MODE fixed_time: side from that bar's trend), ≤ MAX_TRADES (3) runs,
            lots min(LOTS + n × MARTINGALE_LOTS, MAX_LOTS) = 1; none within NO_ENTRY_MINUTES (40) of the close.
    Exit  : SQUARE_OFF 15:15.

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
    name: str = 'directional_option_selling_supertrend_martingale'
    st_period: int = int(os.environ.get('ST_PERIOD', 10))
    st_multiplier: float = float(os.environ.get('ST_MULTIPLIER', 3.0))
    start_time: str = os.environ.get('START_TIME', '09:20')
    entry_mode: str = os.environ.get('ENTRY_MODE', 'fixed_time')
    max_trades: int = int(os.environ.get('MAX_TRADES', 3))
    lots: int = int(os.environ.get('LOTS', 1))
    martingale_lots: int = int(os.environ.get('MARTINGALE_LOTS', 0))
    max_lots: int = int(os.environ.get('MAX_LOTS', 3))
    slm_pct: float = float(os.environ.get('SLM_PCT', 50))
    min_premium: float = float(os.environ.get('MIN_PREMIUM', 10))
    hedge_distance: int = int(os.environ.get('HEDGE_DISTANCE', 900))
    no_entry_minutes: int = int(os.environ.get('NO_ENTRY_MINUTES', 40))
    square_off: str = os.environ.get('SQUARE_OFF', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start - datetime.timedelta(days=15)) & (f1.index.date <= end)]
    b = fc.session_bars(f1, 5)
    b['dir'], b['line'] = ta.supertrend(b, cfg.st_period, cfg.st_multiplier)
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        g = f1[f1.index.date == d]
        bd = b[b.index.date == d]
        t_end = pd.Timestamp(f'{d} {cfg.square_off}')
        t_last = pd.Timestamp(f'{d} 15:30') - pd.Timedelta(minutes=cfg.no_entry_minutes)
        runs, j, last_side = 0, 0, None
        closes = list(bd.close_ts)
        while runs < cfg.max_trades and j < len(bd):
            r = bd.iloc[j]
            ct = r.close_ts
            if ct < pd.Timestamp(f'{d} {cfg.start_time}'):
                j += 1; continue
            if ct > t_last:
                break
            side = int(r.dir)
            if cfg.entry_mode == 'st_change' and last_side is not None and side == last_side:
                j += 1; continue
            typ = 'PE' if side > 0 else 'CE'
            k = min(day.strikes, key=lambda x: abs(x - r.line))
            s = day.sym(k, typ)
            e = day.at(s, ct)
            if e is None or e < cfg.min_premium:
                j += 1; continue
            hk = k - cfg.hedge_distance if typ == 'PE' else k + cfg.hedge_distance
            hs = day.sym(hk, typ) if cfg.hedge_distance > 0 else None
            he = day.at(hs, ct) if hs else 0.0
            if hs and he is None:
                hs, he = None, 0.0
            lots = min(cfg.lots + runs * cfg.martingale_lots, cfg.max_lots)
            ob = day.bars(s)
            prem = io.short_leg_exit(ob, e, ct, t_end, e * (1 + cfg.slm_pct / 100))
            # supertrend stop: a minute of the future touching the line of the last completed bar
            st = None
            for jj in range(j + 1, len(bd) + 1):
                lo_t = bd.close_ts.iloc[jj - 1]
                hi_t = bd.close_ts.iloc[jj] if jj < len(bd) else t_end
                line, dirn = bd.line.iloc[jj - 1], bd.dir.iloc[jj - 1]
                if dirn != side:
                    st = lo_t; break
                w = g[(g.index >= lo_t) & (g.index < min(hi_t, t_end))]
                hit = w[(w.Low <= line) if side > 0 else (w.High >= line)]
                if len(hit):
                    st = hit.index[0]; break
                if hi_t >= t_end:
                    break
            cands = []
            if prem:
                cands.append((prem[1], prem[0], 'premium stop'))
            if st is not None and st < t_end:
                cands.append((st, io.price_at_or_before(ob, st + pd.Timedelta(minutes=1)), 'supertrend stop'))
            xt, xp, why = min(cands, key=lambda x: x[0]) if cands else (t_end, io.price_at_or_before(ob, t_end), 'time')
            if xp is None:
                break
            hx = io.price_at_or_before(day.bars(hs), max(xt, ct)) if hs else 0.0
            hx = he if hx is None else hx
            qty = fc.lot(d, cfg.lot_mode) * lots
            gross = ((e - xp) + (hx - he)) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=(e + hx) * qty, buy=(xp + he) * qty, orders=4 if hs else 2, qty=qty)
            trades.append(dict(date=d, entry_time=ct, exit_time=xt, side='short', exit_reason=why, symbol=s, hedge=hs, qty=qty,
                               orders=4 if hs else 2, entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip,
                               brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000 if hs else 140_000))
            runs += 1
            last_side = side
            if why == 'time':
                break
            nxt = [i for i, c in enumerate(closes) if c > xt]
            if not nxt:
                break
            j = nxt[0]
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
