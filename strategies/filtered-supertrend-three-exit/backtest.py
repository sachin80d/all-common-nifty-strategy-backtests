"""Supertrend + EMA200 + ADX with three scaled-out tranches — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (5) bars of NIFTY_F1 from 09:15, continuous; Supertrend(ST_PERIOD 10, ST_MULT 3),
            EMA(EMA_FILTER 200), ADX(ADX_PERIOD 14) and ATR(14), Wilder.
    Entry : a bar's close flips the Supertrend up, with close > EMA and ADX > ADX_MIN (20) → long; mirror →
            short. Signal bars closing ENTRY_FROM..LAST_ENTRY (09:30-14:45); three tranches of
            LOTS_PER_TRANCHE (1) at the next trade; one trade at a time.
    Targets: tranche 1 at TP1_ATR (1.5) × the signal bar's ATR, 2 at TP2_ATR (3), 3 at TP3_ATR (5).
    Stop  : the Supertrend line, re-read at each bar close; after tranche 1 it moves to breakeven, then trails
            at the better of the line and close ∓ TRAIL_ATR (2) × ATR, never loosening. A trade through it
            closes everything left. SQUARE_OFF 15:15. Each tranche is its own trade row.

The source restarts its indicators on every new contract; here they run on NIFTY_F1's continuous series.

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
import ta                                     # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'supertrend_ema200_adx_scaled_exits'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    st_period: int = int(os.environ.get('ST_PERIOD', 10))
    st_mult: float = float(os.environ.get('ST_MULT', 3.0))
    ema_filter: int = int(os.environ.get('EMA_FILTER', 200))
    adx_period: int = int(os.environ.get('ADX_PERIOD', 14))
    adx_min: float = float(os.environ.get('ADX_MIN', 20))
    tp1_atr: float = float(os.environ.get('TP1_ATR', 1.5))
    tp2_atr: float = float(os.environ.get('TP2_ATR', 3.0))
    tp3_atr: float = float(os.environ.get('TP3_ATR', 5.0))
    trail_atr: float = float(os.environ.get('TRAIL_ATR', 2.0))
    lots_per_tranche: int = int(os.environ.get('LOTS_PER_TRANCHE', 1))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    square_off: str = os.environ.get('SQUARE_OFF', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=15)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    b['dir'], b['line'] = ta.supertrend(b, cfg.st_period, cfg.st_mult)
    b['ema'] = ta.ema(b.Close, cfg.ema_filter)
    b['adx'], _, _ = ta.adx(b, cfg.adx_period)
    b['atr'] = ta.atr(b, 14)
    t0, t1 = datetime.time.fromisoformat(cfg.entry_from), datetime.time.fromisoformat(cfg.last_entry)
    trades, i, n = [], 1, len(b)
    while i < n:
        r, p = b.iloc[i], b.iloc[i - 1]
        ct = r.close_ts
        side = 1 if (r.dir > 0 and p.dir < 0 and r.Close > r.ema and r.adx > cfg.adx_min) else \
            -1 if (r.dir < 0 and p.dir > 0 and r.Close < r.ema and r.adx > cfg.adx_min) else 0
        if not side or ct.date() < start or not t0 <= ct.time() <= t1:
            i += 1; continue
        d = ct.date()
        g = m1[m1.index.date == d]
        ep, et = fc.price_at(g, ct)
        if ep is None:
            i += 1; continue
        a = r.atr
        tgts = [ep + side * m * a for m in (cfg.tp1_atr, cfg.tp2_atr, cfg.tp3_atr)]
        names = [f'leg target {m:g} ATR' for m in (cfg.tp1_atr, cfg.tp2_atr, cfg.tp3_atr)]
        open_ = [0, 1, 2]
        stop, be = r.line, False
        t_end = pd.Timestamp(f'{d} {cfg.square_off}')
        qty = fc.lot(d, cfg.lot_mode) * cfg.lots_per_tranche
        j = i + 1
        while open_ and j < n and b.index[j].date() == d:
            w = g[(g.index >= max(et, b.index[j])) & (g.index < min(b.close_ts.iloc[j], t_end))]
            for t, o, h, l in zip(w.index, w.Open, w.High, w.Low):
                if (l <= stop) if side > 0 else (h >= stop):
                    fill = stop if t == et else (min(stop, o) if side > 0 else max(stop, o))
                    why = 'leg breakeven stop' if be and stop == ep else 'leg trail stop' if be else 'leg supertrend stop'
                    for k in open_:
                        trades.append(fc.trade_row(CHARGES, et, t, side, ep, fill, why, qty))
                    open_ = []; break
                for k in list(open_):
                    if t != et and ((h >= tgts[k]) if side > 0 else (l <= tgts[k])):
                        trades.append(fc.trade_row(CHARGES, et, t, side, ep, max(tgts[k], o) if side > 0 else min(tgts[k], o), names[k], qty))
                        open_.remove(k)
                        if k == 0:
                            be = True
                            stop = max(stop, ep) if side > 0 else min(stop, ep)
            if not open_ or b.close_ts.iloc[j] >= t_end:
                break
            rj = b.iloc[j]
            new = rj.line
            if be:
                new = max(rj.line, rj.Close - cfg.trail_atr * rj.atr) if side > 0 else min(rj.line, rj.Close + cfg.trail_atr * rj.atr)
            stop = max(stop, new) if side > 0 else min(stop, new)
            j += 1
        if open_:
            xp, xt = fc.price_at(g, t_end)
            if xp is None:
                xp, xt = float(g.Close.iloc[-1]), g.index[-1]
            for k in open_:
                trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, f'leg time {cfg.square_off}', qty))
        while j < n and b.close_ts.iloc[j] <= (trades[-1]['exit_time'] if trades else ct):
            j += 1
        i = max(j, i + 1)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
