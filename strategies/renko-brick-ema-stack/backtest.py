"""Renko bricks with an EMA 5 / 21 / 44 stack — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Bricks: fixed-box Renko from NIFTY_F1 1-min closes, BOX_POINTS (12.5) (BOX_MODE points; 'pct' = BOX_PCT of the
            previous session's last price, rounded to 0.5): an up brick each time a close is a box above the last
            brick's top, a down brick each time it is a box below its bottom (a minute can print several).
            EMA(5), EMA(21), EMA(44) of the brick closes.
    Entry : flat — a green brick closes above all three EMAs after one that was not → buy; a red brick below all
            three after one that was not → sell. Pullback re-entry: after a trade, a brick close back below EMA 5
            or 21 (above, for a short) arms it; the next brick of the last trade's colour closing back across that
            EMA re-enters the same side. Filled at the next minute's open; bricks formed ENTRY_FROM..LAST_ENTRY
            (09:20-15:15).
    Stop  : the low (high) of the brick two back from the signal brick, fixed (1-min bars, at it or the worse open).
    Exits : once a brick close is RR_COLOUR_EXIT (1.5) × the initial risk in profit, the first opposite-colour
            brick exits; a brick closing beyond all three EMAs the other way exits (trend exit) — both at the next
            minute's open; SQUARE_OFF 15:20.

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
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'renko_ema_stack_bricks'
    box_mode: str = os.environ.get('BOX_MODE', 'points')
    box_points: float = float(os.environ.get('BOX_POINTS', 12.5))
    box_pct: float = float(os.environ.get('BOX_PCT', 0.05))
    ema_fast: int = int(os.environ.get('EMA_FAST', 5))
    ema_mid: int = int(os.environ.get('EMA_MID', 21))
    ema_slow: int = int(os.environ.get('EMA_SLOW', 44))
    rr_colour_exit: float = float(os.environ.get('RR_COLOUR_EXIT', 1.5))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:20')
    last_entry: str = os.environ.get('LAST_ENTRY', '15:15')
    square_off: str = os.environ.get('SQUARE_OFF', '15:20')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=10)) & (m1.index.date <= end)]
    alpha = {n: 2 / (n + 1) for n in (cfg.ema_fast, cfg.ema_mid, cfg.ema_slow)}
    ema = {n: None for n in alpha}
    top = bot = None
    bricks = []                                    # (ts, colour +1/-1, top, bottom, close, e5, e21, e44)
    t0, t1 = datetime.time.fromisoformat(cfg.entry_from), datetime.time.fromisoformat(cfg.last_entry)
    tx = datetime.time.fromisoformat(cfg.square_off)
    trades, pos, armed, last_side = [], None, None, None
    closes = m1.groupby(m1.index.date).Close.last()
    box = cfg.box_points
    ts_list, o_list, h_list, l_list, c_list = m1.index, m1.Open.values, m1.High.values, m1.Low.values, m1.Close.values
    cur_day = None
    for i in range(len(m1)):
        ts, o, h, l, c = ts_list[i], o_list[i], h_list[i], l_list[i], c_list[i]
        d = ts.date()
        if d != cur_day:
            cur_day = d
            if pos:                                # never carried overnight
                trades.append(fc.trade_row(CHARGES, pos['et'], ts_list[i - 1], pos['side'], pos['ep'], c_list[i - 1], f'time {cfg.square_off}', pos['lot']))
                pos = None
            armed = None
            if cfg.box_mode == 'pct':
                pc = closes[closes.index < d]
                if len(pc):
                    box = round(pc.iloc[-1] * cfg.box_pct / 100 * 2) / 2
        live = d >= start
        if pos:
            side = pos['side']
            if ts.time() >= tx:
                trades.append(fc.trade_row(CHARGES, pos['et'], ts, side, pos['ep'], o, f'time {cfg.square_off}', pos['lot'])); pos = None
            elif (l <= pos['stop']) if side > 0 else (h >= pos['stop']):
                fill = min(pos['stop'], o) if side > 0 else max(pos['stop'], o)
                trades.append(fc.trade_row(CHARGES, pos['et'], ts, side, pos['ep'], fill, 'brick stop', pos['lot'])); pos = None
            elif pos.get('exit_next'):
                trades.append(fc.trade_row(CHARGES, pos['et'], ts, side, pos['ep'], o, pos['exit_next'], pos['lot'])); pos = None
            elif pos.get('enter_wait'):
                pass
        if pos is None and getattr(run_period, '_pending', None) and run_period._pending[0] <= ts:
            side, stop, why = run_period._pending[1:]
            run_period._pending = None
            if live and ts.time() < tx and (o - stop) * side > 0:
                pos = dict(side=side, et=ts, ep=float(o), stop=stop, risk=abs(o - stop), lot=fc.lot(d, cfg.lot_mode))
                last_side, armed = side, None
        if top is None:
            top = bot = c
            continue
        new = []
        while c >= top + box:
            bot, top = top, top + box; new.append((1, top, bot))
        while c <= bot - box:
            top, bot = bot, bot - box; new.append((-1, top, bot))
        for col, tp, bt in new:
            cl = tp if col > 0 else bt
            for n in ema:
                ema[n] = cl if ema[n] is None else ema[n] + alpha[n] * (cl - ema[n])
            e = (ema[cfg.ema_fast], ema[cfg.ema_mid], ema[cfg.ema_slow])
            prev = bricks[-1] if bricks else None
            bricks.append((ts, col, tp, bt, cl) + e)
            above, below = cl > max(e), cl < min(e)
            if pos:
                side = pos['side']
                if (cl - pos['ep']) * side >= cfg.rr_colour_exit * pos['risk']:
                    pos['lock'] = True
                if (side > 0 and below) or (side < 0 and above):
                    pos['exit_next'] = 'trend exit'
                elif pos.get('lock') and col != side:
                    pos['exit_next'] = f'opposite brick {cfg.rr_colour_exit:g}R'
                continue
            if not live or not t0 <= ts.time() <= t1 or len(bricks) < 3:
                continue
            pa = prev and (prev[4] > max(prev[5:]))
            pb = prev and (prev[4] < min(prev[5:]))
            sig = None
            if col > 0 and above and not pa:
                sig = (1, bricks[-3][3], 'entry')
            elif col < 0 and below and not pb:
                sig = (-1, bricks[-3][2], 'entry')
            elif last_side is not None:
                ef, em = e[0], e[1]
                if armed is None and ((last_side > 0 and (cl < ef or cl < em)) or (last_side < 0 and (cl > ef or cl > em))):
                    armed = True
                elif armed and col == last_side and ((last_side > 0 and cl > ef) or (last_side < 0 and cl < ef)):
                    sig = (last_side, bricks[-3][3] if last_side > 0 else bricks[-3][2], 'pullback re-entry')
            if sig:
                run_period._pending = (ts + pd.Timedelta(minutes=1),) + sig
    run_period._pending = None
    return pd.DataFrame(trades)


run_period._pending = None


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
