"""Short ATM straddle that rolls into a new ATM straddle on each 15-minute range break, building a ladder — NIFTY weekly options.

Rules (defaults in strategy.json): at ENTRY_TIME (09:20) sell the ATM call and put (strike nearest the parity
forward) of the nearest weekly, 1 lot each; record NIFTY spot's low / high over the last TF_MINUTES (15). Every minute: the lowest low of
the last 15 minutes below the recorded low → buy back the newest put and the put sold CLOSE_LAG (3) rolls earlier (if still open) and sell
a new ATM straddle at the next minute's open; a break of the recorded high mirrors this with calls; then re-record from the last 15
minutes; ≤ MAX_ROLLS (4) a day. Each leg's stop starts at its sale price + MAX_LOSS_PCT (30) % and trails down to the leg's low + TRAIL_PCT
(25) %, never up (checked on minute highs at the level or the worse open; after a trail move the same minute is re-checked). Kill switch:
day P&L (minute closes) < −KILL_MULT (3) × 30 % of the first leg's premium × quantity → close everything at the next minute's open.
EXIT_TIME 15:15. One row per day.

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
import pos_options as po                      # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'breakout_rolled_straddle_ladder'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    tf_minutes: int = int(os.environ.get('TF_MINUTES', 15))
    max_loss_pct: float = float(os.environ.get('MAX_LOSS_PCT', 30))
    trail_pct: float = float(os.environ.get('TRAIL_PCT', 25))
    max_rolls: int = int(os.environ.get('MAX_ROLLS', 4))
    close_lag: int = int(os.environ.get('CLOSE_LAG', 3))
    kill_mult: float = float(os.environ.get('KILL_MULT', 3))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    spot = fc.load('NIFTY')
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        sx = spot[spot.index.date == d]
        ts, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        qty = fc.lot(d, cfg.lot_mode)
        legs = []                                        # dict(sym, typ, e, stop, open, roll)
        realized, sells, buys, orders = 0.0, 0.0, 0.0, 0

        def sell_straddle(t, roll):
            nonlocal sells, orders
            k = day.atm(t)
            if k is None:
                return False
            new = []
            for typ in ('CE', 'PE'):
                s = day.sym(k, typ)
                e = day.at(s, t)
                if not e:
                    return False
                new.append(dict(sym=s, typ=typ, e=e, stop=e * (1 + cfg.max_loss_pct / 100), open=True, roll=roll))
            legs.extend(new)
            sells += sum(x['e'] for x in new); orders += 2
            return True

        def buy_back(L, px):
            nonlocal realized, buys, orders
            realized += L['e'] - px; buys += px; orders += 1; L['open'] = False

        if not sell_straddle(ts, 0):
            continue
        risk = cfg.max_loss_pct / 100 * legs[0]['e'] * qty
        w = sx[(sx.index >= ts - pd.Timedelta(minutes=cfg.tf_minutes)) & (sx.index < ts)]
        rlo, rhi = w.Low.min(), w.High.max()
        rolls, why = 0, 'time'
        op, hi_, lo_, cl = day.open, day.ch.pivot_table(index=day.ch.index, columns='symbol', values='High'),             day.ch.pivot_table(index=day.ch.index, columns='symbol', values='Low'), day.close
        for t in sx.index[(sx.index >= ts) & (sx.index < t_end - pd.Timedelta(minutes=1))]:
            for L in [x for x in legs if x['open']]:
                s = L['sym']
                h, l, o = hi_.at[t, s] if (s in hi_ and t in hi_.index) else np.nan, lo_.at[t, s] if (s in lo_ and t in lo_.index) else np.nan,                     op.at[t, s] if (s in op and t in op.index) else np.nan
                if not np.isfinite(h):
                    continue
                if h >= L['stop']:
                    buy_back(L, max(L['stop'], o) if np.isfinite(o) else L['stop']); continue
                L['stop'] = min(L['stop'], l * (1 + cfg.trail_pct / 100))
                if h >= L['stop']:
                    buy_back(L, L['stop'])
            mtm = realized + sum(x['e'] - (cl.at[t, x['sym']] if (x['sym'] in cl and t in cl.index and np.isfinite(cl.at[t, x['sym']])) else x['e'])
                                 for x in legs if x['open'])
            t1 = t + pd.Timedelta(minutes=1)
            if mtm * qty < -cfg.kill_mult * risk:
                for L in [x for x in legs if x['open']]:
                    p = day.at(L['sym'], t1)
                    buy_back(L, p if p is not None else io.price_at_or_before(day.bars(L['sym']), t1))
                why = 'kill switch'; break
            if not any(x['open'] for x in legs):
                why = 'leg trailing SL'; break
            if rolls >= cfg.max_rolls:
                continue
            w = sx[(sx.index > t - pd.Timedelta(minutes=cfg.tf_minutes)) & (sx.index <= t)]
            side = 'PE' if w.Low.min() < rlo else 'CE' if w.High.max() > rhi else None
            if side is None:
                continue
            rolls += 1
            same = [x for x in legs if x['typ'] == side]
            for L in [same[-1]] + ([same[-1 - cfg.close_lag]] if len(same) > cfg.close_lag else []):
                if L['open']:
                    p = day.at(L['sym'], t1)
                    if p is not None:
                        buy_back(L, p)
            sell_straddle(t1, rolls)
            w = sx[(sx.index > t1 - pd.Timedelta(minutes=cfg.tf_minutes)) & (sx.index < t1)]
            rlo, rhi = w.Low.min(), w.High.max()
        for L in [x for x in legs if x['open']]:
            p = io.price_at_or_before(day.bars(L['sym']), t_end)
            if p is None:
                p = L['e']
            buy_back(L, p)
        gross = realized * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sells * qty, buy=buys * qty, orders=orders, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=t_end if why == 'time' else t, side='short', exit_reason=why, rolls=rolls, qty=qty,
                           orders=orders, entry_px=round(sells, 2), exit_px=round(buys, 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000 + 70_000 * rolls))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
