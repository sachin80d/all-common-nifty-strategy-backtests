"""Pivot cross with a scale-in at S1 / R1, targets S2 / S3 — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json; PIVOT_TYPE classic):
    Levels: classic floor pivots from the previous NIFTY_F1 session (ta.pivots); a day whose levels are not ordered S3 < … < R3 is skipped.
    Entry : the session opens above PP and a later minute trades below it (up to LAST_ENTRY 14:30) → sell T1_LOTS + T2_LOTS (1 + 1) at PP
            (or the minute's open on a gap); opened below PP and trades above → buy (mirror).
    Add   : the first trade at / through S1 (R1 for a long) while open → ADD_LOTS (1) more there.
    Stop  : R1 for a short (S1 for a long) until the add; after it, every lot's stop is PP.
    Targets: T1 lot at S2 (R2); the other first lot and the added lot at S3 (R3). EXIT_TIME 15:15. One trade a day. Each lot block is
            its own trade row.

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
    name: str = 'pivot_cross_scale_in_to_s2s3'
    t1_lots: int = int(os.environ.get('T1_LOTS', 1))
    t2_lots: int = int(os.environ.get('T2_LOTS', 1))
    add_lots: int = int(os.environ.get('ADD_LOTS', 1))
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=7)) & (m1.index.date <= end)]
    pv = ta.pivots(ta.daily(m1))
    pv.index = pv.index.date
    trades = []
    for d, g in m1[m1.index.date >= start].groupby(m1[m1.index.date >= start].index.date):
        if d not in pv.index:
            continue
        L = pv.loc[d]
        if not (L.S3 < L.S2 < L.S1 < L.P < L.R1 < L.R2 < L.R3):
            continue
        o0 = float(g.Open.iloc[0])
        side = -1 if o0 > L.P else 1 if o0 < L.P else 0
        if not side:
            continue
        w = g[(g.index > g.index[0]) & (g.index <= pd.Timestamp(f'{d} {cfg.last_entry}'))]
        x = w[(w.Low < L.P) if side < 0 else (w.High > L.P)]
        if x.empty:
            continue
        et = x.index[0]
        ep = min(L.P, float(x.Open.iloc[0])) if side < 0 else max(L.P, float(x.Open.iloc[0]))
        S1, S2, S3, R1 = (L.S1, L.S2, L.S3, L.R1) if side < 0 else (L.R1, L.R2, L.R3, L.S1)
        stop = R1
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        lot = fc.lot(d, cfg.lot_mode)
        blocks = [dict(n=cfg.t1_lots, tgt=S2, et=et, ep=ep, name='leg target 1 (S2/R2)'), dict(n=cfg.t2_lots, tgt=S3, et=et, ep=ep, name='leg target 2 (S3/R3)')]
        added = False
        rest = g[(g.index >= et) & (g.index < t_end)]
        for t, o, h, l in zip(rest.index, rest.Open, rest.High, rest.Low):
            live = [b for b in blocks if 'x' not in b]
            if not live:
                break
            stop_hit = (h >= stop) if side < 0 else (l <= stop)
            if stop_hit and t != et:
                fill = max(stop, o) if side < 0 else min(stop, o)
                for b in live:
                    b.update(x=fill, xt=t, why='leg stop PP (after add)' if added else 'leg stop R1/S1')
                continue
            if not added and ((l <= S1) if side < 0 else (h >= S1)):
                added = True
                blocks.append(dict(n=cfg.add_lots, tgt=S3, et=t, ep=min(S1, o) if side < 0 else max(S1, o), name='leg target 2 (S3/R3)'))
                stop = L.P
            for b in [b for b in blocks if 'x' not in b]:
                if (l <= b['tgt']) if side < 0 else (h >= b['tgt']):
                    b.update(x=min(b['tgt'], o) if side < 0 else max(b['tgt'], o), xt=t, why=b['name'])
        for b in blocks:
            if 'x' not in b:
                xp, xt = fc.price_at(g, t_end)
                if xp is None:
                    xp, xt = float(g.Close.iloc[-1]), g.index[-1]
                b.update(x=xp, xt=xt, why=f'time {cfg.exit_time}')
            trades.append(fc.trade_row(CHARGES, b['et'], b['xt'], side, b['ep'], b['x'], b['why'], lot * b['n']))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
