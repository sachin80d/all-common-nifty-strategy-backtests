"""CPR + previous-day high/low double confirmation breakouts, with R2 / S2 fades — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json): floor pivots from yesterday's NIFTY_F1 H / L / C; upper gate = max(R1, PDH),
lower gate = min(S1, PDL). On 1-min closes ENTRY_FROM..ENTRY_TO (09:16..15:00): a close crossing up through the upper gate buys, down
through the lower gate sells; FADE_R2_S2: a close crossing up through R2 sells, down through S2 buys — fades take priority and reverse an
open breakout. Fills at the next minute's open. A breakout long ends on a close back below the upper gate (a short above the lower gate);
a fade is held to the opposite fade or 15:15. Any opposite signal (a fade or a breakout) reverses the open side, as the source's trade
log shows ('reversed'). EXIT_TIME 15:15; ≤ MAX_TRADES_PER_DAY (6) entries.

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
    name: str = 'cpr_pdh_r1_double_confirmation'
    fade_r2_s2: bool = os.environ.get('FADE_R2_S2', '1') != '0'
    entry_from: str = os.environ.get('ENTRY_FROM', '09:16')
    entry_to: str = os.environ.get('ENTRY_TO', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    max_trades_per_day: int = int(os.environ.get('MAX_TRADES_PER_DAY', 6))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=7)) & (m1.index.date <= end)]
    dd = ta.daily(m1)
    dd.index = dd.index.date
    trades = []
    for d, g in m1[m1.index.date >= start].groupby(m1[m1.index.date >= start].index.date):
        prev = dd[dd.index < d]
        if prev.empty:
            continue
        H, L, C = prev.High.iloc[-1], prev.Low.iloc[-1], prev.Close.iloc[-1]
        P = (H + L + C) / 3
        R1, S1, R2, S2 = 2 * P - L, 2 * P - H, P + (H - L), P - (H - L)
        ug, lg = max(R1, H), min(S1, L)
        lo, hi, t_end = pd.Timestamp(f'{d} {cfg.entry_from}'), pd.Timestamp(f'{d} {cfg.entry_to}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        c = g.Close.values
        idx = g.index
        pos, n = None, 0                                 # (side, kind, entry_ts, entry_px)

        def close(t_close, why):
            k = idx.searchsorted(t_close)
            if k >= len(idx):
                return False
            trades.append(fc.trade_row(CHARGES, pos[2], idx[k], pos[0], pos[3], float(g.Open.iloc[k]), why, fc.lot(d, cfg.lot_mode), kind=pos[1]))
            return True

        for i in range(1, len(c)):
            ct = idx[i] + pd.Timedelta(minutes=1)
            if ct > t_end:
                break
            if ct.minute == t_end.minute and ct.hour == t_end.hour:
                break
            sig = None
            if cfg.fade_r2_s2 and c[i - 1] <= R2 < c[i]:
                sig = (-1, 'fade', 'R2 fade')
            elif cfg.fade_r2_s2 and c[i - 1] >= S2 > c[i]:
                sig = (1, 'fade', 'S2 fade')
            elif c[i - 1] <= ug < c[i]:
                sig = (1, 'breakout', None)
            elif c[i - 1] >= lg > c[i]:
                sig = (-1, 'breakout', None)
            if pos and pos[1] == 'breakout' and ((pos[0] > 0 and c[i] < ug) or (pos[0] < 0 and c[i] > lg)):
                close(ct, 'back below R1/PDH' if pos[0] > 0 else 'back above S1/PDL'); pos = None
            if sig is None or not (lo <= ct <= hi) or n >= cfg.max_trades_per_day:
                continue
            if pos and pos[0] == sig[0]:
                continue
            if pos:
                close(ct, sig[2] if pos[1] == 'fade' and sig[1] == 'fade' else 'reversed'); pos = None
            if pos is None:
                k = idx.searchsorted(ct)
                if k < len(idx):
                    pos = (sig[0], sig[1], idx[k], float(g.Open.iloc[k])); n += 1
        if pos:
            close(t_end, 'time 15:15')
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
