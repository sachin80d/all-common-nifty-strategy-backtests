"""Staggered multi-entry ATM straddle — four 1-lot straddles at 09:40, 09:50, 10:10, 10:30 — NIFTY intraday.

Rules (defaults in strategy.json): at each of ENTRY_TIMES sell the ATM call and put of the nearest weekly, 1
each — a separate tranche; each leg of each tranche stops LEG_SL_PCT (30) % above its own sale; everything open at EXIT_TIME 15:15.
Each tranche is its own trade row.

This runs late-morning-straddle-trailing-legs's engine (no trail) once per entry time on this folder and merges the trades.

    python backtest.py 2021-10-01 2026-09-30
"""
import argparse
import datetime
import importlib.util
import json
import os
import sys
from dataclasses import asdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    'straddle_engine', os.path.join(os.path.dirname(HERE), 'late-morning-straddle-trailing-legs', 'backtest.py'))
engine = importlib.util.module_from_spec(_spec)
sys.modules['straddle_engine'] = engine
_spec.loader.exec_module(engine)
engine.use_strategy(HERE)
ENTRY_TIMES = os.environ.get('ENTRY_TIMES', '09:40,09:50,10:10,10:30').split(',')


def config(t='09:40'):
    return engine.Config(name='staggered_multi_entry_atm_straddle', entry_time=t, exit_time=os.environ.get('EXIT_TIME', '15:15'),
                         leg_sl_pct=float(os.environ.get('LEG_SL_PCT', 30)), entry_px='open', trail_x=1e9, trail_y=0)


def run_all(start, end, lot_mode='fixed'):
    frames, skips = [], []
    for t in ENTRY_TIMES:
        cfg = config(t)
        cfg.lot_mode = lot_mode
        df, sk = engine.run_period(cfg, start, end)
        frames.append(df)
        skips += sk
    return pd.concat(frames).sort_values(['date', 'entry_time']).reset_index(drop=True), skips


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('start', nargs='?', default='2021-10-01')
    ap.add_argument('end', nargs='?', default='2026-09-30')
    a = ap.parse_args()
    start, end = datetime.date.fromisoformat(a.start), datetime.date.fromisoformat(a.end)
    df, skips = run_all(start, end)
    engine.report(df, skips, config(), start, end)
