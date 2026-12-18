"""Session before the weekly expiry: long ATM straddle when OI-PCR is neutral, VIX is low and the future sits on VWAP — NIFTY options.

Rules (defaults in strategy.json): on the session whose next session is the nearest weekly's last one, at
ENTRY_TIME (10:00): that weekly's put OI / call OI (every stored strike, the bar ending at 10:00) within PCR_MIN..PCR_MAX (0.9..1.1);
India VIX's previous close < VIX_MAX (16); NIFTY_F1 (open of 10:00) within VWAP_BAND_PCT (0.1) % of its session VWAP (bar ending 10:00).
Buy the ATM call and put (strike nearest the parity forward), 1 lot each. Stop: the straddle has lost SL_PCT (80) %; target: gained
TARGET_PCT (40) % (pos_options.walk on_opens: each minute's open value); EXIT_TIME 15:00.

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

import pos_options as po                      # noqa: E402


@dataclass
class Config:
    name: str = 'pre_expiry_long_atm_straddle_low_vix_neutral_pcr'
    entry_time: str = os.environ.get('ENTRY_TIME', '10:00')
    pcr_min: float = float(os.environ.get('PCR_MIN', 0.9))
    pcr_max: float = float(os.environ.get('PCR_MAX', 1.1))
    vix_max: float = float(os.environ.get('VIX_MAX', 16.0))
    vwap_band_pct: float = float(os.environ.get('VWAP_BAND_PCT', 0.1))
    target_pct: float = float(os.environ.get('TARGET_PCT', 40))
    sl_pct: float = float(os.environ.get('SL_PCT', 80))
    exit_time: str = os.environ.get('EXIT_TIME', '15:00')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    vw = ta.vwap(f1[(f1.index.date >= start) & (f1.index.date <= end)])
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    sess = io.sessions(start, end + datetime.timedelta(days=10))
    trades = []
    for k, d in enumerate(sess[:-1]):
        if d > end:
            break
        day = io.Day(d)
        if not day.ok or day.expiry != sess[k + 1] or 'OI' not in day.ch:
            continue
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        tb = ts - pd.Timedelta(minutes=1)
        pv = vc[vc.index < d]
        if pv.empty or pv.iloc[-1] >= cfg.vix_max:
            continue
        at = day.ch[day.ch.index == tb]
        oi = at.groupby(at.symbol.str[-2:]).OI.sum()
        if oi.get('CE', 0) <= 0 or not (cfg.pcr_min <= oi.get('PE', 0) / oi['CE'] <= cfg.pcr_max):
            continue
        fp, _ = fc.price_at(f1[f1.index.date == d], ts)
        v = vw.get(tb, np.nan)
        if fp is None or not np.isfinite(v) or abs(fp / v - 1) * 100 > cfg.vwap_band_pct:
            continue
        K = day.atm(ts)
        legs = {'C': (day.sym(K, 'CE'), 1), 'P': (day.sym(K, 'PE'), 1)}
        ent = {k_: day.at(s, ts) for k_, (s, _) in legs.items()}
        if any(not x for x in ent.values()):
            continue
        D = sum(ent.values())
        r = po.walk(legs, ent, ts, pd.Timestamp(f'{d} {cfg.exit_time}'), stop_value=-(1 - cfg.sl_pct / 100) * D,
                    target_value=-(1 + cfg.target_pct / 100) * D, stop_reason=f'-{cfg.sl_pct:g}%', target_reason=f'+{cfg.target_pct:g}%',
                    time_reason='time exit', on_opens=True)
        if r is None:
            continue
        X = sum(r['exit_px'].values())
        qty = fc.lot(d, cfg.lot_mode)
        gross = (X - D) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=X * qty, buy=D * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='long', exit_reason=r['reason'], strike=K, qty=qty, orders=4,
                           entry_px=round(D, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=round(D * qty)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
