"""Session before the weekly expiry: short straddle (neutral) or a strangle skewed toward the regime — NIFTY weekly options.

Rules (defaults in strategy.json): on the session whose next session is the nearest weekly's last one, at
ENTRY_TIME (15:00), from NIFTY_F1 daily bars up to yesterday plus today's open: gap = today's open vs yesterday's close; RSI(14), EMA(20),
ADX(14) as of yesterday. Neutral when |gap| < GAP_PCT (0.3) %, RSI_LOW < RSI < RSI_HIGH (40..60) and ADX < ADX_MAX (20); otherwise four
votes (gap sign beyond 0.3 %, yesterday's candle colour, RSI vs 50, close vs EMA) — positive bullish, negative bearish, zero neutral.
Neutral: sell the ATM call and put; bullish: the put NEAR_STEPS (1) strike below ATM and the call FAR_STEPS (3) above; bearish the mirror;
1 lot each. Stop: the pair costs SL_MULT (2) × the credit (each minute's open value, pos_options.walk on_opens). Exit: the expiry session's
last print.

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
    name: str = 'pre_expiry_regime_straddle_or_skewed_strangle'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:00')
    gap_pct: float = float(os.environ.get('GAP_PCT', 0.3))
    rsi_n: int = int(os.environ.get('RSI_N', 14))
    rsi_low: float = float(os.environ.get('RSI_LOW', 40))
    rsi_high: float = float(os.environ.get('RSI_HIGH', 60))
    ema_n: int = int(os.environ.get('EMA_N', 20))
    adx_n: int = int(os.environ.get('ADX_N', 14))
    adx_max: float = float(os.environ.get('ADX_MAX', 20))
    near_steps: int = int(os.environ.get('NEAR_STEPS', 1))
    far_steps: int = int(os.environ.get('FAR_STEPS', 3))
    sl_mult: float = float(os.environ.get('SL_MULT', 2.0))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    dd = ta.daily(f1[f1.index.date <= end])
    rsi, ema, adx = ta.rsi(dd.Close, cfg.rsi_n), ta.ema(dd.Close, cfg.ema_n), ta.adx(dd, cfg.adx_n)[0]
    dates = list(dd.index.date)
    sess = io.sessions(start, end + datetime.timedelta(days=10))
    trades = []
    for k, d in enumerate(sess[:-1]):
        if d > end or d not in dates:
            continue
        day = io.Day(d)
        if not day.ok or day.expiry != sess[k + 1]:
            continue
        j = dates.index(d) - 1
        if j < 1:
            continue
        gap = (dd.Open.iloc[j + 1] / dd.Close.iloc[j] - 1) * 100
        r, e, a = rsi.iloc[j], ema.iloc[j], adx.iloc[j]
        if abs(gap) < cfg.gap_pct and cfg.rsi_low < r < cfg.rsi_high and a < cfg.adx_max:
            reg = 0
        else:
            v = (np.sign(gap) if abs(gap) >= cfg.gap_pct else 0) + np.sign(dd.Close.iloc[j] - dd.Open.iloc[j]) + np.sign(r - 50) + np.sign(dd.Close.iloc[j] - e)
            reg = int(np.sign(v))
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        K = day.atm(ts)
        if K is None:
            continue
        i = day.strikes.index(K)
        if reg == 0:
            kc, kp = K, K
        else:
            nc, np_ = (cfg.far_steps, cfg.near_steps) if reg > 0 else (cfg.near_steps, cfg.far_steps)
            if i - np_ < 0 or i + nc >= len(day.strikes):
                continue
            kc, kp = day.strikes[i + nc], day.strikes[i - np_]
        legs = {'C': (day.sym(kc, 'CE'), -1), 'P': (day.sym(kp, 'PE'), -1)}
        ent = {k_: day.at(s, ts) for k_, (s, _) in legs.items()}
        if any(not x for x in ent.values()):
            continue
        C = sum(ent.values())
        r_ = po.walk(legs, ent, ts, pd.Timestamp(f'{day.expiry} 15:29'), stop_value=cfg.sl_mult * C, stop_reason=f'{cfg.sl_mult:g}x credit',
                     time_reason='expiry', on_opens=True)
        if r_ is None:
            continue
        X = sum(r_['exit_px'].values())
        qty = fc.lot(d, cfg.lot_mode)
        gross = (C - X) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=C * qty, buy=X * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r_['exit_ts'], side='short', exit_reason=r_['reason'],
                           regime={0: 'neutral', 1: 'bullish', -1: 'bearish'}[reg], call=kc, put=kp, qty=qty, orders=4, entry_px=round(C, 2),
                           exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
