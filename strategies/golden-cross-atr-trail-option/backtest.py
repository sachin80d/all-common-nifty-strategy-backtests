"""15-min SMA 50/200 cross → buy the ATM option, ATR trail on the future, held overnight — NIFTY weekly options, positional.

Rules (defaults in strategy.json): 15-min session-anchored bars of NIFTY_F1 (rolled, unadjusted, continuous); SMA(50),
SMA(200), Wilder ATR(14). On a bar closing ENTRY_START..ENTRY_END (09:30..15:00) with India VIX's previous close VIX_MIN..VIX_MAX
(11..22): the fast SMA crossing above the slow buys 1 lot of the ATM call (strike nearest the parity forward), crossing below the ATM put;
nearest expiry with ≥ MIN_DTE (1) day left; at the bar's close; one position at a time. Trail on the future, on 15-min closes: starts ATR_MULT
(2) × ATR from the entry close and only ratchets in favour; a close through it sells at that bar's close ('ATR trail'). The opposite cross
exits and (VIX permitting) enters the other side. On the option's expiry day it is sold at ROLL_TIME (15:15) and the same side bought ATM
on the next expiry ('roll').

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
    name: str = 'atm_option_buy_15min_trend_atr_trail'
    fast_ma: int = int(os.environ.get('FAST_MA', 50))
    slow_ma: int = int(os.environ.get('SLOW_MA', 200))
    atr_n: int = int(os.environ.get('ATR_N', 14))
    atr_mult: float = float(os.environ.get('ATR_MULT', 2.0))
    vix_min: float = float(os.environ.get('VIX_MIN', 11.0))
    vix_max: float = float(os.environ.get('VIX_MAX', 22.0))
    entry_start: str = os.environ.get('ENTRY_START', '09:30')
    entry_end: str = os.environ.get('ENTRY_END', '15:00')
    min_dte: int = int(os.environ.get('MIN_DTE', 1))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    adj = fc.load('NIFTY_F1')
    adj = adj[(adj.index.date >= start - datetime.timedelta(days=60)) & (adj.index.date <= end + datetime.timedelta(days=10))]
    b = fc.session_bars(adj, 15)
    f, s = ta.sma(b.Close, cfg.fast_ma), ta.sma(b.Close, cfg.slow_ma)
    atr = ta.atr(b, cfg.atr_n)
    cross = np.sign(f - s).diff().fillna(0)
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    trades, pos = [], None

    def vix_ok(d):
        pv = vc[vc.index < d]
        return len(pv) and cfg.vix_min <= pv.iloc[-1] <= cfg.vix_max

    def open_(t, side):
        d = t.date()
        lab = next((l for l in io.labels_from(d) if ((io.last_session(l) or l) - d).days >= cfg.min_dte), None)
        day = io.Day(d, label=lab) if lab else None
        if day is None or not day.ok:
            return None
        K = day.atm(t)
        if K is None:
            return None
        sy = day.sym(K, 'CE' if side > 0 else 'PE')
        e = day.at(sy, t)
        return dict(t=t, side=side, sym=sy, label=lab, expiry=day.expiry, e=e) if e else None

    def close(p, t, why):
        day = io.Day(t.date(), label=p['label'])
        x = day.at(p['sym'], t) if day.ok else None
        if x is None and day.ok:
            x = io.price_at_or_before(day.bars(p['sym']), t)
        if x is None:
            print(f"  {p['t']}: {p['sym']} not priced at {t}"); return
        qty = fc.lot(p['t'].date(), cfg.lot_mode)
        gross = (x - p['e']) * qty
        brk, tax, slip = trade_costs(CHARGES, p['t'].date(), sell=x * qty, buy=p['e'] * qty, orders=2, qty=qty)
        trades.append(dict(date=p['t'].date(), entry_time=p['t'], exit_time=t, side='long', exit_reason=why, symbol=p['sym'], qty=qty, orders=2,
                           entry_px=round(p['e'], 2), exit_px=round(x, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=round(p['e'] * qty)))

    for i in range(1, len(b)):
        ct = b.close_ts.iloc[i]
        d = ct.date()
        if d < start:
            continue
        if pos and ct > pd.Timestamp(f"{pos['expiry']} {cfg.roll_time}") - pd.Timedelta(minutes=15) and d == pos['expiry']                 and ct >= pd.Timestamp(f'{d} {cfg.roll_time}'):
            t = pd.Timestamp(f'{d} {cfg.roll_time}')
            close(pos, t, 'roll')
            side, trail = pos['side'], pos['trail']
            pos = open_(t, side)
            if pos:
                pos['trail'] = trail
        if pos:
            c = b.Close.iloc[i]
            if (c < pos['trail']) if pos['side'] > 0 else (c > pos['trail']):
                close(pos, ct, 'ATR trail'); pos = None
            else:
                nt = c - pos['side'] * cfg.atr_mult * atr.iloc[i]
                pos['trail'] = max(pos['trail'], nt) if pos['side'] > 0 else min(pos['trail'], nt)
        cx = cross.iloc[i]
        if cx and d <= end and pd.Timestamp(f'{d} {cfg.entry_start}') <= ct <= pd.Timestamp(f'{d} {cfg.entry_end}'):
            side = 1 if cx > 0 else -1
            if pos and pos['side'] != side:
                close(pos, ct, 'opposite cross'); pos = None
            if pos is None and vix_ok(d):
                pos = open_(ct, side)
                if pos:
                    pos['trail'] = b.Close.iloc[i] - side * cfg.atr_mult * atr.iloc[i]
        if d > end and pos is None:
            break
    if pos:
        close(pos, pd.Timestamp(f"{min(end, pos['expiry'])} 15:15"), 'end of test')
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
