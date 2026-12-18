"""Index wheel — NIFTY: sell ~1 %-of-spot monthly puts; if assigned, hold the future and sell calls.

Rules (defaults in strategy.json):
    Cycle : one step per monthly series at ENTRY_TIME (09:20) on its first session. FLAT → sell 1 OTM put of
            that month priced closest to PREMIUM_PCT (1 %) of spot. LONG → buy 1 near-month future and sell
            the OTM call priced closest to 1 % of spot.
    Expiry: options held to the expiry session's close, settled at intrinsic vs NIFTY spot's close. A put
            in the money → "assigned": state LONG. A call in the money while LONG → "called away": state
            FLAT. The future closes at each expiry's close (bought again next series while LONG).

Options: the current monthly's chain at 09:20 (far_month.py: options lake, or Dhan MONTH/1 where the lake
lacks it); the strike whose own price is closest to the target is sold at that price.

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import os
import sys
from dataclasses import dataclass

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import far_month as fm                        # noqa: E402
import fut_common as fc                       # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'index_wheel_1pct_premium_puts_calls_futures'
    premium_pct: float = float(os.environ.get('PREMIUM_PCT', 1.0))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=40), end + datetime.timedelta(days=45))
    fm.setup(days)
    f1 = fc.load('NIFTY_F1')
    spot = fc.load('NIFTY')
    sclose = spot.groupby(spot.index.date).Close.last()
    monthly = fm.monthly_expiries(days)
    state, trades = 'FLAT', []
    for E in monthly:
        prev = [m for m in monthly if m < E]
        sess = [d for d in days if prev and prev[-1] < d <= E and d.weekday() < 5]
        if not sess or not start <= sess[0] <= end:
            continue
        d, xd = sess[0], max(x for x in sess)
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        S = spot[spot.index < ts].Close.iloc[-1]
        typ = 'PE' if state == 'FLAT' else 'CE'
        ch = fm.chain_day(d, E)
        at = ch[(ch.index == ts) & (ch.typ == typ)] if not ch.empty else ch
        at = at[(at.strike < S) if typ == 'PE' else (at.strike > S)] if len(at) else at
        if at.empty:
            print(f'  skipped {d}: no {typ} chain'); continue
        r = at.iloc[(at.Open - S * cfg.premium_pct / 100).abs().argsort().iloc[0]]
        K, e = int(r.strike), float(r.Open)
        Sx = float(sclose.get(xd, float('nan')))
        settle = max(0.0, (K - Sx) if typ == 'PE' else (Sx - K))
        qty = fc.lot(d, cfg.lot_mode)
        gross = (e - settle) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=e * qty, buy=settle * qty, orders=2 if settle > 0 else 1, qty=qty)
        legs = [dict(gross=gross, brk=brk, tax=tax, slip=slip)]
        if state == 'LONG':
            F, ft = fc.price_at(f1, ts)
            fx = f1[f1.index.date == xd]
            Fx = float(fx.Close.iloc[-1])
            b2, t2, s2 = trade_costs(CHARGES, d, sell=Fx * qty, buy=F * qty, orders=2, qty=qty, kind='future')
            legs.append(dict(gross=(Fx - F) * qty, brk=b2, tax=t2, slip=s2))
        why = f'{"put" if typ == "PE" else "call"} expiry'
        if typ == 'PE' and settle > 0:
            state, why = 'LONG', 'put assigned'
        elif typ == 'CE' and settle > 0:
            state, why = 'FLAT', 'called away'
        G, B, T, SL = (sum(x[k] for x in legs) for k in ('gross', 'brk', 'tax', 'slip'))
        trades.append(dict(date=d, entry_time=ts, exit_time=pd.Timestamp(f'{xd} 15:30'), side='short', exit_reason=why, expiry=E,
                           option=typ, strike=K, qty=qty, orders=2 + 2 * (len(legs) - 1), entry_px=round(e, 2), exit_px=round(settle, 2),
                           gross_pnl=round(G, 2), slippage=SL, brokerage=B, taxes=T, net_pnl=round(G - SL - B - T, 2), margin=200_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
