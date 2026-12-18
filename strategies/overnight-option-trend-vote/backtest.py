"""BTST OTM option buy on a 4-of-5 trend-confluence score — NIFTY, 15:00 → next session 09:40.

Rules (defaults in strategy.json):
    Score : at ENTRY_TIME (15:00), five votes on NIFTY_F1: price vs the session VWAP; RSI(RSI_N 14) of 15-min closes > RSI_BULL (55) /
            < RSI_BEAR (45); yesterday's daily ADX(14) > ADX_MIN (20) with +DI vs −DI; 15-min EMA(9) vs EMA(21); 15-min
            Supertrend(10, 3). ≥ MIN_SCORE (4) bull → buy the call one strike above ATM; ≥ 4 bear → the put one strike below.
            Skip if yesterday's India VIX > VIX_MAX (20). Expiry: the nearest weekly not expiring today or the next session.
    Exit  : EXIT_TIME (09:40) next session. STOP_PCT 0 = none.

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
import intra_options as io                    # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'btst_otm_option_buy_confluence_score'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '09:40')
    min_score: int = int(os.environ.get('MIN_SCORE', 4))
    vix_max: float = float(os.environ.get('VIX_MAX', 20))
    rsi_bull: float = float(os.environ.get('RSI_BULL', 55))
    rsi_bear: float = float(os.environ.get('RSI_BEAR', 45))
    adx_min: float = float(os.environ.get('ADX_MIN', 20))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start - datetime.timedelta(days=60)) & (f1.index.date <= end + datetime.timedelta(days=7))]
    b = fc.session_bars(f1, 15)
    b['rsi'], b['e9'], b['e21'] = ta.rsi(b.Close), ta.ema(b.Close, 9), ta.ema(b.Close, 21)
    b['st'], _ = ta.supertrend(b, 10, 3.0)
    dd = ta.daily(f1)
    adx, pdi, ndi = ta.adx(dd, 14)
    adx.index = pdi.index = ndi.index = dd.index.date
    vw = ta.vwap(f1)
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    days = io.sessions(start, end + datetime.timedelta(days=7))
    trades = []
    for d, n in zip(days, days[1:]):
        if d > end:
            break
        pv = vc[vc.index < d]
        if not len(pv) or pv.iloc[-1] > cfg.vix_max:
            continue
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        bb = b[b.close_ts <= ts]
        g = f1[(f1.index.date == d) & (f1.index < ts)]
        prev = [x for x in adx.index if x < d]
        if bb.empty or g.empty or not prev:
            continue
        r, px, v, p = bb.iloc[-1], float(g.Close.iloc[-1]), float(vw[vw.index < ts].iloc[-1]), prev[-1]
        votes = [1 if px > v else -1, 1 if r.rsi > cfg.rsi_bull else -1 if r.rsi < cfg.rsi_bear else 0,
                 (1 if pdi[p] > ndi[p] else -1) if adx[p] > cfg.adx_min else 0, 1 if r.e9 > r.e21 else -1, int(r.st)]
        bull, bear = sum(x > 0 for x in votes), sum(x < 0 for x in votes)
        side = 1 if bull >= cfg.min_score else -1 if bear >= cfg.min_score else 0
        if not side:
            continue
        labs = [l for l in io.lx()[d] if io.last_session(l) not in (d, n)]
        if not labs:
            continue
        day = io.Day(d, label=labs[0])
        k = day.atm(ts) if day.ok else None
        if k is None:
            continue
        i = day.strikes.index(k)
        kk = day.strikes[min(i + 1, len(day.strikes) - 1)] if side > 0 else day.strikes[max(i - 1, 0)]
        s = day.sym(kk, 'CE' if side > 0 else 'PE')
        e = day.at(s, ts)
        nd = io.Day(n, label=labs[0])
        x = io.price_at_or_before(nd.bars(s), pd.Timestamp(f'{n} {cfg.exit_time}')) if nd.ok else None
        if e is None or x is None:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = (x - e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=x * qty, buy=e * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=pd.Timestamp(f'{n} {cfg.exit_time}'), side='long', exit_reason=f'next session {cfg.exit_time}',
                           symbol=s, score=bull - bear, qty=qty, orders=2, entry_px=round(e, 2), exit_px=round(x, 2), gross_pnl=round(gross, 2),
                           slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
