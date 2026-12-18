"""Option buying at ₹80+ on a new closing high with RSI > 60 — NIFTY intraday.

Rules (defaults in strategy.json):
    Strikes: at each window's start (WIN1 09:30, WIN2 13:00), per side, the nearest-weekly option within ATM ±
            STRIKES_AROUND (10) priced ≥ PREMIUM_FLOOR (₹80) and closest to it.
    Signal: on each option's own 1-min closes from the open: a close above every earlier close of the day and RSI(RSI_N
            14) of those closes > RSI_LEVEL (60).
    Entry : inside WIN1 (09:30-11:00) or WIN2 (13:00-15:00), the first minute either option signals (the call wins a tie),
            at that minute's close; one trade at a time, ≤ MAX_TRADES (4) a day.
    Exits : stop SL_PCT (30) % below the price paid; once up TRAIL_ARM_PCT (30) % the stop goes to cost and then trails
            TRAIL_PCT (30) % of the price paid behind the best price; EXIT_TIME 15:15.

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
    name: str = 'option_buying_premium80_dayhigh_rsi60'
    premium_floor: float = float(os.environ.get('PREMIUM_FLOOR', 80.0))
    strikes_around: int = int(os.environ.get('STRIKES_AROUND', 10))
    rsi_n: int = int(os.environ.get('RSI_N', 14))
    rsi_level: float = float(os.environ.get('RSI_LEVEL', 60))
    sl_pct: float = float(os.environ.get('SL_PCT', 30))
    trail_arm_pct: float = float(os.environ.get('TRAIL_ARM_PCT', 30))
    trail_pct: float = float(os.environ.get('TRAIL_PCT', 30))
    win1_start: str = os.environ.get('WIN1_START', '09:30')
    win1_end: str = os.environ.get('WIN1_END', '11:00')
    win2_start: str = os.environ.get('WIN2_START', '13:00')
    win2_end: str = os.environ.get('WIN2_END', '15:00')
    max_trades: int = int(os.environ.get('MAX_TRADES', 4))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def manage(b, e, ts, t_end, cfg):
    stop, best, armed = e * (1 - cfg.sl_pct / 100), e, False
    w = b[(b.index > ts) & (b.index < t_end)]
    for t, o, h, l in zip(w.index, w.Open, w.High, w.Low):
        if l <= stop:
            return min(stop, o), t, 'trail' if armed else 'stop'
        best = max(best, h)
        if best >= e * (1 + cfg.trail_arm_pct / 100):
            armed = True
            new = max(e, best - e * cfg.trail_pct / 100)
            if new > stop:
                stop = new
                if l <= stop:
                    return stop, t, 'trail'
    return io.price_at_or_before(b, t_end), t_end, 'time'


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        qty = fc.lot(d, cfg.lot_mode)
        n, busy = 0, None
        for ws, we in ((cfg.win1_start, cfg.win1_end), (cfg.win2_start, cfg.win2_end)):
            t0, t1 = pd.Timestamp(f'{d} {ws}'), pd.Timestamp(f'{d} {we}')
            k = day.atm(t0)
            if k is None or t0 not in day.close.index:
                continue
            row = day.close.loc[t0 - pd.Timedelta(minutes=1)] if (t0 - pd.Timedelta(minutes=1)) in day.close.index else day.close.loc[t0]
            pick, sig = {}, {}
            for typ in ('CE', 'PE'):
                c = [(int(s[len(day.p):-2]), p) for s, p in row.items() if s.endswith(typ) and p == p and p >= cfg.premium_floor
                     and abs(int(s[len(day.p):-2]) - k) <= cfg.strikes_around * 50]
                if not c:
                    continue
                kk = min(c, key=lambda x: x[1])[0]
                s = day.sym(kk, typ)
                cl = day.close[s].dropna()
                r = ta.rsi(cl, cfg.rsi_n)
                newhigh = cl > cl.cummax().shift()
                sig[typ] = cl.index[(newhigh & (r > cfg.rsi_level)).values]
                pick[typ] = s
            cands = sorted([(t, 0 if typ == 'CE' else 1, typ) for typ, ts_ in sig.items() for t in ts_ if t0 <= t < t1])
            for t, _, typ in cands:
                if n >= cfg.max_trades or (busy is not None and t < busy):
                    continue
                s = pick[typ]
                e = float(day.close.loc[t, s])
                xp, xt, why = manage(day.bars(s), e, t, t_end, cfg)
                gross = (xp - e) * qty
                brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
                # the close of bar t is the price at instant t + 1 min
                trades.append(dict(date=d, entry_time=t + pd.Timedelta(minutes=1), exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty, orders=2,
                                   entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                                   taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
                n += 1
                busy = xt + pd.Timedelta(minutes=1)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
