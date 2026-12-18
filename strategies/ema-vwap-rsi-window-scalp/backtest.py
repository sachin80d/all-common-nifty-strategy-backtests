"""EMA(9) / VWAP / RSI option scalp in two time windows — NIFTY intraday ATM option buy, 2 lots.

Rules (defaults in strategy.json):
    Bars  : 5-min bars of NIFTY_F1; EMA(EMA_N 9), RSI(RSI_N 14) carried across sessions; session VWAP at each close.
    Entry : bars closing in WIN1 (09:20-10:45) or WIN2 (13:45-15:10): close > EMA, > VWAP, RSI > RSI_LONG (55) buys the
            ATM call; close < EMA, < VWAP, RSI < RSI_SHORT (45) the ATM put; nearest weekly, LOTS (2), at the bar's close
            (the next minute's open); ≤ MAX_TRADES (2) a session, one at a time.
    Exits : the future SL_PCT_INDEX (0.175) % against the entry level (stop); no progress — STALE_MINUTES (10) after
            entry the future is not beyond the entry level; T1 — the future T1_PCT_INDEX (0.3) % in favour books half and
            moves the rest's stop to the option's entry price; the rest exits on the first 5-min close back through the
            EMA or VWAP ("EMA/VWAP recross"); EXIT_TIME (15:10). Future-based exits sell the option at the next minute's open.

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
    name: str = 'ema9_vwap_rsi_option_scalp_time_windows'
    ema_n: int = int(os.environ.get('EMA_N', 9))
    rsi_n: int = int(os.environ.get('RSI_N', 14))
    rsi_long: float = float(os.environ.get('RSI_LONG', 55))
    rsi_short: float = float(os.environ.get('RSI_SHORT', 45))
    sl_pct_index: float = float(os.environ.get('SL_PCT_INDEX', 0.175))
    t1_pct_index: float = float(os.environ.get('T1_PCT_INDEX', 0.3))
    stale_minutes: int = int(os.environ.get('STALE_MINUTES', 10))
    win1_start: str = os.environ.get('WIN1_START', '09:20')
    win1_end: str = os.environ.get('WIN1_END', '10:45')
    win2_start: str = os.environ.get('WIN2_START', '13:45')
    win2_end: str = os.environ.get('WIN2_END', '15:10')
    max_trades: int = int(os.environ.get('MAX_TRADES', 2))
    exit_time: str = os.environ.get('EXIT_TIME', '15:10')
    lots: int = int(os.environ.get('LOTS', 2))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start - datetime.timedelta(days=10)) & (f1.index.date <= end)]
    b = fc.session_bars(f1, 5)
    b['ema'], b['rsi'] = ta.ema(b.Close, cfg.ema_n), ta.rsi(b.Close, cfg.rsi_n)
    b['vwap'] = ta.vwap(f1).reindex(b.close_ts - pd.Timedelta(minutes=1)).values
    T = lambda x: datetime.time.fromisoformat(x)
    wins = [(T(cfg.win1_start), T(cfg.win1_end)), (T(cfg.win2_start), T(cfg.win2_end))]
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        g = f1[f1.index.date == d]
        bd = b[b.index.date == d]
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        qty1 = fc.lot(d, cfg.lot_mode)
        n, busy = 0, None
        for _, x in bd.iterrows():
            ct = x.close_ts
            if n >= cfg.max_trades or (busy is not None and ct < busy) or not any(a <= ct.time() <= z for a, z in wins) or ct >= t_end:
                continue
            side = 1 if (x.Close > x.ema and x.Close > x.vwap and x.rsi > cfg.rsi_long) else \
                -1 if (x.Close < x.ema and x.Close < x.vwap and x.rsi < cfg.rsi_short) else 0
            if not side:
                continue
            k = day.atm(ct)
            s = day.sym(k, 'CE' if side > 0 else 'PE') if k else None
            e = day.at(s, ct) if s else None
            F0, _ = fc.price_at(g, ct)
            if e is None or F0 is None:
                continue
            ob = day.bars(s)
            px = lambda t: io.price_at_or_before(ob, min(t, t_end)) or e
            stop_lvl, t1_lvl = F0 * (1 - side * cfg.sl_pct_index / 100), F0 * (1 + side * cfg.t1_pct_index / 100)
            legs, half = [], False
            w = g[(g.index >= ct) & (g.index < t_end)]
            stale_t = ct + pd.Timedelta(minutes=cfg.stale_minutes)
            out = None
            for t, h, l, c in zip(w.index, w.High, w.Low, w.Close):
                if not half and ((l <= stop_lvl) if side > 0 else (h >= stop_lvl)):
                    out = (t + pd.Timedelta(minutes=1), 'index stop'); break
                if not half and ((h >= t1_lvl) if side > 0 else (l <= t1_lvl)):
                    half = True
                    legs.append((cfg.lots // 2, px(t + pd.Timedelta(minutes=1)), t + pd.Timedelta(minutes=1), 'T1'))
                if half:
                    cost = ob[(ob.index == t)]
                    if len(cost) and cost.Low.iloc[0] <= e:
                        out = (t, 'leg stop at cost', e); break
                if not half and t + pd.Timedelta(minutes=1) == stale_t and (c - F0) * side <= 0:
                    out = (stale_t, 'no progress'); break
                bar = bd[bd.close_ts == t + pd.Timedelta(minutes=1)]
                if len(bar):
                    r = bar.iloc[0]
                    if (r.Close < r.ema or r.Close < r.vwap) if side > 0 else (r.Close > r.ema or r.Close > r.vwap):
                        out = (r.close_ts, 'EMA/VWAP recross'); break
            rest = cfg.lots - (cfg.lots // 2 if half else 0)
            if out is None:
                legs.append((rest, px(t_end), t_end, 'time'))
            else:
                legs.append((rest, out[2] if len(out) > 2 else px(out[0]), out[0], out[1]))
            for nl, xp, xt, why in legs:
                qty = qty1 * nl
                gross = (xp - e) * qty
                brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
                trades.append(dict(date=d, entry_time=ct, exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty, orders=2,
                                   entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                                   taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
            n += 1
            busy = max(x[2] for x in legs)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
