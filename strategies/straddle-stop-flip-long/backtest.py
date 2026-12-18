"""Short straddle, a stopped leg flips to a long option — NIFTY intraday.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (09:20) sell the ATM call and put of the nearest weekly, 1 each.
    Stop  : each short leg at SHORT_SL_PCT (30) % above its fill (at the level, or the worse open).
    Reverse: a stopped short → buy an option of the SAME type, REVERSE_MODE REVERSE_ASAP = the new ATM at the
            next minute's open; REVERSE_COST = the same strike once it trades back to the short's entry.
            ≤ MAX_REVERSALS (1) a side, none after NO_REVERSE_AFTER (14:30). The long has a stop LONG_SL_PCT
            (20) % below its fill and a target LONG_TARGET_PCT (0 = none) above.
    Exit  : everything open at EXIT_TIME (15:15). Each leg instance is its own trade.

    python backtest.py 2021-10-01 2026-09-30
"""
import os
import sys
from dataclasses import dataclass

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'short_straddle_sl_flip_to_long_leg'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    short_sl_pct: float = float(os.environ.get('SHORT_SL_PCT', 30))
    reverse_mode: str = os.environ.get('REVERSE_MODE', 'REVERSE_ASAP')
    long_sl_pct: float = float(os.environ.get('LONG_SL_PCT', 20))
    long_target_pct: float = float(os.environ.get('LONG_TARGET_PCT', 0))
    max_reversals: int = int(os.environ.get('MAX_REVERSALS', 1))
    no_reverse_after: str = os.environ.get('NO_REVERSE_AFTER', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def row(d, s, side, t0, e, t1, x, why, qty):
    gross = (x - e) * side * qty
    sell, buy = (e, x) if side < 0 else (x, e)
    brk, tax, slip = trade_costs(CHARGES, d, sell=sell * qty, buy=buy * qty, orders=2, qty=qty)
    return dict(date=d, entry_time=t0, exit_time=t1, side='short' if side < 0 else 'long', exit_reason=why, symbol=s, qty=qty, orders=2,
                entry_px=round(e, 2), exit_px=round(x, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                net_pnl=round(gross - slip - brk - tax, 2), margin=70_000 if side < 0 else round(e * qty))


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        t0, t_end, t_last = (pd.Timestamp(f'{d} {x}') for x in (cfg.entry_time, cfg.exit_time, cfg.no_reverse_after))
        k = day.atm(t0) if day.ok else None
        if k is None:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        for typ in ('CE', 'PE'):
            s = day.sym(k, typ)
            b = day.bars(s)
            e = day.at(s, t0)
            if e is None:
                continue
            hit = io.short_leg_exit(b, e, t0, t_end, e * (1 + cfg.short_sl_pct / 100))
            if hit is None:
                trades.append(row(d, s, -1, t0, e, t_end, io.price_at_or_before(b, t_end), 'time', qty)); continue
            trades.append(row(d, s, -1, t0, e, hit[1], hit[0], 'short stop', qty))
            if cfg.max_reversals < 1:
                continue
            after = hit[1] + pd.Timedelta(minutes=1)
            if cfg.reverse_mode == 'REVERSE_ASAP':
                k2 = day.atm(after)
                s2 = day.sym(k2, typ) if k2 else None
                t2, e2 = after, day.at(s2, after) if s2 else None
            else:
                s2 = s
                w = b[(b.index >= after) & (b.index <= t_last)]
                bk = w[w.Low <= e]
                t2, e2 = (bk.index[0], min(e, float(bk.Open.iloc[0]))) if len(bk) else (None, None)
            if e2 is None or t2 > t_last:
                continue
            b2 = day.bars(s2)
            st = io.long_leg_exit(b2, e2, t2, t_end, e2 * (1 - cfg.long_sl_pct / 100))
            tg = None
            if cfg.long_target_pct > 0:
                w = b2[(b2.index >= t2) & (b2.index < t_end)]
                h = w[w.High >= e2 * (1 + cfg.long_target_pct / 100)]
                tg = (max(e2 * (1 + cfg.long_target_pct / 100), float(h.Open.iloc[0])), h.index[0]) if len(h) else None
            if st and (tg is None or st[1] <= tg[1]):
                trades.append(row(d, s2, 1, t2, e2, st[1], st[0], 'long stop', qty))
            elif tg:
                trades.append(row(d, s2, 1, t2, e2, tg[1], tg[0], 'long target', qty))
            else:
                trades.append(row(d, s2, 1, t2, e2, t_end, io.price_at_or_before(b2, t_end), 'time', qty))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
