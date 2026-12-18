"""Rolling ATM straddle — NIFTY intraday short straddle re-centred when the index moves.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (10:00) sell the ATM call and put of the nearest weekly; the index level
            then is the reference.
    Roll  : when NIFTY spot (any 1-min high / low) is ROLL_TRIGGER_PCT (0.4) % or more from the reference,
            buy both back and sell a new ATM straddle at the next minute's open; the reference
            resets. Each straddle is its own trade ("roll"). At most MAX_STRADDLES (3) a day; a
            trigger on the last one closes it ("roll cap - flat") and the day stays flat.
    Exit  : whatever is open at EXIT_TIME (15:15) (the open of that bar). No stop.

ATM: strike nearest the parity forward of the bar ending at the entry instant (intra_options).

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
    name: str = 'rolling_atm_straddle_spot_move_roll'
    entry_time: str = os.environ.get('ENTRY_TIME', '10:00')
    roll_trigger_pct: float = float(os.environ.get('ROLL_TRIGGER_PCT', 0.4))
    max_straddles: int = int(os.environ.get('MAX_STRADDLES', 3))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


SPOT = None


def row(d, t0, t1, k, e, x, why, qty, day):
    gross = (e['CE'] + e['PE'] - x['CE'] - x['PE']) * qty
    brk, tax, slip = trade_costs(CHARGES, d, sell=(e['CE'] + e['PE']) * qty, buy=(x['CE'] + x['PE']) * qty, orders=4, qty=qty)
    return dict(date=d, entry_time=t0, exit_time=t1, side='short', exit_reason=why, expiry=day.expiry, strike=k, qty=qty, orders=4,
                entry_px=round(e['CE'] + e['PE'], 2), exit_px=round(x['CE'] + x['PE'], 2),
                gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000)


def run_day(d, cfg):
    day = io.Day(d)
    if not day.ok:
        return [], 'no chain'
    t, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
    win = SPOT[(SPOT.index >= t - pd.Timedelta(minutes=1)) & (SPOT.index < t_end)]
    sp = win.Close
    qty = fc.lot(d, cfg.lot_mode)
    out = []
    for n in range(cfg.max_straddles):
        k = day.atm(t)
        if k is None:
            return out, 'no forward'
        e = {c: day.at(day.sym(k, c), t) for c in ('CE', 'PE')}
        if None in e.values():
            return out, 'no entry price'
        ref = sp[sp.index < t]
        if ref.empty:
            return out, 'no spot'
        ref = float(ref.iloc[-1])
        w = win[win.index >= t]
        mv = w[((w.High / ref - 1) * 100 >= cfg.roll_trigger_pct) | ((1 - w.Low / ref) * 100 >= cfg.roll_trigger_pct)]
        if len(mv) and mv.index[0] + pd.Timedelta(minutes=1) < t_end:
            t2 = mv.index[0] + pd.Timedelta(minutes=1)
            x = {c: io.price_at_or_before(day.bars(day.sym(k, c)), t2) for c in ('CE', 'PE')}
            last = n == cfg.max_straddles - 1
            out.append(row(d, t, t2, k, e, x, 'roll cap - flat' if last else 'roll', qty, day))
            if last:
                return out, None
            t = t2
            continue
        x = {c: io.price_at_or_before(day.bars(day.sym(k, c)), t_end) for c in ('CE', 'PE')}
        if None in x.values():
            return out, 'no exit price'
        out.append(row(d, t, t_end, k, e, x, 'time', qty, day))
        return out, None
    return out, None


def run_period(cfg, start, end):
    global SPOT
    SPOT = fc.load('NIFTY')
    trades, skips = [], {}
    for d in io.sessions(start, end):
        t, why = run_day(d, cfg)
        trades += t
        if why:
            skips[why] = skips.get(why, 0) + 1
    if skips:
        print('  skipped:', skips)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
