"""First 5-minute candle break, ATM option buy — NIFTY intraday.

Rules (defaults in strategy.json):
    Candle: the 09:15-09:20 (CANDLE_MINUTES) high / low of NIFTY_F1.
    Entry : after it, the first minute trading above the candle high buys the ATM call of the
            nearest weekly; below the low, the ATM put. One trade a day, none after LAST_ENTRY
            (14:30). GAP_ONLY (off) would trade only gap-up opens.
    Exits : the future SL_INDEX_PTS (30) against the broken level (stop), TARGET_RR × 30 in favour
            (target), or EXIT_TIME (15:15).

Option prices: the close of the minute in which the future crossed the level (the breaking or
exit tick is inside that minute; the option's last print in it is the nearest stand-in). ATM =
strike nearest the parity forward at the candle's end. A minute touching both stop and target is a stop.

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
    name: str = 'first_5min_candle_break_option_buy'
    candle_minutes: int = int(os.environ.get('CANDLE_MINUTES', 5))
    sl_index_pts: float = float(os.environ.get('SL_INDEX_PTS', 30))
    target_rr: float = float(os.environ.get('TARGET_RR', 2.0))
    gap_only: bool = os.environ.get('GAP_ONLY', '0') == '1'
    gap_min_pct: float = float(os.environ.get('GAP_MIN_PCT', 0.0))
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    fclose = f1.groupby(f1.index.date).Close.last()
    trades, skips = [], {}
    for d in io.sessions(start, end):
        fb = f1[f1.index.date == d]
        if len(fb) < 30:
            continue
        t0 = pd.Timestamp(f'{d} 09:15') + pd.Timedelta(minutes=cfg.candle_minutes)
        c = fb[fb.index < t0]
        hi, lo = c.High.max(), c.Low.min()
        if cfg.gap_only:
            prev = fclose[fclose.index < d]
            if not len(prev) or fb.Open.iloc[0] <= prev.iloc[-1] * (1 + cfg.gap_min_pct / 100):
                continue
        w = fb[(fb.index >= t0) & (fb.index <= pd.Timestamp(f'{d} {cfg.last_entry}'))]
        br = w[(w.High > hi) | (w.Low < lo)]
        if br.empty:
            skips['no break'] = skips.get('no break', 0) + 1; continue
        ts = br.index[0]
        up = br.High.iloc[0] > hi
        if up and br.Low.iloc[0] < lo:
            up = br.Open.iloc[0] >= (hi + lo) / 2              # both in one minute: the side nearer the open
        typ, lvl, sg = ('CE', hi, 1) if up else ('PE', lo, -1)
        day = io.Day(d)
        k = day.atm(t0) if day.ok else None
        if k is None:
            skips['no chain'] = skips.get('no chain', 0) + 1; continue
        b = day.bars(day.sym(k, typ))
        e = b[b.index == ts]
        if e.empty:
            skips['option did not trade in the break minute'] = skips.get('option did not trade in the break minute', 0) + 1; continue
        e = float(e.Close.iloc[0])
        stop, tgt = lvl - sg * cfg.sl_index_pts, lvl + sg * cfg.target_rr * cfg.sl_index_pts
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        after = fb[(fb.index > ts) & (fb.index < t_end)]
        hs = after[(after.Low <= stop) if sg > 0 else (after.High >= stop)]
        ht = after[(after.High >= tgt) if sg > 0 else (after.Low <= tgt)]
        cand = [(hs.index[0], 'index stop')] if len(hs) else []
        if len(ht) and (not cand or ht.index[0] < cand[0][0]):
            cand = [(ht.index[0], 'index target')]
        if cand:
            xt, why = cand[0]
            xb = b[b.index <= xt]
            xp = float(xb.Close.iloc[-1]) if len(xb) else None
        else:
            xt, why, xp = t_end, 'time', io.price_at_or_before(b, t_end)
        if xp is None:
            skips['no exit price'] = skips.get('no exit price', 0) + 1; continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = (xp - e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='long', exit_reason=why, symbol=day.sym(k, typ), qty=qty, orders=2,
                           entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
    if skips:
        print('  skipped:', skips)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
