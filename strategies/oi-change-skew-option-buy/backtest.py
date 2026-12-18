"""Put-minus-call OI change, ATM option buy — NIFTY intraday.

Rules (defaults in strategy.json):
    Window: the ATM strike ± HALF_WINDOW (7) strikes of the nearest expiry, ATM re-taken at each check.
    Signal: every CHECK_EVERY_MIN (5) minutes FIRST_CHECK..LAST_CHECK (09:30-14:30): diff = Σ (put OI change) −
            Σ (call OI change) over the window, change = OI now − OI at OI_REF (09:15, the first bar); bullish
            if diff > THRESHOLD_PCT (10) % of the window's total OI now, bearish if < −that.
    Entry : bullish buys the ATM call, bearish the ATM put (the check minute's open).
    Exits : SL_PCT (30) % / TARGET_PCT (60) % of the premium (at the level or the worse / better open); 15:15.
    Re-entry: after an exit only on a signal in the OTHER direction, before 14:30.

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
    name: str = 'change_oi_pe_minus_ce_intraday_option_buying'
    half_window: int = int(os.environ.get('HALF_WINDOW', 7))
    threshold_pct: float = float(os.environ.get('THRESHOLD_PCT', 10))
    first_check: str = os.environ.get('FIRST_CHECK', '09:30')
    last_check: str = os.environ.get('LAST_CHECK', '14:30')
    check_every_min: int = int(os.environ.get('CHECK_EVERY_MIN', 5))
    sl_pct: float = float(os.environ.get('SL_PCT', 30))
    target_pct: float = float(os.environ.get('TARGET_PCT', 60))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or 'OI' not in day.ch:
            continue
        oi = day.ch.pivot_table(index=day.ch.index, columns='symbol', values='OI').ffill()
        ref = oi.iloc[0]
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        qty = fc.lot(d, cfg.lot_mode)
        busy, last_side = None, None
        for ts in pd.date_range(f'{d} {cfg.first_check}', f'{d} {cfg.last_check}', freq=f'{cfg.check_every_min}min'):
            if busy is not None and ts < busy:
                continue
            k = day.atm(ts)
            row = oi[oi.index < ts]
            if k is None or row.empty:
                continue
            row = row.iloc[-1]
            ks = [x for x in day.strikes if abs(x - k) <= cfg.half_window * 50]
            ce = [day.sym(x, 'CE') for x in ks]
            pe = [day.sym(x, 'PE') for x in ks]
            ch = lambda ss: float(sum((row.get(x, 0) or 0) - (ref.get(x, 0) or 0) for x in ss if x in row.index and row[x] == row[x]))
            tot = float(sum(row.get(x, 0) or 0 for x in ce + pe if x in row.index and row[x] == row[x]))
            if tot <= 0:
                continue
            diff = ch(pe) - ch(ce)
            side = 1 if diff > cfg.threshold_pct / 100 * tot else -1 if diff < -cfg.threshold_pct / 100 * tot else 0
            if not side or side == last_side:
                continue
            s = day.sym(k, 'CE' if side > 0 else 'PE')
            e = day.at(s, ts)
            if e is None:
                continue
            b = day.bars(s)
            st = io.long_leg_exit(b, e, ts, t_end, e * (1 - cfg.sl_pct / 100))
            w = b[(b.index > ts) & (b.index < t_end)]
            h = w[w.High >= e * (1 + cfg.target_pct / 100)]
            tg = (max(e * (1 + cfg.target_pct / 100), float(h.Open.iloc[0])), h.index[0]) if len(h) else None
            if st and (tg is None or st[1] <= tg[1]):
                xp, xt, why = st[0], st[1], 'stop'
            elif tg:
                xp, xt, why = tg[0], tg[1], 'target'
            else:
                xp, xt, why = io.price_at_or_before(b, t_end), t_end, 'time'
            gross = (xp - e) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty, orders=2,
                               entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip,
                               brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
            busy, last_side = xt + pd.Timedelta(minutes=1), side
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
