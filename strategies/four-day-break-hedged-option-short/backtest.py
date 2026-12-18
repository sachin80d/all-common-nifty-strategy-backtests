"""Four-day range breakout → hedged ATM option sell held overnight — NIFTY.

Rules (defaults in strategy.json):
    Entry : at CHECK_TIME (15:25) when flat: range = highest high / lowest low of NIFTY_F1 over the previous
            LOOKBACK_DAYS (4) sessions. Future above the high → sell the ATM put and buy the put HEDGE_STRIKES (10)
            strikes lower; below the low → sell the ATM call and buy the call 10 strikes higher. Nearest weekly, or
            the next one on its expiry day. 1 each.
    Stop  : the short option SL_PCT (100) % above its entry → both legs closed (short at the level or the worse
            open, the hedge at that minute's close).
    Exit  : 15:25 on the HOLD_DAYS (1)-th next session. One position at a time.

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
    name: str = 'four_day_range_breakout_1525_hedged_atm_sell_overnight'
    lookback_days: int = int(os.environ.get('LOOKBACK_DAYS', 4))
    check_time: str = os.environ.get('CHECK_TIME', '15:25')
    hedge_strikes: int = int(os.environ.get('HEDGE_STRIKES', 10))
    sl_pct: float = float(os.environ.get('SL_PCT', 100))
    hold_days: int = int(os.environ.get('HOLD_DAYS', 1))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    dd = ta.daily(f1)
    dd.index = dd.index.date
    days = io.sessions(start, end + datetime.timedelta(days=10))
    trades, k = [], 0
    while k < len(days) - cfg.hold_days:
        d = days[k]
        if d > end:
            break
        prev = dd[dd.index < d].tail(cfg.lookback_days)
        ts = pd.Timestamp(f'{d} {cfg.check_time}')
        fp, _ = fc.price_at(f1, ts)
        if len(prev) < cfg.lookback_days or fp is None:
            k += 1; continue
        side = 1 if fp > prev.High.max() else -1 if fp < prev.Low.min() else 0
        if not side:
            k += 1; continue
        day = io.Day(d, min_dte=1)
        ka = day.atm(ts) if day.ok else None
        if ka is None:
            k += 1; continue
        typ = 'PE' if side > 0 else 'CE'
        hk = ka - cfg.hedge_strikes * 50 if side > 0 else ka + cfg.hedge_strikes * 50
        s, h = day.sym(ka, typ), day.sym(hk, typ)
        es, eh = day.at(s, ts), day.at(h, ts)
        if es is None or eh is None:
            k += 1; continue
        xd = days[k + cfg.hold_days]
        t_end = pd.Timestamp(f'{xd} {cfg.check_time}')
        out = None
        for x in days[k: k + cfg.hold_days + 1]:
            dy = day if x == d else io.Day(x, label=day.label)
            if not dy.ok:
                continue
            bs = dy.bars(s)
            hit = io.short_leg_exit(bs, es, ts if x == d else pd.Timestamp(f'{x} 09:15'), t_end if x == xd else pd.Timestamp(f'{x} 15:30'),
                                    es * (1 + cfg.sl_pct / 100))
            if hit:
                hb = dy.bars(h)
                hp = hb[hb.index <= hit[1]]
                out = (hit[1], hit[0], float(hp.Close.iloc[-1]) if len(hp) else eh, f'short +{cfg.sl_pct:g}%'); break
            if x == xd:
                out = (t_end, io.price_at_or_before(bs, t_end), io.price_at_or_before(dy.bars(h), t_end), 'next-day exit')
        if out is None or out[1] is None or out[2] is None:
            k += 1; continue
        xt, xs, xh, why = out
        qty = fc.lot(d, cfg.lot_mode)
        gross = ((es - xs) + (xh - eh)) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=(es + xh) * qty, buy=(xs + eh) * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='short', exit_reason=why, short=s, hedge=h, qty=qty, orders=4,
                           entry_px=round(es - eh, 2), exit_px=round(xs - xh, 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
        k = days.index(xt.date()) if xt.date() in days else k + 1
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
