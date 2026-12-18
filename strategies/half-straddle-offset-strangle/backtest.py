"""Straddle-width strangle — NIFTY intraday: shorts at ATM ± K × the ATM straddle price.

Rules (defaults in strategy.json): at ENTRY_TIME (09:20) S = ATM call + put of the nearest weekly; sell the call
nearest ATM + K (0.5) × S and the put nearest ATM − 0.5 × S (a strike rounding onto ATM moves one strike out), 1 each; each leg stops
LEG_SL_PCT (50) % above its sale (OTHER_TO_COST off); EXIT_TIME 15:15. One trade row per day.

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
    name: str = 'straddle_width_strangle'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    k: float = float(os.environ.get('K', 0.5))
    leg_sl_pct: float = float(os.environ.get('LEG_SL_PCT', 50))
    other_to_cost: bool = os.environ.get('OTHER_TO_COST', '0') == '1'
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        t0, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        k = day.atm(t0) if day.ok else None
        if k is None:
            continue
        S = sum(day.at(day.sym(k, c), t0) or 0 for c in ('CE', 'PE'))
        kc = min(day.strikes, key=lambda x: abs(x - (k + cfg.k * S)))
        kp = min(day.strikes, key=lambda x: abs(x - (k - cfg.k * S)))
        if kc <= k:
            kc = min([x for x in day.strikes if x > k], default=k + 50)
        if kp >= k:
            kp = max([x for x in day.strikes if x < k], default=k - 50)
        s = {'CE': day.sym(kc, 'CE'), 'PE': day.sym(kp, 'PE')}
        e = {c: day.at(s[c], t0) for c in s}
        if None in e.values():
            continue
        res = {c: io.short_leg_exit(day.bars(s[c]), e[c], t0, t_end, e[c] * (1 + cfg.leg_sl_pct / 100)) for c in s}
        if cfg.other_to_cost and sum(bool(v) for v in res.values()) == 1:
            st = next(c for c in res if res[c])
            o = 'PE' if st == 'CE' else 'CE'
            res[o] = io.short_leg_exit(day.bars(s[o]), e[o], res[st][1] + pd.Timedelta(minutes=1), t_end, e[o])
        x = {c: res[c][0] if res[c] else (io.price_at_or_before(day.bars(s[c]), t_end) or e[c]) for c in s}
        qty = fc.lot(d, cfg.lot_mode)
        C, X = sum(e.values()), sum(x.values())
        gross = (C - X) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=C * qty, buy=X * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=t0, exit_time=max([res[c][1] for c in s if res[c]] + [t_end]), side='short',
                           exit_reason='leg stop' if any(res.values()) else 'time', ce_strike=kc, pe_strike=kp, qty=qty, orders=4,
                           entry_px=round(C, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
