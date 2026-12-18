"""Big lizard: short ATM straddle + long OTM call (no upside risk), 25%-of-max target — NIFTY monthly options, positional.

Rules (defaults in strategy.json): once per monthly series, at ENTRY_TIME (09:30) on the first session (when flat)
that the monthly has ≥ MIN_ENTRY_DTE (20) calendar days left: sell the ATM call and put (the 50-point strike nearest that minute's parity
forward), buy the call nearest LONG_CALL_OFFSET_PCT (2) % above the ATM strike, 1 lot each. The net credit must be ≥ MIN_CREDIT_TO_WIDTH
(1) × (long call − ATM); STEP_IN moves the long call 50 points closer at a time until it is, else the series is skipped. Target: a profit
of TARGET_PCT_OF_MAX (25) % of the net credit (the maximum profit); exit EXIT_TIME (15:15) on the expiry day. Values tested on each
minute's open (pos_options.walk on_opens). The monthly comes from the options lake, else the Dhan far-month lake / Black-76 estimate.
DOWNSIDE_STOP_PCT (0 = off) is not implemented.

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import far_month as fm                        # noqa: E402
import fut_common as fc                       # noqa: E402
import pos_options as po                      # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'big_lizard_short_straddle_long_otm_call'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:30')
    min_entry_dte: int = int(os.environ.get('MIN_ENTRY_DTE', 20))
    long_call_offset_pct: float = float(os.environ.get('LONG_CALL_OFFSET_PCT', 2.0))
    min_credit_to_width: float = float(os.environ.get('MIN_CREDIT_TO_WIDTH', 1.0))
    step_in: bool = os.environ.get('STEP_IN', '1') != '0'
    target_pct_of_max: float = float(os.environ.get('TARGET_PCT_OF_MAX', 25))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=5), end + datetime.timedelta(days=60))
    fm.setup(days)
    mexp = fm.monthly_expiries(days)
    trades, done, free = [], set(), pd.Timestamp(f'{start} 00:00')
    for d in [x for x in days if start <= x <= end]:
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        if ts < free:
            continue
        E = next((e for e in mexp if (e - d).days >= cfg.min_entry_dte and e not in done), None)
        if E is None:
            continue
        ch = fm.chain_day(d, E)
        if ch.empty:
            continue
        ms = fm.minute_state(ch, d, E)
        F = ms.F.get(ts - pd.Timedelta(minutes=1), np.nan)
        if not np.isfinite(F):
            continue
        A = int(round(F / 50) * 50)
        L = int(round(A * (1 + cfg.long_call_offset_pct / 100) / 50) * 50)
        c, _ = fm.quote(d, E, A, 'CE', ts)
        p, _ = fm.quote(d, E, A, 'PE', ts)
        if c is None or p is None:
            continue
        pick = None
        while L > A:
            lc, _ = fm.quote(d, E, L, 'CE', ts)
            if lc is not None and c + p - lc >= cfg.min_credit_to_width * (L - A):
                pick = (L, lc); break
            if not cfg.step_in:
                break
            L -= 50
        done.add(E)
        if pick is None:
            print(f'  {d} {E}: no long call gives credit ≥ width, series skipped'); continue
        L, lc = pick
        pre = po.prefix(E)
        legs = {'SC': (f'{pre}{A}CE', -1), 'SP': (f'{pre}{A}PE', -1), 'LC': (f'{pre}{L}CE', 1)}
        fm.CTX.update({s: E for s, _ in legs.values()})
        ent = {'SC': c, 'SP': p, 'LC': lc}
        credit = c + p - lc
        t_end = pd.Timestamp(f'{E} {cfg.exit_time}')
        if E > days[-1] or t_end.date() > end + datetime.timedelta(days=45):
            continue
        r = po.walk(legs, ent, ts, t_end, target_value=(1 - cfg.target_pct_of_max / 100) * credit,
                    target_reason=f'{cfg.target_pct_of_max:g}% of max', time_reason='expiry', on_opens=True)
        if r is None:
            print(f'  skipped {d}: exit could not be priced'); continue
        held = [fm.EST[(x, s)][(fm.EST[(x, s)].index >= ts) & (fm.EST[(x, s)].index <= r['exit_ts'])]
                for x in po.sessions(d, r['exit_ts'].date()) for s, _ in legs.values() if (x, s) in fm.EST]
        est = float(pd.concat(held).mean()) if held else np.nan
        x = r['exit_px']
        qty = fc.lot(d, cfg.lot_mode)
        gross = ((c - x['SC']) + (p - x['SP']) + (x['LC'] - lc)) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=(c + p + x['LC']) * qty, buy=(x['SC'] + x['SP'] + lc) * qty, orders=6, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], expiry=E, atm=A, long_call=L,
                           qty=qty, orders=6, est_pct=round(100 * est, 1), entry_px=round(credit, 2), exit_px=round(x['SC'] + x['SP'] - x['LC'], 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
                           margin=140_000))
        print(f"    {d} {E} {A}/{L} credit {credit:.1f} → {r['exit_ts']:%Y-%m-%d %H:%M} {r['reason']} gross ₹{gross:,.0f} est {100 * est:.0f}%", flush=True)
        free = r['exit_ts']
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period, note="next-monthly legs partly model-priced, see est_pct")
