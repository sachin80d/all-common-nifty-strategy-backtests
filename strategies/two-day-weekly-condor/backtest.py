"""Time-based weekly iron condor, 2 sessions before expiry 15:00 → expiry 15:15 — NIFTY.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (15:00) on the session ENTRY_DTE_TRADING_DAYS (2) trading days before the
            nearest weekly expiry: sell the call SHORT_OFFSET (3) strikes above ATM and the put 3
            below; buy the call WING_OFFSET (4) above and the put 4 below (steps on the listed
            ladder, ATM on the chain's parity forward). 1 each.
    Exit  : EXIT_TIME (15:15) on expiry day. No stop, no target. Next week's entry day.

Prices: the 15:00 bar's open at entry, the 15:15 bar's open at exit (pos_options.walk).

    python backtest.py 2021-10-01 2026-09-30
"""
import argparse
import datetime
import json
import os
import sys
from dataclasses import dataclass, asdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import pos_options as po                      # noqa: E402
from costs import strategy_charges, trade_costs  # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'time_based_weekly_iron_condor_2dte_1500_to_expiry_1515'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:00')
    entry_dte_trading_days: int = int(os.environ.get('ENTRY_DTE_TRADING_DAYS', 2))
    short_offset: int = int(os.environ.get('SHORT_OFFSET', 3))
    wing_offset: int = int(os.environ.get('WING_OFFSET', 4))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = po.sessions(start - datetime.timedelta(days=10), end + datetime.timedelta(days=10))
    labels = sorted({l for d in days for l in po.lx()[d]})
    trades, skips = [], []
    for lab in labels:
        xday = po.expiry_day(lab)
        if xday is None or xday not in days:
            continue
        i = days.index(xday) - cfg.entry_dte_trading_days
        if i < 0:
            continue
        d = days[i]
        if not start <= d <= end:
            continue
        if min(l for l in po.lx()[d] if po.expiry_day(l) >= d) != lab:
            continue                                   # not the nearest weekly on the entry day
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        ch, F, _ = po.chain_at(ts, lab)
        if F is None:
            skips.append((d, 'no chain at entry')); continue
        ladder = sorted(k for k in ch if len(ch[k]) == 2)
        atm = min(ladder, key=lambda k: abs(k - F))
        j = ladder.index(atm)
        if j - cfg.wing_offset < 0 or j + cfg.wing_offset >= len(ladder):
            skips.append((d, 'wing strikes beyond the stored chain')); continue
        p = po.prefix(lab)
        ks = {'SC': (ladder[j + cfg.short_offset], 'CE', -1), 'WC': (ladder[j + cfg.wing_offset], 'CE', 1),
              'SP': (ladder[j - cfg.short_offset], 'PE', -1), 'WP': (ladder[j - cfg.wing_offset], 'PE', 1)}
        legs = {n: (f'{p}{k}{t}', s) for n, (k, t, s) in ks.items()}
        entry = {n: ch[k][t] for n, (k, t, _) in ks.items()}
        r = po.walk(legs, entry, ts, pd.Timestamp(f'{xday} {cfg.exit_time}'), time_reason='expiry')
        if r is None:
            skips.append((d, 'exit could not be priced')); continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum((entry[n] - r['exit_px'][n]) * -legs[n][1] for n in legs) * qty
        sell = sum(entry[n] if legs[n][1] < 0 else r['exit_px'][n] for n in legs) * qty
        buy = sum(r['exit_px'][n] if legs[n][1] < 0 else entry[n] for n in legs) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
        credit = sum(-legs[n][1] * entry[n] for n in legs)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], expiry=xday,
                           atm=atm, short_ce=ks['SC'][0], short_pe=ks['SP'][0], qty=qty, orders=8,
                           entry_px=round(credit, 2), exit_px=round(sum(-legs[n][1] * r['exit_px'][n] for n in legs), 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
    if skips:
        print('  skipped: ' + '; '.join(f'{k} ×{v}' for k, v in pd.Series([w for _, w in skips]).value_counts().items()))
    return pd.DataFrame(trades)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('start', nargs='?', default='2021-10-01')
    ap.add_argument('end', nargs='?', default='2026-09-30')
    a = ap.parse_args()
    cfg = Config()
    print(f'{cfg.name}: {asdict(cfg)}')
    out_dir = os.path.join(HERE, 'trade_logs')
    start, end = datetime.date.fromisoformat(a.start), datetime.date.fromisoformat(a.end)
    fc.report(run_period(cfg, start, end), cfg.name, start, end, out_dir, run_tag=cfg.run_tag)


if __name__ == '__main__':
    main()
