"""Intraday jade lizard (short call spread + short put) with 5% / 3% net-value exits and re-entries — NIFTY weekly options.

Rules (defaults in strategy.json): at ENTRY_TIME (09:20), nearest weekly, ATM = strike nearest the parity forward:
sell the call CE_SELL_OTM (1) strike above ATM, buy the call CE_BUY_OTM (2) strikes above, sell the put PE_SELL_OTM (1) strike below; 1
lot each, taken when the net credit is positive (REQUIRE_NO_UPSIDE_RISK off). Net value = the cost to close. Target: it has fallen by
TARGET_PCT (5) % of the entry credit; stop: it has risen by SL_PCT (3) %. CHECK_ON tick — judged on every print and filled at the level: on
1-min bars each minute's open and close values are tested (a gap through a level fills at the level, as the source's tick mode does).
After a target or stop a fresh lizard (new ATM) REENTRY_DELAY_S (60 s) later, ≤ REENTRY_COUNT (2) re-entries a day, none after
NO_ENTRY_AFTER (14:30). EXIT_TIME 15:15.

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
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'intraday_jade_lizard_net_value_exits_reentry'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    ce_sell_otm: int = int(os.environ.get('CE_SELL_OTM', 1))
    ce_buy_otm: int = int(os.environ.get('CE_BUY_OTM', 2))
    pe_sell_otm: int = int(os.environ.get('PE_SELL_OTM', 1))
    target_pct: float = float(os.environ.get('TARGET_PCT', 5))
    sl_pct: float = float(os.environ.get('SL_PCT', 3))
    reentry_count: int = int(os.environ.get('REENTRY_COUNT', 2))
    reentry_delay_s: int = int(os.environ.get('REENTRY_DELAY_S', 60))
    no_entry_after: str = os.environ.get('NO_ENTRY_AFTER', '14:30')
    require_no_upside_risk: bool = os.environ.get('REQUIRE_NO_UPSIDE_RISK', '0') == '1'
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        t, t_end, last = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}'), pd.Timestamp(f'{d} {cfg.no_entry_after}')
        n = 0
        while t <= last and n <= cfg.reentry_count:
            k = day.atm(t)
            if k is None:
                break
            i = day.strikes.index(k)
            if i - cfg.pe_sell_otm < 0 or i + cfg.ce_buy_otm >= len(day.strikes):
                break
            legs = {'SC': (day.sym(day.strikes[i + cfg.ce_sell_otm], 'CE'), -1), 'LC': (day.sym(day.strikes[i + cfg.ce_buy_otm], 'CE'), 1),
                    'SP': (day.sym(day.strikes[i - cfg.pe_sell_otm], 'PE'), -1)}
            e = {key: day.at(s, t) for key, (s, _) in legs.items()}
            if any(not v for v in e.values()):
                break
            credit = e['SC'] + e['SP'] - e['LC']
            width = day.strikes[i + cfg.ce_buy_otm] - day.strikes[i + cfg.ce_sell_otm]
            if credit <= 0 or (cfg.require_no_upside_risk and credit < width):
                break
            bars = {key: day.bars(s) for key, (s, _) in legs.items()}
            idx = sorted(set().union(*[b.index for b in bars.values()]))
            idx = [x for x in idx if t < x < t_end]
            cols = {key: bars[key].reindex(idx).ffill().fillna(e[key]) for key in legs}
            tgt, stp = credit * (1 - cfg.target_pct / 100), credit * (1 + cfg.sl_pct / 100)
            out = None
            for j, x in enumerate(idx):
                for f in ('Open', 'Close'):
                    v = sum(-sgn * cols[key][f].iloc[j] for key, (_, sgn) in legs.items())
                    if v >= stp:
                        out = (x if f == 'Open' else x + pd.Timedelta(minutes=1), stp, 'stop'); break
                    if v <= tgt:
                        out = (x if f == 'Open' else x + pd.Timedelta(minutes=1), tgt, 'target'); break
                if out:
                    break
            if out is None:
                px = {key: io.price_at_or_before(bars[key], t_end) for key in legs}
                if any(v is None for v in px.values()):
                    break
                out = (t_end, sum(-sgn * px[key] for key, (_, sgn) in legs.items()), 'time')
            qty = fc.lot(d, cfg.lot_mode)
            gross = (credit - out[1]) * qty
            sell = (e['SC'] + e['SP']) * qty + max(e['LC'], 0) * qty
            buy = max(out[1], 0) * qty + e['LC'] * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=6, qty=qty)
            trades.append(dict(date=d, entry_time=t, exit_time=out[0], side='short', exit_reason=out[2], atm=k, qty=qty, orders=6,
                               entry_px=round(credit, 2), exit_px=round(out[1], 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
            if out[2] == 'time':
                break
            n += 1
            t = out[0] + pd.Timedelta(seconds=cfg.reentry_delay_s)
            t = t.ceil('min')
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
