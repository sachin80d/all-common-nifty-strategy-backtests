"""VIX-rank regime selects the monthly structure: double calendar (low), iron condor (medium), short strangle (high) — NIFTY options.

Rules (defaults in strategy.json): IV rank = yesterday's India VIX close among the previous VIX_LOOKBACK (252) closes
(0-100): < LOW_TH (30) low, LOW_TH..HIGH_TH (60) medium, ≥ 60 high. When flat, at ENTRY_TIME (09:30) on the first session whose front
monthly is ≤ ENTRY_DTE (45) and ≥ MIN_ENTRY_DTE (28) days away (one position per front expiry), 1 lot per leg (strikes by
far_month.strike_for_delta): low → sell the front call and put nearest CAL_DELTA (0.25), buy the NEXT monthly call and put at the same
strikes (debit); medium → sell the SHORT_DELTA (0.16) call and put, buy the WING_DELTA (0.05) call and put (credit); high → sell the 0.16
call and put. Target / stop on each minute's open value (pos_options.walk on_opens): credit — profit TARGET_CREDIT_PCT (50) % of the
credit / loss STOP_CREDIT_X (2) × credit; calendar — profit TARGET_DEBIT_PCT (25) % / loss STOP_DEBIT_PCT (50) % of the debit. Exit:
EXIT_TIME (15:15) EXIT_DTE (21) calendar days before the front expiry.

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
from greeks import b76_delta                  # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'iv_regime_structure_selector_calendar_condor_strangle'
    low_th: float = float(os.environ.get('LOW_TH', 30))
    high_th: float = float(os.environ.get('HIGH_TH', 60))
    vix_lookback: int = int(os.environ.get('VIX_LOOKBACK', 252))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:30')
    entry_dte: int = int(os.environ.get('ENTRY_DTE', 45))
    min_entry_dte: int = int(os.environ.get('MIN_ENTRY_DTE', 28))
    cal_delta: float = float(os.environ.get('CAL_DELTA', 0.25))
    short_delta: float = float(os.environ.get('SHORT_DELTA', 0.16))
    wing_delta: float = float(os.environ.get('WING_DELTA', 0.05))
    target_credit_pct: float = float(os.environ.get('TARGET_CREDIT_PCT', 50))
    stop_credit_x: float = float(os.environ.get('STOP_CREDIT_X', 2.0))
    target_debit_pct: float = float(os.environ.get('TARGET_DEBIT_PCT', 25))
    stop_debit_pct: float = float(os.environ.get('STOP_DEBIT_PCT', 50))
    exit_dte: int = int(os.environ.get('EXIT_DTE', 21))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=5), end + datetime.timedelta(days=90))
    fm.setup(days)
    mexp = fm.monthly_expiries(days)
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    trades, done, free = [], set(), start
    for d in [x for x in days if start <= x <= end]:
        if d < free:
            continue
        E = next((e for e in mexp if cfg.min_entry_dte <= (e - d).days <= cfg.entry_dte and e not in done), None)
        if E is None:
            continue
        done.add(E)
        pv = vc[vc.index < d]
        if len(pv) < 30:
            continue
        rank = 100 * float((pv.iloc[-cfg.vix_lookback - 1:-1] < pv.iloc[-1]).mean())
        reg = 'low' if rank < cfg.low_th else 'medium' if rank < cfg.high_th else 'high'
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        pre = po.prefix(E)
        if reg == 'low':
            N = next((e for e in mexp if e > E), None)
            kc = fm.strike_for_delta(d, E, ts, cfg.cal_delta, 'CE')[0]
            kp = fm.strike_for_delta(d, E, ts, cfg.cal_delta, 'PE')[0]
            if None in (N, kc, kp):
                continue
            spec = {'SC': (E, kc, 'CE', -1), 'SP': (E, kp, 'PE', -1), 'LC': (N, kc, 'CE', 1), 'LP': (N, kp, 'PE', 1)}
        else:
            kc = fm.strike_for_delta(d, E, ts, cfg.short_delta, 'CE')[0]
            kp = fm.strike_for_delta(d, E, ts, cfg.short_delta, 'PE')[0]
            if None in (kc, kp):
                continue
            spec = {'SC': (E, kc, 'CE', -1), 'SP': (E, kp, 'PE', -1)}
            if reg == 'medium':
                wc = fm.strike_for_delta(d, E, ts, cfg.wing_delta, 'CE')[0]
                wp = fm.strike_for_delta(d, E, ts, cfg.wing_delta, 'PE')[0]
                if None in (wc, wp):
                    continue
                spec.update({'LC': (E, wc, 'CE', 1), 'LP': (E, wp, 'PE', 1)})
        legs = {k: (f'{po.prefix(e)}{K}{t}', sg) for k, (e, K, t, sg) in spec.items()}
        fm.CTX.update({legs[k][0]: spec[k][0] for k in spec})
        ent = {k: fm.quote(d, e, K, t, ts)[0] for k, (e, K, t, _) in spec.items()}
        if any(v is None for v in ent.values()):
            continue
        V0 = sum(-sg * ent[k] for k, (_, sg) in legs.items())     # > 0 credit, < 0 debit
        if reg == 'low':
            D = -V0
            stop_v, tgt_v = -D + cfg.stop_debit_pct / 100 * D, -D - cfg.target_debit_pct / 100 * D
            sr, tr = 'stop % debit', 'target % debit'
        else:
            stop_v, tgt_v = V0 + cfg.stop_credit_x * V0, V0 * (1 - cfg.target_credit_pct / 100)
            sr, tr = 'stop x credit', 'target % credit'
        xday = max(x for x in days if x <= E - datetime.timedelta(days=cfg.exit_dte))
        t_end = pd.Timestamp(f'{xday} {cfg.exit_time}')
        if t_end <= ts:
            continue
        r = po.walk(legs, ent, ts, t_end, stop_value=stop_v, target_value=tgt_v, stop_reason=sr, target_reason=tr,
                    time_reason=f'{cfg.exit_dte} DTE', on_opens=True)
        if r is None:
            print(f'  skipped {d}: exit not priced'); continue
        x = r['exit_px']
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(sg * (x[k] - ent[k]) for k, (_, sg) in legs.items()) * qty
        sell = sum((ent[k] if sg < 0 else x[k]) for k, (_, sg) in legs.items()) * qty
        buy = sum((x[k] if sg < 0 else ent[k]) for k, (_, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=2 * len(legs), qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short' if reg != 'low' else 'calendar', exit_reason=r['reason'],
                           regime=reg, iv_rank=round(rank, 1), expiry=E, qty=qty, orders=2 * len(legs), entry_px=round(V0, 2),
                           exit_px=round(sum(-sg * x[k] for k, (_, sg) in legs.items()), 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin={'low': 80_000, 'medium': 100_000, 'high': 200_000}[reg]))
        print(f"    {d} {reg} {E} → {r['exit_ts']} {r['reason']} gross ₹{gross:,.0f}", flush=True)
        free = r['exit_ts'].date() + datetime.timedelta(days=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period, note="monthly legs partly model-priced (far-month lake / Black-76)")
