"""Mild-bullish double diagonal: near-month short put / call, next-month long put 100 lower and long call at the same strike — NIFTY.

Rules (defaults in strategy.json; EXPIRY_CYCLE monthly, STOP_EXITS side): when flat, at ENTRY_TIME (09:30) on the
first session whose near monthly is ≤ ENTRY_DTE (28) and ≥ MIN_DTE (4) calendar days away, 1 lot each: sell the near put nearest
PUT_OTM_PCT (1) % below the forward, buy the next-monthly put PUT_DIAG_GAP_PTS (100) below it, sell the near call nearest CALL_OTM_PCT (2) %
above the forward, buy the next-monthly call at that strike. One position per near expiry. Stops on NIFTY_F1 (1-min): below entry × (1 −
LOWER_STOP_PCT 2.25 %) → both put legs close; above × (1 + UPPER_STOP_PCT 3.75 %) → both call legs close (at the next minute). Exit:
everything at EXIT_TIME (15:15) EXIT_DTE (1) calendar day before the near expiry (the session before if that day is a holiday). Prices from
the options lake, else the Dhan far-month lake / Black-76 estimate.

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
    name: str = 'mild_bullish_double_diagonal_call_calendar_put_diagonal'
    expiry_cycle: str = os.environ.get('EXPIRY_CYCLE', 'monthly')
    entry_time: str = os.environ.get('ENTRY_TIME', '09:30')
    entry_dte: int = int(os.environ.get('ENTRY_DTE', 28))
    min_dte: int = int(os.environ.get('MIN_DTE', 4))
    put_otm_pct: float = float(os.environ.get('PUT_OTM_PCT', 1.0))
    put_diag_gap_pts: int = int(os.environ.get('PUT_DIAG_GAP_PTS', 100))
    call_otm_pct: float = float(os.environ.get('CALL_OTM_PCT', 2.0))
    lower_stop_pct: float = float(os.environ.get('LOWER_STOP_PCT', 2.25))
    upper_stop_pct: float = float(os.environ.get('UPPER_STOP_PCT', 3.75))
    stop_exits: str = os.environ.get('STOP_EXITS', 'side')
    exit_dte: int = int(os.environ.get('EXIT_DTE', 1))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert cfg.expiry_cycle == 'monthly'
    days = fm.trading_days(start - datetime.timedelta(days=5), end + datetime.timedelta(days=70))
    fm.setup(days)
    mexp = fm.monthly_expiries(days)
    f1 = fc.load('NIFTY_F1')
    trades, done, free = [], set(), start
    for d in [x for x in days if start <= x <= end]:
        if d < free:
            continue
        N = next((e for e in mexp if e >= d), None)
        if N is None or N in done or not (cfg.min_dte <= (N - d).days <= cfg.entry_dte):
            continue
        X = next((e for e in mexp if e > N), None)
        if X is None:
            continue
        done.add(N)
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        ch = fm.chain_day(d, N)
        F = fm.minute_state(ch, d, N).F.get(ts - pd.Timedelta(minutes=1), np.nan) if not ch.empty else np.nan
        if not np.isfinite(F):
            continue
        kp = int(round(F * (1 - cfg.put_otm_pct / 100) / 50) * 50)
        kc = int(round(F * (1 + cfg.call_otm_pct / 100) / 50) * 50)
        legs = {'SP': (N, kp, 'PE', -1), 'LP': (X, kp - cfg.put_diag_gap_pts, 'PE', 1), 'SC': (N, kc, 'CE', -1), 'LC': (X, kc, 'CE', 1)}
        ent = {k: fm.quote(d, E, K, t, ts)[0] for k, (E, K, t, _) in legs.items()}
        if any(v is None for v in ent.values()):
            continue
        fp, _ = fc.price_at(f1[f1.index.date == d], ts)
        xday = max(x for x in days if x <= N - datetime.timedelta(days=cfg.exit_dte))
        t_end = pd.Timestamp(f'{xday} {cfg.exit_time}')
        exits = {}
        for x in [y for y in days if d <= y <= xday]:
            g = f1[f1.index.date == x]
            g = g[(g.index > ts) & (g.index < t_end)]
            for t, h, l in zip(g.index, g.High.values, g.Low.values):
                t1 = t + pd.Timedelta(minutes=1)
                if 'SP' not in exits and l <= fp * (1 - cfg.lower_stop_pct / 100):
                    for k in (('SP', 'LP') if cfg.stop_exits == 'side' else tuple(legs)):
                        exits.setdefault(k, (t1, 'lower stop'))
                if 'SC' not in exits and h >= fp * (1 + cfg.upper_stop_pct / 100):
                    for k in (('SC', 'LC') if cfg.stop_exits == 'side' else tuple(legs)):
                        exits.setdefault(k, (t1, 'upper stop'))
                if len(exits) == 4:
                    break
            if len(exits) == 4:
                break
        for k in legs:
            exits.setdefault(k, (t_end, 'before near expiry'))
        xp = {}
        for k, (E, K, t, _) in legs.items():
            xp[k] = fm.quote(exits[k][0].date(), E, K, t, exits[k][0])[0]
        if any(v is None for v in xp.values()):
            print(f'  skipped {d}: an exit not priced'); continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(sg * (xp[k] - ent[k]) for k, (_, _, _, sg) in legs.items()) * qty
        sell = sum((ent[k] if sg < 0 else xp[k]) for k, (_, _, _, sg) in legs.items()) * qty
        buy = sum((xp[k] if sg < 0 else ent[k]) for k, (_, _, _, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
        why = sorted({v[1] for v in exits.values()})
        trades.append(dict(date=d, entry_time=ts, exit_time=max(v[0] for v in exits.values()), side='diagonal', exit_reason=' + '.join(why),
                           near=N, far=X, qty=qty, orders=8, entry_px=round(sum(-sg * ent[k] for k, (_, _, _, sg) in legs.items()), 2),
                           exit_px=round(sum(-sg * xp[k] for k, (_, _, _, sg) in legs.items()), 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=100_000))
        print(f'    {d} {N}/{X} → {max(v[0] for v in exits.values())} {why} gross ₹{gross:,.0f}', flush=True)
        free = max(v[0] for v in exits.values()).date() + datetime.timedelta(days=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period, note="monthly legs partly model-priced (far-month lake / Black-76)")
