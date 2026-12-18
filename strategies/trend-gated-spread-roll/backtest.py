"""5-min Supertrend(80, 3.6) flips confirmed by ADX ≥ 30 → ITM weekly credit spread, rolled on target / expiry — NIFTY weekly options.

Rules (defaults in strategy.json): Supertrend(ST_PERIOD 80, ST_MULTIPLIER 3.6) and Wilder ADX(ADX_N 14) on 5-min
session-anchored bars of the back-adjusted rolled future, continuous (WARMUP_DAYS 14). A flip = the direction changes at a bar close; it
acts at that close when it is ENTRY_FROM..NO_ENTRY_AFTER (09:20..15:00), else at the next session's 09:20.
    Entry : an ADX-confirmed (≥ ADX_MIN 30) bullish flip → bull put spread: sell the put ITM_STRIKES (1) strike above ATM (nearest the
            parity forward), buy the put SPREAD_WIDTH (50) points below; bearish → bear call spread, the mirror. Nearest weekly with ≥
            MIN_DTE (1) day left; 1 lot each.
    Target: the spread has made PROFIT_TAKE_PCT (95) % of its credit → close, and open the same spread on the following weekly at once.
    Stop  : any opposite flip closes it; if that flip is ADX-confirmed the opposite spread opens.
    Exit  : EXIT_TIME (15:15) on its expiry day → close and roll into the next weekly, same direction.
Spread values are tested on each minute's open (pos_options.walk on_opens).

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
import pos_options as po                      # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'supertrend_adx_weekly_credit_spread_roll'
    st_period: int = int(os.environ.get('ST_PERIOD', 80))
    st_multiplier: float = float(os.environ.get('ST_MULTIPLIER', 3.6))
    adx_n: int = int(os.environ.get('ADX_N', 14))
    adx_min: float = float(os.environ.get('ADX_MIN', 30))
    itm_strikes: int = int(os.environ.get('ITM_STRIKES', 1))
    spread_width: int = int(os.environ.get('SPREAD_WIDTH', 50))
    profit_take_pct: float = float(os.environ.get('PROFIT_TAKE_PCT', 95))
    min_dte: int = int(os.environ.get('MIN_DTE', 1))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:20')
    no_entry_after: str = os.environ.get('NO_ENTRY_AFTER', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    warmup_days: int = int(os.environ.get('WARMUP_DAYS', 14))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=cfg.warmup_days * 2)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, 5)
    d_, _ = ta.supertrend(b, cfg.st_period, cfg.st_multiplier)
    adx = ta.adx(b, cfg.adx_n)[0]
    sess = io.sessions(start - datetime.timedelta(days=5), end + datetime.timedelta(days=20))
    flips = []
    for i in range(1, len(b)):
        if d_.iloc[i] == d_.iloc[i - 1]:
            continue
        ct = b.close_ts.iloc[i]
        dd = ct.date()
        if ct.date() < start or ct.date() > end:
            continue
        if ct < pd.Timestamp(f'{dd} {cfg.entry_from}'):
            t = pd.Timestamp(f'{dd} {cfg.entry_from}')
        elif ct > pd.Timestamp(f'{dd} {cfg.no_entry_after}'):
            nx = next((x for x in sess if x > dd), None)
            if nx is None:
                continue
            t = pd.Timestamp(f'{nx} {cfg.entry_from}')
        else:
            t = ct
        flips.append((t, int(d_.iloc[i]), bool(adx.iloc[i] >= cfg.adx_min)))
    trades = []

    def open_spread(t, side, after_label=None):
        d = t.date()
        labs = [l for l in io.labels_from(d) if (io.last_session(l) or l) >= d + datetime.timedelta(days=cfg.min_dte)]
        if after_label is not None:
            labs = [l for l in labs if l > after_label]
        if not labs:
            return None
        day = io.Day(d, label=labs[0])
        if not day.ok:
            return None
        k = day.atm(t)
        if k is None:
            return None
        i = day.strikes.index(k)
        typ = 'PE' if side > 0 else 'CE'
        j = i + cfg.itm_strikes if side > 0 else i - cfg.itm_strikes
        if not 0 <= j < len(day.strikes):
            return None
        ks = day.strikes[j]
        kl = ks - cfg.spread_width if side > 0 else ks + cfg.spread_width
        es, el = day.at(day.sym(ks, typ), t), day.at(day.sym(kl, typ), t)
        if not es or not el or es <= el:
            return None
        return dict(side=side, label=day.label, expiry=day.expiry, t=t, legs={'S': (day.sym(ks, typ), -1), 'L': (day.sym(kl, typ), 1)},
                    entry={'S': es, 'L': el}, credit=es - el)

    def close(pos, res):
        qty = fc.lot(pos['t'].date(), cfg.lot_mode)
        x = res['exit_px']
        gross = ((pos['entry']['S'] - x['S']) + (x['L'] - pos['entry']['L'])) * qty
        brk, tax, slip = trade_costs(CHARGES, pos['t'].date(), sell=(pos['entry']['S'] + x['L']) * qty, buy=(x['S'] + pos['entry']['L']) * qty,
                                     orders=4, qty=qty)
        trades.append(dict(date=pos['t'].date(), entry_time=pos['t'], exit_time=res['exit_ts'], side='bull put' if pos['side'] > 0 else 'bear call',
                           exit_reason=res['reason'], expiry=pos['expiry'], qty=qty, orders=4, entry_px=round(pos['credit'], 2),
                           exit_px=round(x['S'] - x['L'], 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))

    pos, fi = None, 0
    while fi < len(flips) or pos is not None:
        if pos is None:
            while fi < len(flips) and not flips[fi][2]:
                fi += 1
            if fi >= len(flips):
                break
            t, side, _ = flips[fi]
            fi += 1
            pos = open_spread(t, side)
            continue
        nxt = next((k for k in range(fi, len(flips)) if flips[k][0] > pos['t'] and flips[k][1] != pos['side']), None)
        t_exp = pd.Timestamp(f"{pos['expiry']} {cfg.exit_time}")
        t_end = min(t_exp, flips[nxt][0]) if nxt is not None else t_exp
        if t_end.date() > end + datetime.timedelta(days=10):
            break
        res = po.walk(pos['legs'], pos['entry'], pos['t'], t_end, target_value=(1 - cfg.profit_take_pct / 100) * pos['credit'],
                      target_reason=f'target {cfg.profit_take_pct:g}% of credit',
                      time_reason='expiry' if t_end == t_exp else 'supertrend flip', on_opens=True)
        if res is None:
            pos = None
            fi = nxt + 1 if nxt is not None else len(flips)
            continue
        close(pos, res)
        if res['reason'] == 'supertrend flip':
            fi = nxt + 1
            t, side, ok = flips[nxt]
            pos = open_spread(t, side) if ok and t.date() <= end else None
        else:
            fi = nxt if nxt is not None else len(flips)
            t = res['exit_ts']
            pos = open_spread(t, pos['side'], after_label=pos['label']) if t.date() <= end else None
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
