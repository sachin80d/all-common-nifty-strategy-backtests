"""Expiry-day ₹1 option selling — NIFTY weekly expiry day, far-OTM call and put near ₹1.

Rules (defaults in strategy.json):
    Entry : only on the weekly's expiry day (its last session, from the expiries listed in the
            options lake), at ENTRY_TIME (09:30): sell the OTM call and the OTM put whose price
            is closest to TARGET_PREMIUM (1.0); options under MIN_PREMIUM (0.3) are not
            candidates. Candidates: OTM strikes (vs the parity forward) that traded in that
            minute. 1 lot each.
    Stop  : each leg on its own at SL_MULTIPLE (2) x its sale price (LEG_SL_PCT 100).
    Exit  : no target; whatever is open is bought back at the session's last print.

This is late-morning-straddle-trailing-legs with premium-picked strikes, expiry-day-only entry and no
trail, so it runs that engine (same entry, stop-fill and cost model; see its docstring) on this
folder's strategy.json costs and trade_logs/. Days whose stored strike band doesn't reach the
₹1 options (parts of 2026) are skipped and listed.

    python backtest.py 2021-10-01 2026-09-30
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    'straddle_engine', os.path.join(os.path.dirname(HERE), 'late-morning-straddle-trailing-legs', 'backtest.py'))
engine = importlib.util.module_from_spec(_spec)
sys.modules['straddle_engine'] = engine            # worker processes look the module up by name
_spec.loader.exec_module(engine)
engine.use_strategy(HERE)


def config():
    return engine.Config(
        name='expiry_day_sell_rs1_far_otm_sl_2x',
        entry_time=os.environ.get('ENTRY_TIME', '09:30'),
        exit_time=os.environ.get('EXIT_TIME', '15:30'),          # no 15:30 bar: the last print before it
        leg_sl_pct=100 * (float(os.environ.get('SL_MULTIPLE', 2.0)) - 1),
        entry_px=os.environ.get('ENTRY_PX', 'open'),
        target_premium=float(os.environ.get('TARGET_PREMIUM', 1.0)),
        min_premium=float(os.environ.get('MIN_PREMIUM', 0.3)),
        selection='closest',
        expiry_day_only=True,
        trail_x=1e9, trail_y=0,                    # no trailing
    )


if __name__ == '__main__':
    engine.main(config())
