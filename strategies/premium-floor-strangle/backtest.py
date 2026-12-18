"""Premium-target strangle — NIFTY intraday short strangle, strikes picked by premium.

Rules (defaults in strategy.json):
    Entry : at ENTRY_TIME (09:25), nearest weekly expiry, sell one OTM call and one OTM put
            picked by premium: SELECTION lowest_ge = the cheapest with price >= TARGET_PREMIUM
            (55); closest / highest_le also available. Candidates: OTM strikes (vs the parity
            forward) that traded in that minute (stand-in for the source's two-sided quote).
            Days with no qualifying option on a side are skipped.
    Stop  : each leg on its own, LEG_SL_PCT (25) % above its own entry price. Only the
            stopped leg is closed; the other rides on.
    Exit  : everything still open at EXIT_TIME (15:15). One strangle a day, no re-entry.

This is late-morning-straddle-trailing-legs with premium-picked strikes and no trail, so it runs that engine
(same ATM, entry, stop-fill and cost model; see its docstring) on this folder's strategy.json costs and trade_logs/.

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
        name='premium_target_strangle_closest_premium',
        entry_time=os.environ.get('ENTRY_TIME', '09:25'),
        exit_time=os.environ.get('EXIT_TIME', '15:15'),
        leg_sl_pct=float(os.environ.get('LEG_SL_PCT', 25)),
        entry_px=os.environ.get('ENTRY_PX', 'open'),
        target_premium=float(os.environ.get('TARGET_PREMIUM', 55)),
        selection=os.environ.get('SELECTION', 'lowest_ge'),
        trail_x=1e9, trail_y=0,                    # no trailing
    )


if __name__ == '__main__':
    engine.main(config())
