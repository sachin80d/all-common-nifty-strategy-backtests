"""Delta-target short strangle, leg and MTM stops — NIFTY intraday short strangle.

Rules (defaults in strategy.json):
    Entry : at ENTRY_TIME (09:20), nearest weekly expiry, sell the call whose delta is closest
            to +TARGET_DELTA (0.15) and the put closest to -0.15 (the archive's own greeks).
    Stop  : each leg on its own, LEG_SL_PCT (30) % above its own entry price.
    MTM   : the whole position (closed legs realised + open legs marked) closed at
            -MTM_SL_PER_LOT (₹2,000) or +MTM_TARGET_PER_LOT (₹1,500), per lot.
    Exit  : everything still open at EXIT_TIME (15:20). One strangle a day.

This is late-morning-straddle-trailing-legs with delta-picked strikes, MTM limits and no trail, so it runs that engine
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
        name='delta_target_short_strangle_leg_and_mtm_sl',
        entry_time=os.environ.get('ENTRY_TIME', '09:20'),
        exit_time=os.environ.get('EXIT_TIME', '15:20'),
        leg_sl_pct=float(os.environ.get('LEG_SL_PCT', 30)),
        entry_px=os.environ.get('ENTRY_PX', 'open'),
        target_delta=float(os.environ.get('TARGET_DELTA', 0.15)),
        mtm_sl=float(os.environ.get('MTM_SL_PER_LOT', 2000)) * int(os.environ.get('NUM_LOTS', 1)),
        mtm_target=float(os.environ.get('MTM_TARGET_PER_LOT', 1500)) * int(os.environ.get('NUM_LOTS', 1)),
        trail_x=1e9, trail_y=0,                    # no trailing
    )


if __name__ == '__main__':
    engine.main(config())
