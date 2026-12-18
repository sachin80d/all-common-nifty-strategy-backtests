"""OTM points-offset strangle, per-leg SL — NIFTY intraday short strangle one strike out.

Rules (defaults in strategy.json):
    Entry : at ENTRY_TIME (09:20) sell the call OFFSET_POINTS (50) above ATM and the put 50
            below ATM, nearest weekly expiry.
    Stop  : each leg on its own, LEG_SL_PCT (25) % above its own entry price. Only the
            stopped leg is closed; the other rides on. MOVE_OTHER_TO_COST=1 (off by default)
            moves the survivor's stop to its entry once a leg stops.
    Exit  : everything still open at EXIT_TIME (15:06). One strangle a day, no re-entry.

This is late-morning-straddle-trailing-legs with offset strikes and no trail, so it runs that engine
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
        name='otm_points_offset_strangle_leg_sl',
        entry_time=os.environ.get('ENTRY_TIME', '09:20'),
        exit_time=os.environ.get('EXIT_TIME', '15:06'),
        leg_sl_pct=float(os.environ.get('LEG_SL_PCT', 25)),
        entry_px=os.environ.get('ENTRY_PX', 'open'),  # matches the source's trades better at 09:20 
        offset_points=int(os.environ.get('OFFSET_POINTS', 50)),
        move_other_to_cost=os.environ.get('MOVE_OTHER_TO_COST', '0') == '1',
        trail_x=1e9, trail_y=0,                    # no trailing
    )


if __name__ == '__main__':
    engine.main(config())
