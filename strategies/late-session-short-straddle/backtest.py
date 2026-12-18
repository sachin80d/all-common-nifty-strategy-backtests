"""Afternoon short straddle — NIFTY intraday, 150 minutes before the close (MODE atm).

Rules (defaults in strategy.json): ENTRY_MIN_BEFORE_CLOSE (150) minutes before the 15:30 close (13:00) sell the
ATM call and put of the nearest weekly, 1 each; each leg stops LEG_SL_PCT (30) % above its sale; EXIT_MIN_BEFORE_CLOSE (30) minutes
before the close (15:00). (The 15:40 close from Aug 2026 is not in our data, so 13:00 / 15:00 throughout; MODE expiry_strangle
not run.)

This is late-morning-straddle-trailing-legs with no trail, so it runs that engine (entry at the open of the ENTRY bar, realistic stop
fills, costs.py model) on this folder.

    python backtest.py 2021-10-01 2026-09-30
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    'straddle_engine', os.path.join(os.path.dirname(HERE), 'late-morning-straddle-trailing-legs', 'backtest.py'))
engine = importlib.util.module_from_spec(_spec)
sys.modules['straddle_engine'] = engine
_spec.loader.exec_module(engine)
engine.use_strategy(HERE)


def config():
    return engine.Config(name='afternoon_late_session_short_straddle_strangle', entry_time=os.environ.get('ENTRY_TIME', '13:00'),
                         exit_time=os.environ.get('EXIT_TIME', '15:00'), leg_sl_pct=float(os.environ.get('LEG_SL_PCT', 30)),
                         entry_px=os.environ.get('ENTRY_PX', 'open'), trail_x=1e9, trail_y=0)


if __name__ == '__main__':
    engine.main(config())
