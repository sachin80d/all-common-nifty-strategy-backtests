"""Build site/web/index.html: one self-contained page listing every strategy with its backtest.
Everything is embedded, so the file also opens straight from disk.

For each strategies/<id>/ it reads strategy.json (name, settings, cost model, capital) and the
widest-dated trade log in trade_logs/ (RUN_TAG'd runs are skipped).

Usage: python site/build.py
"""
import ast
import base64
import glob
import json
import os
import re
from datetime import date

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STRATEGIES = os.path.join(ROOT, 'strategies')
TEMPLATE = os.path.join(HERE, 'template.html')
OUT = os.path.join(HERE, 'web', 'index.html')
FONTS_DIR = os.path.join(HERE, 'fonts')
REPO_URL = 'https://github.com/sachin80d/all-common-nifty-strategy-backtests'
FULL_RUN = re.compile(r'_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})\.csv$')
GST = 0.18
CATEGORIES = {
    'intraday_option_selling': 'Option selling · intraday', 'positional_options': 'Option selling · positional',
    'expiry_day': 'Expiry day', 'option_buying': 'Option buying', 'directional_futures': 'Futures · technical',
    'market_structure': 'OI · PCR · VIX signals', 'event': 'Events & results', 'calendar_seasonality': 'Calendar & seasonality',
    'research_anomaly': 'Research anomalies', 'stock_fno': 'Stock F&O ideas on NIFTY',
}


def trade_log(sid):
    """The widest-dated full-run trade log of a strategy (path, start, end), or None."""
    runs = []
    for path in glob.glob(os.path.join(STRATEGIES, sid, 'trade_logs', '*.csv')):
        m = FULL_RUN.search(os.path.basename(path))
        if m and 'validation' not in os.path.basename(path):
            a, b = m.groups()
            runs.append(((date.fromisoformat(b) - date.fromisoformat(a)).days, path, a, b))
    return max(runs)[1:] if runs else None


def results(sid, meta):
    found = trade_log(sid)
    if not found:
        return None
    path, a, b = found
    df = pd.read_csv(path)
    c = meta['costs']
    qty = int(df.qty.iloc[0])
    # orders per trade: the log's own column, else futures logs (entry_px) 2, option logs 4
    orders = df.orders.astype(int) if 'orders' in df else pd.Series(2 if 'entry_px' in df.columns else 4, index=df.index)
    reasons = sorted(df.exit_reason.astype(str).unique())
    ridx = {r: i for i, r in enumerate(reasons)}
    return {
        'window': [a, b], 'trades': len(df),
        'lot_size': int(df.lot_size.iloc[0] if 'lot_size' in df else qty), 'qty': qty,
        'costs': {'brokerage_per_order': c['brokerage_per_order'], 'brokerage_gst': GST, 'orders': int(orders.sum()),
                  'slippage_per_fill': round(c['slippage_per_fill'] * qty / c['ref_lot'], 4),
                  'slippage_measured': c['slippage_measured'],
                  'taxes_breakdown': {'total': round(float(df.taxes.sum()))}},
        'reasons': reasons,
        # [entry date, exit time, gross pnl, taxes, orders, exit-reason index]
        'tr': [[str(r.date), str(r.exit_time)[:16], round(float(r.gross_pnl), 2), round(float(r.taxes), 2), int(o), ridx[str(r.exit_reason)]]
               for r, o in zip(df.itertuples(), orders)],
    }


def rules(sid):
    """The backtest's module docstring, without its command-line usage lines."""
    with open(os.path.join(STRATEGIES, sid, 'backtest.py')) as f:
        doc = ast.get_docstring(ast.parse(f.read())) or ''
    keep = [ln for ln in doc.splitlines() if 'python backtest.py' not in ln and not ln.startswith('Full run')]
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(keep)).strip()


STOP = {'nifty', 'and', 'with', 'the', 'of', 'a', 'on', 'or', 'to', 'at', 'in', 'for', 'by', 'day', 'short', 'long'}


def similar(sid, metas, n=6):
    """Same category first, then the most shared words in the id."""
    words = set(sid.split('-')) - STOP
    cat = metas[sid]['category']
    scored = []
    for other, m in metas.items():
        if other == sid:
            continue
        shared = sorted(words & (set(other.split('-')) - STOP))
        same = m['category'] == cat
        if shared or same:
            scored.append((-(len(shared) + (1.5 if same else 0)), other, shared, same))
    return [{'id': o, 'shares': sh, 'same': same} for _, o, sh, same in sorted(scored)[:n]]


def font_css():
    """fonts/fonts.css with each woff2 inlined, so the page works offline."""
    with open(os.path.join(FONTS_DIR, 'fonts.css')) as f:
        css = f.read()

    def inline(m):
        with open(os.path.join(FONTS_DIR, m.group(1)), 'rb') as f:
            return 'url(data:font/woff2;base64,' + base64.b64encode(f.read()).decode() + ')'
    return re.sub(r'url\(([^)]+\.woff2)\)', inline, css)


def build():
    metas = {}
    for p in sorted(glob.glob(os.path.join(STRATEGIES, '*', 'strategy.json'))):
        with open(p) as f:
            m = json.load(f)
        metas[m['id']] = m
    lib, S = [], {}
    for sid, m in metas.items():
        ext = results(sid, m)
        lib.append({'id': sid, 'name': m['name'], 'cat': m['category'], 'catLabel': m['category_label'],
                    'style': m['style'], 'symbol': m['symbol'], 'aliases': m['aliases']})
        if ext:
            lib[-1]['ext'] = ext['window']
        S[sid] = {
            'overview': {'name': m['name'], 'what_it_does': m['description'], 'category_label': m['category_label'],
                         'symbol': m['symbol'], 'style': m['style'], 'complexity': f"{m['complexity']} complexity"},
            'settings': m['params'], 'rules': rules(sid), 'ext': ext, 'capital': m['capital'],
            'notes': m.get('notes') or [], 'similar': similar(sid, metas),
        }
    starts = [date.fromisoformat(L['ext'][0]) for L in lib if 'ext' in L]
    ends = [date.fromisoformat(L['ext'][1]) for L in lib if 'ext' in L]
    data = {
        'meta': {'built': date.today().isoformat(), 'repo': REPO_URL,
                 'years': round((max(ends) - min(starts)).days / 365.25) if starts else 0},
        'cats': CATEGORIES, 'lib': lib, 'S': S,
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    with open(TEMPLATE) as f:
        html = f.read()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        f.write(html.replace('/*__FONTS__*/', font_css()).replace('/*__DATA__*/null', payload))
    print(f'  {len(lib)} strategies → {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)')


if __name__ == '__main__':
    build()
