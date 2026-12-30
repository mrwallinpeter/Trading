import sys, json; sys.path.insert(0, '.')
exec(open('g_past15c.py').read().split("for base in")[0])          # 15m replica + regime5s + trades()
OUT = sys.argv[1]                                                   # output folder
# 15m: Dornell_Past5mSize (Baseline + max distance 2.0 + entries 14:00, 24 good / 6 not good by last 5 5m crosses >= 0)
BASE.clear(); BASE.update({'max_ext': 2.0, 'entry_from': 1400})
good = ~(regime5s(5, 'left') < 0.0); gg, gb = trades(good), trades(~good)
g15 = pd.concat([gg.assign(w=2.0), gb.assign(w=0.5)]).sort_values('entry_time')
g15['pnl_c'] = g15.net * g15.w; g15['qty_c'] = (g15.qty * g15.w).round().astype(int)
exec(open('g_deter5m.py').read().split("F = {")[0])                # 5m template pieces (M, B, sl5)
# 5m: Dornell5m_PastCrosses template (+ 5m slope >= -0.09), 1 contract
g5 = run(ret=True, mask=M & ~(sl5 < -0.09), **B); g5['t'] = pd.to_datetime(g5.t); g5['x'] = pd.to_datetime(g5.x)
# pnl after $1.30/contract commission; 15m at its actual size, 5m per 1 contract; times are chart time
rows = [dict(strategy='15m', entry=str(r.entry_time)[:16], exit=str(r.exit_time)[:16], pnl=round(float(r.pnl_c), 2), contracts=int(r.qty_c)) for r in g15.itertuples()]
rows += [dict(strategy='5m', entry=str(r.t)[:16], exit=str(r.x)[:16], pnl=round(float(r.net), 2), contracts=1) for r in g5.itertuples()]
rows.sort(key=lambda r: (r['exit'], r['strategy']))
meta = [dict(label='g_combo_export.py', value=open(__file__).read(), type='code', lang='python'),
        dict(label='Input', value='MES bars (1m, 5m, 15m, 1h), Dec 2021 to Oct 2026, through the Python replica of DornellMomentumStrategy (g_past15c.py) and DornellMacdCross5m (g_deter5m.py)')]
with open(OUT + 'trades.json', 'w') as f:
    json.dump(dict(rows=rows, meta=meta), f, separators=(',', ':'))
def summ(p):
    p = np.asarray(p); w = p[p > 0].sum(); l = -p[p <= 0].sum(); eq = np.cumsum(p); dd = (eq - np.maximum.accumulate(np.maximum(eq, 0))).min()
    return len(p), p.sum(), w / l, dd
print('15m: %d trades net $%.0f PF %.2f DD $%.0f' % summ(g15.pnl_c)); print('5m 1 contract: %d trades net $%.0f PF %.2f DD $%.0f' % summ(g5.net))
print('range', rows[0]['exit'], rows[-1]['exit'], len(rows), 'rows')
