import sys; sys.path.insert(0,'.')
from sim import *
mk = Market('2021-12-10','2026-12-10'); mk26 = Market('2025-12-10','2026-12-10')
def st(df, d):
    g = df[df.direction==d] if len(df) else df
    if not len(g): return dict(n=0)
    pnl = g.pnl.values - COMM*g.qty.values; w=pnl[pnl>0].sum(); l=-pnl[pnl<=0].sum()
    eq=np.cumsum(pnl); dd=(eq-np.maximum.accumulate(np.maximum(eq,0))).min()
    y = (g.assign(n=pnl).groupby(g.entry_time.dt.year).n.sum()/1000).round(1)
    return dict(n=len(g), net=round(pnl.sum()), pf=round(w/l,2), dd=round(dd), stops=int((g.exit_reason=='Stop loss').sum()), yrs=[y.get(k,0) for k in range(2022,2027)])
rows=[]
if __name__ != "__main__": test = lambda *a, **k: None
def test(label, p, longs=True):
    df = run(mk, area_cands(mk, longs=longs, shorts=True), p); df26 = run(mk26, area_cands(mk26, longs=longs, shorts=True), p)
    s5 = st(df,-1); s26 = st(df26,-1); l5 = st(df,1)
    allnet = round((df.pnl - COMM*df.qty).sum())
    r = {'test':label, 'S_n':s5['n'], 'S_net':s5.get('net'), 'S_pf':s5.get('pf'), 'S_dd':s5.get('dd'), 'S_stops':s5.get('stops'), 'S_yrs(k)':s5.get('yrs'), 'S26':s26.get('net'), 'L_net':l5.get('net'), 'ALL_net':allnet}
    rows.append(r); print(r, flush=True)
test('shorts as now (both dirs)', {})
for x in (0.5, 0.75, 1.0, 1.5): test('short max ext %.2f'%x, {'short':{'max_ext':x}})
for x in (50, 60, 70, 85): test('short max area %d'%x, {'short':{'max_area':x}})
for x in (0.0, 0.1, 0.2): test('short max 4h slope %.1f'%x, {'short':{'max_4hslope':x}})
for p2 in (0.15, 0.20): test('short p2 %.2f'%p2, {'short':{'p2':p2}})
for sp in (0.25, 0.3, 0.5): test('short stop %.2f'%sp, {'short':{'stop':sp}})
test('short q 6/6', {'short':{'q':(6,6)}})
test('short histexit 40', {'short':{'histexit':40}})
test('short no handover', {'short':{'peak':1000}})
R=pd.DataFrame(rows); R.to_pickle('g_short.pkl'); pd.set_option('display.width',250); print(R.to_string())
