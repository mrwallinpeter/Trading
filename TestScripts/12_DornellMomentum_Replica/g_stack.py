import sys; sys.path.insert(0,'.')
from sim import *
mk = Market('2021-12-10','2026-12-10')
def st(g):
    if not len(g): return dict(n=0)
    pnl = g.pnl.values - COMM*g.qty.values; w=pnl[pnl>0].sum(); l=-pnl[pnl<=0].sum()
    eq=np.cumsum(pnl); dd=(eq-np.maximum.accumulate(np.maximum(eq,0))).min()
    y=(g.assign(n=pnl).groupby(g.entry_time.dt.year).n.sum()/1000).round(1)
    return dict(n=len(g), net=round(pnl.sum()), pf=round(w/l,2) if l else np.inf, dd=round(dd), yrs=[float(y.get(k,0)) for k in range(2022,2027)])
s4slope = mk.s4h - mk.s4h_prev; s1slope = mk.s1h - mk.s1h_prev
sc = mk.d.groupby('sess').Close.last(); d50 = pd.Series(mk.b15.sess.values).map(sc.rolling(50).mean().shift(1)).values
C = mk.C
conds = {
 'shorts as now': lambda i: True,
 'stacked: 15m<1h<4h': lambda i: mk.stacked_dn[i],
 'stacked + close below 15m SMA': lambda i: mk.stacked_dn[i] and C[i] < mk.s15[i],
 'stacked + 1h and 4h SMA falling': lambda i: mk.stacked_dn[i] and s1slope[i] < 0 and s4slope[i] < 0,
 'stacked + below 50-day': lambda i: mk.stacked_dn[i] and C[i] < d50[i],
}
for name, f in conds.items():
    c = [x for x in area_cands(mk, longs=False, shorts=True) if f(x[1])]
    df = run(mk, c, {})
    print('SHORT', name, st(df), flush=True)
lc = {'longs as now': lambda i: True, 'longs stacked 15m>1h>4h': lambda i: mk.stacked[i]}
for name, f in lc.items():
    c = [x for x in area_cands(mk) if f(x[1])]
    print('LONG ', name, st(run(mk, c, {})), flush=True)
