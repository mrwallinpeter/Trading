import sys; sys.path.insert(0,'.')
from sim import *
def st(g):
    pnl = g.pnl.values - COMM*g.qty.values; w=pnl[pnl>0].sum(); l=-pnl[pnl<=0].sum()
    eq=np.cumsum(pnl); dd=(eq-np.maximum.accumulate(np.maximum(eq,0))).min()
    y=(g.assign(n=pnl).groupby(g.entry_time.dt.year).n.sum()/1000).round(1)
    return dict(n=len(g), net=round(pnl.sum()), pf=round(w/l,2), dd=round(dd), yrs=[float(y.get(k,0)) for k in range(2022,2027)])
tests=[('now',{})]
for m in (30,45,60,90):
    for x in (0.05,0.08):
        tests.append(('time exit %dmin unless +%.2f%%'%(m,x),{'time_exit':(m,x)}))
for b in (0.0,0.02,-0.1): tests.append(('stop to entry%+.2f%% after P1'%b,{'be_p1':b}))
for b in (0.0,0.05,0.10,0.15): tests.append(('runner stop to +%.2f%% after P2'%b,{'lock_p2':b}))
tests.append(('entries from 14:00',{'entry_from':1400}))
tests.append(('entries from 13:30',{'entry_from':1330}))
for w,(a,b) in {'5y':('2021-12-10','2026-12-10'),'26':('2025-12-10','2026-12-10')}.items():
    mk=Market(a,b); c=area_cands(mk)
    for name,p in tests:
        if name.startswith('entries from 13:30'):
            # half-hour start: filter candidates instead (entry_from is HHMM)
            pass
        r=st(run(mk,c,p)); print(w,'%-36s'%name,r,flush=True)
