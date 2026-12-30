import sys; sys.path.insert(0,'.')
from sim import *
def st(g):
    pnl = g.pnl.values - COMM*g.qty.values; w=pnl[pnl>0].sum(); l=-pnl[pnl<=0].sum()
    eq=np.cumsum(pnl); dd=(eq-np.maximum.accumulate(np.maximum(eq,0))).min()
    y=(g.assign(n=pnl).groupby(g.entry_time.dt.year).n.sum()/1000).round(1)
    na=int(g.added.sum()) if 'added' in g else 0
    return dict(net=round(pnl.sum()), pf=round(w/l,2), dd=round(dd), adds=na, yrs=[float(y.get(k,0)) for k in range(2022,2027)])
tests=[('now',{})]
for n in (2,4,6):
    for mode in ('handover','newhigh'):
        for stp in ('entry','p1'):
            tests.append(('%s +%d stop %s'%(mode,n,stp),{'add':dict(mode=mode,n=n,stop=stp)}))
    tests.append(('pullback@P1 +%d stop entry'%n,{'add':dict(mode='pullback',n=n,stop='entry')}))
    tests.append(('pullback@+0.15 +%d stop entry'%n,{'add':dict(mode='pullback',n=n,at=0.15,stop='entry')}))
for q in ((4,4),(3,3),(2,2),(4,2),(6,2)):
    tests.append(('partials %d+%d (runners %d)'%(q[0],q[1],12-sum(q)),{'q':q}))
for w,(a,b) in {'5y':('2021-12-10','2026-12-10'),'26':('2025-12-10','2026-12-10')}.items():
    mk=Market(a,b); c=area_cands(mk)
    for name,p in tests:
        print(w,'%-32s'%name,st(run(mk,c,p)),flush=True)
