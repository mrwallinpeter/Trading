import sys; sys.path.insert(0,'.')
from sim import *
exec(open('g_ext15.py').read().split("def st(g):")[1].split("print('\\nfilter")[0].join(["def st(g):",""])) if False else None
def st(g):
    pnl=g.pnl.values-COMM*g.qty.values; w=pnl[pnl>0].sum(); l=-pnl[pnl<=0].sum()
    eq=np.cumsum(pnl); dd=(eq-np.maximum.accumulate(np.maximum(eq,0))).min()
    y=(g.assign(n=pnl).groupby(g.entry_time.dt.year).n.sum()/1000).round(1)
    return '%3d $%5.1fk PF %.2f DD %5.1fk %s'%(len(g),pnl.sum()/1000,w/l,dd/1000,[float(y.get(k,0)) for k in range(2022,2027)])
mk=Market('2021-12-10','2026-12-10'); c=area_cands(mk)
print(' none          ', st(run(mk,c,{})))
for x in (1.5,1.75,2,2.25,2.5,3,4):
    print(' max %.2f ATR  '%x, st(run(mk,c,{'max_ext':x})))
mk1=Market('2025-12-10','2026-12-10'); c1=area_cands(mk1)
print('2026 window: none', st(run(mk1,c1,{})), '| max 2.0', st(run(mk1,c1,{'max_ext':2.0})), '| max 2.5', st(run(mk1,c1,{'max_ext':2.5})))
