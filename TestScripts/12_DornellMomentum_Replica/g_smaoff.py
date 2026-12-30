import sys; sys.path.insert(0,'.')
from sim import *
def st(g):
    pnl=g.pnl.values-COMM*g.qty.values; w=pnl[pnl>0].sum(); l=-pnl[pnl<=0].sum()
    eq=np.cumsum(pnl); dd=(eq-np.maximum.accumulate(np.maximum(eq,0))).min()
    y=(g.assign(n=pnl).groupby(g.entry_time.dt.year).n.sum()/1000).round(1)
    return '%3d trades  $%5.1fk  PF %.2f  DD %5.1fk  years %s'%(len(g),pnl.sum()/1000,w/l,dd/1000,[float(y.get(k,0)) for k in range(2022,2027)])
mk=Market('2021-12-10','2026-12-10'); c=area_cands(mk)
base=run(mk,c,{}); off=run(mk,c,{'sma':False})
print('now: 15m>1h OR 1h rising   ', st(base))
print('15m>1h only                ', st(run(mk,c,{'sma_rising':False})))
print('no SMA filter              ', st(off))
# the trades the filter blocks: in the no-filter run, entries where 15m<1h and 1h not rising
i=off.chart_i.values
blk=~(mk.s15[i]>mk.s1h[i]) & ~((mk.i60[i]>=20)&(mk.s1h[i]>mk.s1h_prev[i]))
print('blocked type (no-filter run)', st(off[blk]))
print('passing type (no-filter run)', st(off[~blk]))
