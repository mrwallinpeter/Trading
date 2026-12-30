import sys; sys.path.insert(0,'.')
from sim import *
def st(g):
    pnl = g.pnl.values - COMM*g.qty.values; w=pnl[pnl>0].sum(); l=-pnl[pnl<=0].sum()
    eq=np.cumsum(pnl); dd=(eq-np.maximum.accumulate(np.maximum(eq,0))).min()
    y=(g.assign(n=pnl).groupby(g.entry_time.dt.year).n.sum()/1000).round(1)
    hold=((g.exit_time-g.entry_time).dt.total_seconds()/3600)
    return dict(n=len(g), net=round(pnl.sum()), pf=round(w/l,2), dd=round(dd), max_hold_h=round(hold.max()), exits=g.exit_reason.value_counts().to_dict(), yrs=[float(y.get(k,0)) for k in range(2022,2027)])
if __name__ == "__main__":
    for w,(a,b) in {'5y':('2021-12-10','2026-12-10'),'26':('2025-12-10','2026-12-10')}.items():
      mk = Market(a,b); c = area_cands(mk)
      for ov in ['none','handover','handover_stacked','all']:
          r = st(run(mk, c, {'overnight': ov})); print(w, ov, r, flush=True)
