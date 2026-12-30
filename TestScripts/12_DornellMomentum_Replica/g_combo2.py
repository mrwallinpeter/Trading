import sys; sys.path.insert(0,'.')
from sim import *
def st(g):
    pnl = g.pnl.values - COMM*g.qty.values; w=pnl[pnl>0].sum(); l=-pnl[pnl<=0].sum()
    eq=np.cumsum(pnl); dd=(eq-np.maximum.accumulate(np.maximum(eq,0))).min()
    y=(g.assign(n=pnl).groupby(g.entry_time.dt.year).n.sum()/1000).round(1)
    return round(pnl.sum()/1000,1), round(w/l,2), round(dd/1000,1), [float(y.get(k,0)) for k in range(2022,2027)]
mk5=Market('2021-12-10','2026-12-10'); c5=area_cands(mk5)
mk1=Market('2025-12-10','2026-12-10'); c1=area_cands(mk1)
rows=[]
for ef in (1300,1400):
  for q in ((5,5),(4,4),(3,3),(2,2)):
    for n in (0,2,4,6):
        p={'q':q,'entry_from':ef}
        if n: p['add']=dict(mode='handover',n=n,stop='entry')
        a=st(run(mk5,c5,p)); b=st(run(mk1,c1,p))
        r=(ef,'%d+%d'%q,n)+a[:3]+(b[0],b[1])+tuple(a[3])
        rows.append(r); print(r,flush=True)
import pandas as pd
df=pd.DataFrame(rows,columns=['from','partials','add','net5y','pf5y','dd5y','net26','pf26','y22','y23','y24','y25','y26'])
df.to_csv('combo2.csv',index=False)
print(df.sort_values('net5y',ascending=False).to_string(index=False))
