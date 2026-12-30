import sys; sys.path.insert(0,'.')
from ev import *
import itertools
def base_c(mk):
    cid=cross_ids(mk); return [(t,i,int(cid[i]),r) for t,i,m,r in area_cands(mk)]
def merge(*l): return sorted([c for x in l for c in x], key=lambda c:(c[0],c[2]))
rows=[]
for n,thr,win in itertools.product([3,5,7,10],[1.0,1.3,1.6,2.0,2.5,3.0],[5,7,10,0]):
    for mode in ['replace','OR area']:
        if mode=='replace': f=lambda mk,n=n,thr=thr,win=win: roc_after_cross(mk,3,n,thr,'atr',win)
        else: f=lambda mk,n=n,thr=thr,win=win: merge(base_c(mk), roc_after_cross(mk,3,n,thr,'atr',win))
        r={'mode':mode,'n3':n,'thr':thr,'win':win}
        for w in ['26','5y']:
            s,_=ev(f,'',w,show=False)
            r[w+'_n']=s['n']; r[w+'_net']=s['net']; r[w+'_pf']=s['pf']; r[w+'_dd']=s['dd']
            if w=='5y': r['yrs']=[v for k,v in sorted(s['years'].items()) if k>2021]
        rows.append(r)
R=pd.DataFrame(rows); R.to_pickle('g_roc2.pkl')
