import sys; sys.path.insert(0,'.')
from ev import *
import itertools
def base_c(mk):
    cid=cross_ids(mk); return [(t,i,int(cid[i]),r) for t,i,m,r in area_cands(mk)]
def merge(*l): return sorted([c for x in l for c in x], key=lambda c:(c[0],c[2]))
rows=[]
s26,_=ev(base_c,'baseline','26',show=False); s5,_=ev(base_c,'baseline','5y',show=False)
rows.append({'cfg':'BASELINE','26_n':s26['n'],'26_net':s26['net'],'26_pf':s26['pf'],'26_dd':s26['dd'],'5y_n':s5['n'],'5y_net':s5['net'],'5y_pf':s5['pf'],'5y_dd':s5['dd'],'yrs':[v for k,v in sorted(s5['years'].items()) if k>2021]})
for p,n,thr,win in itertools.product([3,5],[2,3,4],[0.8,0.9,1.0,1.1,1.2,1.4],[1,2]):
    if p==5 and n==4: continue
    f=lambda mk,p=p,n=n,thr=thr,win=win: merge(base_c(mk), roc_after_cross(mk,p,n,thr,'atr',win))
    r={'cfg':'p%d n%d thr%.1f w%d'%(p,n,thr,win)}
    for w in ['26','5y']:
        s,_=ev(f,'',w,show=False)
        r[w+'_n']=s['n']; r[w+'_net']=s['net']; r[w+'_pf']=s['pf']; r[w+'_dd']=s['dd']
        if w=='5y': r['yrs']=[v for k,v in sorted(s['years'].items()) if k>2021]
    rows.append(r)
R=pd.DataFrame(rows); R.to_pickle('g_or.pkl'); pd.set_option('display.width',250); pd.set_option('display.max_rows',100)
b=R.iloc[0]; R['beat_both']=(R['26_net']>b['26_net'])&(R['5y_net']>b['5y_net'])
R['yrs_better']=R.yrs.apply(lambda y: sum(a>c for a,c in zip(y,b['yrs'])))
print(R.sort_values('5y_net',ascending=False).to_string())
