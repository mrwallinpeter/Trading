import sys; sys.path.insert(0,'.')
from ev import *
import itertools
rows=[]
t0=time.time()
for n,thr,win,sc in itertools.product([1,2,3,5],[0.3,0.45,0.6,0.8,1.0,1.3],[1,2,4],[False,True]):
    if sc and n>1: continue
    r={'n3':n,'thr':thr,'win':win,'since':sc}
    for w in ['26','5y']:
        s,_=ev(lambda mk: roc_after_cross(mk,3,n,thr,'atr',win,sc), '', w, show=False)
        r[w+'_n']=s['n']; r[w+'_net']=s['net']; r[w+'_pf']=s['pf']; r[w+'_dd']=s['dd']
        if w=='5y': r['yrs']=s['years']; r['minyr']=min(v for k,v in s['years'].items() if k>2021)
    rows.append(r)
print('time',round(time.time()-t0))
R=pd.DataFrame(rows); pd.set_option('display.width',250); pd.set_option('display.max_columns',20)
R.to_pickle('g_roc.pkl')
print(R.sort_values('26_net',ascending=False).drop(columns='yrs').head(15).to_string())
print(R.sort_values('5y_net',ascending=False).drop(columns='yrs').head(15).to_string())
