import sys; sys.path.insert(0,'.')
from ev import *
from g_chart import ind
def merge(*lists): return sorted([c for l in lists for c in l], key=lambda c:(c[0],c[2]))
tests=[]
A=lambda mk: mk.area>=40
for k,x in [(1,0.3),(1,0.5),(1,0.8),(2,0.5),(2,0.8),(3,0.8),(3,1.0),(6,1.0),(6,1.3)]:
    tests.append(('area&roc%d>=%.1f'%(k,x), lambda mk,k=k,x=x: chart_trigger(mk, A(mk)&(ind(mk)['roc%d'%k]>=x))))
for k,x in [(1,1.5),(1,2.0),(2,2.0),(2,2.5)]:
    tests.append(('area&roc%d<%.1f'%(k,x), lambda mk,k=k,x=x: chart_trigger(mk, A(mk)&(ind(mk)['roc%d'%k]<x))))
for x in (0.5,0.6,0.7,0.8): tests.append(('area&clpos>=%.1f'%x, lambda mk,x=x: chart_trigger(mk, A(mk)&(ind(mk)['clpos']>=x))))
for x in (0.3,0.5,0.7): tests.append(('area&er8>=%.1f'%x, lambda mk,x=x: chart_trigger(mk, A(mk)&(ind(mk)['er8']>=x))))
for x in (55,60,75): tests.append(('area&rsi>=%d'%x, lambda mk,x=x: chart_trigger(mk, A(mk)&(ind(mk)['rsi']>=x))))
for x in (75,80): tests.append(('area&rsi<%d'%x, lambda mk,x=x: chart_trigger(mk, A(mk)&(ind(mk)['rsi']<x))))
tests.append(('area&brk8', lambda mk: chart_trigger(mk, A(mk)&(ind(mk)['brk8']>0))))
# early start OR
for n,thr,win in [(3,1.0,1),(3,1.0,2),(3,1.3,1),(3,1.3,2),(2,1.0,1),(5,1.3,2),(1,0.8,1),(1,1.0,2)]:
    tests.append(('area OR roc3m n%d>=%.1f w%d'%(n,thr,win), lambda mk,n=n,thr=thr,win=win: merge(chart_trigger(mk,A(mk)), roc_after_cross(mk,3,n,thr,'atr',win))))
    tests.append(('area & roc3m n%d>=%.1f w%d first'%(n,thr,win), None))
tests=[t for t in tests if t[1]]
rows=[]
for name,f in tests:
    r={'trig':name}
    for w in ['26','5y']:
        s,_=ev(f, name, w, show=False)
        r[w+'_n']=s['n']; r[w+'_net']=s['net']; r[w+'_pf']=s['pf']; r[w+'_dd']=s['dd']
        if w=='5y': r['yrs']=[v for k,v in sorted(s['years'].items()) if k>2021]
    rows.append(r)
R=pd.DataFrame(rows); R.to_pickle('g_combo.pkl'); pd.set_option('display.width',250)
print(R.sort_values('5y_net',ascending=False).to_string())
