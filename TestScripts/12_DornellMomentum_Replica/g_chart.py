import sys; sys.path.insert(0,'.')
from ev import *
def ind(mk):
    if hasattr(mk,'_ind'): return mk._ind
    C,H,L=mk.C,mk.H,mk.L; a=mk.atr14; n=mk.n; I={}
    age=mk.age; ci=np.arange(n)-age; base=C[np.maximum(ci-1,0)]
    I['since']=(C-base)/a
    for k in (1,2,3,4,6): I['roc%d'%k]=(C-np.roll(C,k))/a
    for k in (4,8,12,20): I['brk%d'%k]=C-pd.Series(H).shift(1).rolling(k).max().values
    for k in (4,8): 
        net=C-np.roll(C,k); path=pd.Series(np.abs(np.diff(C,prepend=C[0]))).rolling(k).sum().values; I['er%d'%k]=np.where(path>0,net/path,0)
    I['mslope']=(mk.mline-np.roll(mk.mline,1))/mk.unit
    d=np.diff(C,prepend=C[0]); up=pd.Series(np.maximum(d,0)).ewm(alpha=1/14).mean(); dn=pd.Series(np.maximum(-d,0)).ewm(alpha=1/14).mean()
    I['rsi']=(100-100/(1+up/dn)).values
    I['body']=(C-mk.O)/a; I['clpos']=np.where(H>L,(C-L)/(H-L),0.5)
    mk._ind=I; return I
tests=[]
for x in (20,30,45,60,80): tests.append(('hist>=%d'%x, lambda mk,x=x: mk.hist>=x))
for x in (0.5,0.8,1.0,1.3,1.6,2.0): tests.append(('since>=%.1f'%x, lambda mk,x=x: ind(mk)['since']>=x))
for k in (1,2,3,4,6):
    for x in (0.5,0.8,1.0,1.3,1.6,2.0): tests.append(('roc%d>=%.1f'%(k,x), lambda mk,k=k,x=x: ind(mk)['roc%d'%k]>=x))
for k in (4,8,12,20): tests.append(('brk%d'%k, lambda mk,k=k: ind(mk)['brk%d'%k]>0))
for k in (4,8):
    for x in (0.5,0.7,0.85): tests.append(('er%d>=%.2f'%(k,x), lambda mk,k=k,x=x: (ind(mk)['er%d'%k]>=x)))
for x in (3,6,10,15,20): tests.append(('mslope>=%d'%x, lambda mk,x=x: ind(mk)['mslope']>=x))
for x in (55,60,65,70): tests.append(('rsi>=%d'%x, lambda mk,x=x: ind(mk)['rsi']>=x))
for x in (0.5,0.8,1.0,1.3): tests.append(('body>=%.1f'%x, lambda mk,x=x: ind(mk)['body']>=x))
for x in (30,40,50): tests.append(('area>=%d (ref)'%x, lambda mk,x=x: mk.area>=x))
rows=[]
for name,f in tests:
    r={'trig':name}
    for w in ['26','5y']:
        s,_=ev(lambda mk: chart_trigger(mk, f(mk)), name, w, show=False)
        r[w+'_n']=s['n']; r[w+'_net']=s['net']; r[w+'_pf']=s['pf']; r[w+'_dd']=s['dd']
        if w=='5y': r['yrs']=[v for k,v in sorted(s['years'].items()) if k>2021]
    rows.append(r)
R=pd.DataFrame(rows); R.to_pickle('g_chart.pkl'); pd.set_option('display.width',250)
print(R.sort_values('26_net',ascending=False).head(20).to_string())
print(R.sort_values('5y_net',ascending=False).head(20).to_string())
