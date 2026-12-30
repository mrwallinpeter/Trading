import sys; sys.path.insert(0,'.')
from ev import *
from g_or import base_c
def lim(mk, kind, f, n=3):
    t3,c3,h3,l3,_=sub_bars(mk,3); out=[]
    for t,i,m,r in base_c(mk):
        if kind=='bar':   mv=mk.C[i]-mk.L[i]                      # signal bar: close - low
        elif kind=='since': mv=mk.C[i]-mk.C[max(i-mk.age[i]-1,0)]   # move since the cross
        elif kind=='roc3':  k=np.searchsorted(t3,t,'right')-1; mv=c3[k]-c3[max(k-n,0)]   # last n 3-min candles
        mv=max(mv,0); out.append((t,i,m,(r, r-max(f*mv, 0.25))))
    return out
rows=[]
for kind,fs in [('bar',[0.1,0.2,0.3,0.4]),('since',[0.05,0.1,0.15,0.2]),('roc3',[0.1,0.2,0.3,0.4])]:
    for f in fs:
        r={'cfg':'%s %.2f'%(kind,f)}
        for w in ['26','5y']:
            s,_=ev(lambda mk: lim(mk,kind,f),'',w,show=False)
            r[w+'_n']=s['n']; r[w+'_net']=s['net']; r[w+'_pf']=s['pf']; r[w+'_dd']=s['dd']
            if w=='5y': r['yrs']=[v for k,v in sorted(s['years'].items()) if k>2021]
        rows.append(r)
pd.set_option('display.width',250); print(pd.DataFrame(rows).to_string())
