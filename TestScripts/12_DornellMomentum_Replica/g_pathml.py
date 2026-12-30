import sys; sys.path.insert(0,'.')
from sim import *
import pandas as pd, pickle
CHK=(15,30,45,60)
mk=Market('2021-12-10','2026-12-10'); cands=area_cands(mk)
p0=dict(DEF)
NS=60_000_000_000
def feats(mk, tr, k, ke, fill, i_entry):
    h=mk.h1[ke:k+1]; l=mk.l1[ke:k+1]; c=mk.c1[ke:k+1]
    sc=100/fill
    hi=np.maximum.accumulate(h); lo=np.minimum.accumulate(l)
    mfe=(hi[-1]-fill)*sc; mae=(lo[-1]-fill)*sc; now=(c[-1]-fill)*sc
    n=len(c)
    j=np.searchsorted(mk.T, mk.t1[k], 'right')-1
    a=mk.atr14[j]
    f=dict(mfe=mfe, mae=mae, now=now, giveback=mfe-now, fromlow=now-mae,
           t_mfe=(n-1-np.argmax(h))/n, t_mae=(n-1-np.argmin(l))/n,
           newhighs=int((np.diff(hi)>0).sum()), slope5=(c[-1]-c[max(0,n-6)])*sc,
           slope15=(c[-1]-c[max(0,n-16)])*sc, rng15=(h[-15:].max()-l[-15:].min())*sc,
           p1=float(mfe>=0.10), p2=float(mfe>=0.25),
           hist=mk.hist[j]/max(mk.hmax[j],1e-9) if mk.hist[j]>0 else mk.hist[j]/max(abs(mk.hmax[j]),1e-9),
           dhist=(mk.hist[j]-mk.hist[j-1]), area=mk.area[j],
           h1=mk.hist1[j]/max(abs(mk.hmax1[j]),1e-9), stacked=float(mk.stacked[j]),
           s15_1h=(mk.s15[j]-mk.s1h[j])/a, c_s15=(mk.C[j]-mk.s15[j])/a, natr=a/mk.C[j]*100,
           hour=mk.hhmm[i_entry]//100+ (mk.hhmm[i_entry]%100)/60, area_e=mk.area[i_entry],
           natr_e=mk.atr8[i_entry]/mk.C[i_entry]*100, dow=pd.Timestamp(mk.T[i_entry]).dayofweek)
    return f
rows=[]
def go(indep):
    entered=set(); free=-1
    for c in cands:
        t_dec,i,mid,ref,d=c
        if mid in entered or (not indep and t_dec<free): continue
        entered.add(mid)
        hh=pd.Timestamp(t_dec)
        if filters(mk,i,hh.hour*100+hh.minute,mk.nyhhmm[i],p0,1) or i<14: continue
        tr,tfree=sim_trade(mk,t_dec,i,ref,p0,1)
        if not indep: free=tfree
        if tr is None: continue
        ke=np.searchsorted(mk.t1,tr['entry_time']); fill=tr['entry_price']
        hold=tr['pnl']-COMM*tr['qty']
        for T in CHK:
            if tr['exit_time']-tr['entry_time'] <= T*NS: continue
            tx,_=sim_trade(mk,t_dec,i,ref,dict(p0,time_exit=(T,1e9)),1)
            if tx['exit_reason']!='TimeExit': continue
            k=ke+np.searchsorted(mk.t1[ke:]-mk.t1[ke], T*NS)   # bar where the time exit became due
            f=feats(mk,tr,k,ke,fill,i)
            f.update(T=T, indep=indep, mid=mid, entry_time=pd.Timestamp(tr['entry_time']), year=pd.Timestamp(tr['entry_time']).year,
                     hold=hold, exitT=tx['pnl']-COMM*tx['qty'], final_reason=tr['exit_reason'])
            rows.append(f)
go(False); go(True)
df=pd.DataFrame(rows); df.to_pickle('pathml.pkl')
print(df.groupby(['indep','T']).size())
