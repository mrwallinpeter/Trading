import sys; sys.path.insert(0,'.')
from sim import *
mk=Market('2021-12-10','2026-12-10'); c=area_cands(mk)
d=mk.d; T=mk.T; C=mk.C; n=mk.n
b60=bars(d,60); b240=bars(d,240)
T60=b60.index.values.astype('datetime64[ns]').astype(np.int64); T240=b240.index.values.astype('datetime64[ns]').astype(np.int64)
i60=np.searchsorted(T60,T,'right')-1; i240=np.searchsorted(T240,T,'right')-1
def htf(close,idx,L,back=0):
    s=sma_nt(close,L); j=idx-back
    return np.where(j>=L,s[np.maximum(j,0)],np.nan)
S15={L:np.where(np.arange(n)>=L,sma_nt(C,L),np.nan) for L in (10,20,50)}
def S1h(L,back=0): return htf(b60.Close.values,i60,L,back)
def S4h(L,back=0): return htf(b240.Close.values,i240,L,back)
assert np.nanmax(np.abs(S1h(20)-mk.s1h)[100:])<1e-6
def gt(a,b): return np.nan_to_num(a,nan=-1e18)>np.nan_to_num(b,nan=1e18)
def rising1h(L,k): return gt(S1h(L),S1h(L,k))
def rising4h(L,k): return gt(S4h(L),S4h(L,k))
def rising15(L,k): x=S15[L]; y=np.roll(x,k); y[:k]=np.nan; return gt(x,y)
def st(g):
    pnl=g.pnl.values-COMM*g.qty.values; w=pnl[pnl>0].sum(); l=-pnl[pnl<=0].sum()
    eq=np.cumsum(pnl); dd=(eq-np.maximum.accumulate(np.maximum(eq,0))).min()
    y=(g.assign(n=pnl).groupby(g.entry_time.dt.year).n.sum()/1000).round(1)
    return dict(n=len(g),net=round(pnl.sum()/1000,1),pf=round(w/l,2),dd=round(dd/1000,1),yrs=[float(y.get(k,0)) for k in range(2022,2027)])
R={}
a15=lambda L15=20,L1=20: gt(S15[L15],S1h(L1))
R['now: 15>1h | 1h up(1)']=a15()|rising1h(20,1)
for k in (2,3,5): R['15>1h | 1h up(%d)'%k]=a15()|rising1h(20,k)
R['15>1h | 1h up(1) | 4h up(1)']=a15()|rising1h(20,1)|rising4h(20,1)
R['15>1h | 4h up(1)']=a15()|rising4h(20,1)
R['15>1h | 4h up(3)']=a15()|rising4h(20,3)
R['15>1h only']=a15()
R['1h up(1) only']=rising1h(20,1)
R['1h up(3) only']=rising1h(20,3)
R['4h up(1) only']=rising4h(20,1)
R['close>1h | 1h up(1)']=gt(C,S1h(20))|rising1h(20,1)
R['close>1h']=gt(C,S1h(20))
R['15>4h | 4h up(1)']=gt(S15[20],S4h(20))|rising4h(20,1)
R['15>4h']=gt(S15[20],S4h(20))
R['1h>4h | 1h up(1)']=gt(S1h(20),S4h(20))|rising1h(20,1)
R['now & (1h>4h | 4h up)']=R['now: 15>1h | 1h up(1)']&(gt(S1h(20),S4h(20))|rising4h(20,1))
R['now & close>1h']=R['now: 15>1h | 1h up(1)']&gt(C,S1h(20))
R['now & 15m up(4)']=R['now: 15>1h | 1h up(1)']&rising15(20,4)
R['now & not(1h down & 4h down)']=R['now: 15>1h | 1h up(1)']&(rising1h(20,1)|rising4h(20,1)|gt(S15[20],S1h(20)))
R['(15>1h & 15m up(2)) | 1h up(1)']=(a15()&rising15(20,2))|rising1h(20,1)
for L15 in (10,20,50):
    for L1 in (10,20,50):
        if (L15,L1)==(20,20): continue
        R['len 15m %d / 1h %d: 15>1h | 1h up(1)'%(L15,L1)]=gt(S15[L15],S1h(L1))|rising1h(L1,1)
for L4 in (10,50):
    R['15>1h | 1h up | 4h(%d) up'%L4]=a15()|rising1h(20,1)|rising4h(L4,1)
rows=[]
for name,m in R.items():
    r=st(run(mk,c,{'sma':False,'mask':m})); rows.append((name,r)); print('%-42s'%name,r,flush=True)
import pickle; pickle.dump(rows,open('smagrid.pkl','wb'))
