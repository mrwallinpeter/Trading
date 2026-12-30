import sys; sys.path.insert(0,'.')
from sim import *
mk=Market('2021-12-10','2026-12-10'); c=area_cands(mk)
t=run(mk,c,{}); t['net']=t.pnl-COMM*t.qty; t['year']=t.entry_time.dt.year; t['win']=t.net>0
i=t.chart_i.values; a=mk.atr14[i]
t['dC']=(mk.C[i]-mk.s15[i])/a                 # signal close vs 15m SMA, in ATR(14)
t['dF']=(t.entry_price.values-mk.s15[i])/a     # fill vs 15m SMA
t['dP']=(mk.C[i]-mk.s15[i])/mk.s15[i]*100      # close vs SMA in % of price
t['d1h']=(mk.s15[i]-mk.s1h[i])/a               # 15m SMA vs 1h SMA
def summ(g):
    w=g.net[g.net>0].sum(); l=-g.net[g.net<=0].sum()
    return pd.Series(dict(n=len(g),net=round(g.net.sum()/1000,1),pf=round(w/l,2) if l else np.nan,win=round(100*g.win.mean()),avg=round(g.net.mean())))
print('medians winners/losers:'); print(t.groupby('win')[['dC','dF','dP','d1h']].median().round(3))
for col,bins in (('dC',[-9,0.5,1,1.5,2,2.5,3,4,99]),('dP',[-9,0.1,0.2,0.3,0.4,0.5,0.7,99]),('d1h',[-9,0,0.5,1,1.5,2,3,99])):
    t['b']=pd.cut(t[col],bins); print('\n',col); print(t.groupby('b',observed=True).apply(summ).to_string())
t['b']=pd.cut(t.dC,[-9,1.5,2.5,3.5,99])
print('\nnet per year by close-vs-15m-SMA (ATR), $k'); print(t.pivot_table(index='b',columns='year',values='net',aggfunc='sum',observed=True).div(1000).round(1))
def st(g):
    pnl=g.pnl.values-COMM*g.qty.values; w=pnl[pnl>0].sum(); l=-pnl[pnl<=0].sum()
    eq=np.cumsum(pnl); dd=(eq-np.maximum.accumulate(np.maximum(eq,0))).min()
    y=(g.assign(n=pnl).groupby(g.entry_time.dt.year).n.sum()/1000).round(1)
    return '%3d $%5.1fk PF %.2f DD %5.1fk %s'%(len(g),pnl.sum()/1000,w/l,dd/1000,[float(y.get(k,0)) for k in range(2022,2027)])
print('\nfilter runs (with knock-on), max close-vs-15m-SMA distance in ATR(14):')
dall=(mk.C-mk.s15)/mk.atr14
for x in (1.5,2,2.5,3,3.5,4,5):
    print(' max %.1f ATR: '%x, st(run(mk,c,{'mask':np.nan_to_num(dall,nan=0)<=x})))
pall=(mk.C-mk.s15)/mk.s15*100
for x in (0.3,0.4,0.5,0.6,0.8):
    print(' max %.1f %%  : '%x, st(run(mk,c,{'mask':np.nan_to_num(pall,nan=0)<=x})))
