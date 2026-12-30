import sys; sys.path.insert(0,'.')
from sim import *
mk=Market('2021-12-10','2026-12-10'); c=area_cands(mk); t=run(mk,c,{})
t['net']=t.pnl-COMM*t.qty; t['win']=t.net>0; t['year']=t.entry_time.dt.year
d=mk.d; h=d.Close.resample('60min',label='right',closed='right').last().dropna()
s=h.rolling(20).mean()
for n in (1,3,5):
    t['sl%d'%n]=((s-s.shift(n))/n/s*100).reindex(t.dec_time,method='ffill').values
i=t.chart_i.values
t['above1h']=mk.s15[i]>mk.s1h[i]; t['c_above1h']=mk.C[i]>mk.s1h[i]
t['h1pos']=mk.hist1[i]>0; t['stack']=mk.stacked[i]
t['dist']=(mk.s15[i]-mk.s1h[i])/mk.atr14[i]
def summ(g):
    w=g.net[g.net>0].sum(); l=-g.net[g.net<=0].sum()
    return pd.Series(dict(n=len(g),net=round(g.net.sum()/1000,1),pf=round(w/l,2) if l else np.nan,win=round(100*g.win.mean()),avg=round(g.net.mean())))
print('Winners vs losers, medians:')
print(t.groupby('win')[['sl1','sl3','sl5','dist']].median().round(4))
for col in ('above1h','c_above1h','h1pos','stack'):
    print('\n',col); print(t.groupby(col).apply(summ))
for n in (1,3,5):
    t['b']=pd.cut(t['sl%d'%n],[-1,-0.02,-0.01,0,0.01,0.02,0.03,0.05,1])
    print('\n1h SMA slope over %d bars (%% per 1h bar):'%n); print(t.groupby('b',observed=True).apply(summ).to_string())
t['b']=pd.cut(t.sl3,[-1,-0.01,0,0.03,1],labels=['<-0.01','-0.01..0','0..0.03','>0.03'])
print('\nnet per year by slope (3 bars), $k:'); print(t.pivot_table(index='b',columns='year',values='net',aggfunc='sum',observed=True).div(1000).round(1))
print('\nPF per year by slope (3 bars):')
print(t.groupby(['b','year'],observed=True).apply(lambda g: round(g.net[g.net>0].sum()/max(1,-g.net[g.net<=0].sum()),2)).unstack())
for x in (0,0.005,0.01,0.015,0.02,0.03):
    k=t[t.sl3>=-x]; print('filter n=3 x=%.3f: %s'%(x, summ(k).to_dict()), 'years', (k.groupby('year').net.sum()/1000).round(1).tolist())
print('\nclose below 1h SMA, per year:'); g=t[~t.c_above1h]; print(g.groupby('year').net.agg(['count','sum']).round(0).T)
