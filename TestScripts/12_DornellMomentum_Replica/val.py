import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys, pandas as pd, numpy as np, time
from sim import *
start, end, run_dir = sys.argv[1], sys.argv[2], sys.argv[3]
t0=time.time(); mk = Market(start, end); print('prep', round(time.time()-t0,1),'s', mk.n,'bars')
df = run(mk, area_cands(mk), {})
print(stats(df,'replica'))
nt = pd.read_csv(r'C:\Users\mrwal\Dropbox\Trading\NinjaTrader\ResearchStatistics\%s\Trades.csv'%run_dir, parse_dates=['entry_time','exit_time'])
nt = nt[nt.entry_time <= mk.d.index.max()]
print('NT same period: n',len(nt),'gross',round(nt.currency.sum()))
a = df.set_index('entry_time'); b = nt.set_index('entry_time')
both = a.index.intersection(b.index)
print('matched entries', len(both), 'only replica', len(a.index.difference(b.index)), 'only NT', len(b.index.difference(a.index)))
m = pd.DataFrame({'r_px':a.loc[both,'entry_price'],'n_px':b.loc[both,'entry_price'],'r_exit':a.loc[both,'exit_time'],'n_exit':b.loc[both,'exit_time'],
  'r_pnl':a.loc[both,'pnl'],'n_pnl':b.loc[both,'currency'],'r_why':a.loc[both,'exit_reason'],'n_why':b.loc[both,'exit_reason']})
print('same exit time', (m.r_exit==m.n_exit).sum(), ' pnl diff sum', round((m.r_pnl-m.n_pnl).sum()))
pd.set_option('display.width',250)
print(m[(m.r_exit!=m.n_exit)|((m.r_pnl-m.n_pnl).abs()>1)].head(15))
print('only NT:', list(b.index.difference(a.index))[:12])
print('only rep:', list(a.index.difference(b.index))[:12])
print(m[(m.r_exit!=m.n_exit)|((m.r_pnl-m.n_pnl).abs()>1)][['r_exit','n_exit','r_pnl','n_pnl','r_why']].to_string())
