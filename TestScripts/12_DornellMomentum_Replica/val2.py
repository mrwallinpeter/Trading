import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import *
start, end, run_dir, L, S = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]=='1', sys.argv[5]=='1'
mk = Market(start, end); df = run(mk, area_cands(mk, longs=L, shorts=S), {})
nt = pd.read_csv(r'C:\Users\mrwal\Dropbox\Trading\NinjaTrader\ResearchStatistics\%s\Trades.csv'%run_dir, parse_dates=['entry_time','exit_time'])
nt = nt[nt.entry_time <= mk.d.index.max()]
for d in (1,-1):
    a=df[df.direction==d]; b=nt[nt.direction==d]
    if not len(b): continue
    both=set(a.entry_time)&set(b.entry_time)
    m=a.merge(b,on='entry_time')
    print('dir',d,'rep n',len(a),'gross',round(a.pnl.sum()),'| NT n',len(b),'gross',round(b.currency.sum()),'| matched',len(both),'same exit',(m.exit_time_x==m.exit_time_y).sum(),'pnl diff',round((m.pnl-m.currency).sum()))
    print('   only NT', sorted(set(b.entry_time)-set(a.entry_time))[:6]); print('   only rep', sorted(set(a.entry_time)-set(b.entry_time))[:6])
