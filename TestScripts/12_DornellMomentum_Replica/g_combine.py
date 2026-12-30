import sys; sys.path.insert(0, '.')
exec(open('g_regime_sma.py').read().split("P = lambda")[0])     # 5m replica + masks
import sim
mk = sim.Market('2021-12-10', '2026-12-10'); cands = sim.area_cands(mk)
out = {}
for name, p in (('15m base+dist2.0', {'max_ext': 2.0}), ('15m base+dist2.0+14:00', {'max_ext': 2.0, 'entry_from': 1400})):
    g = sim.run(mk, cands, p); g['net'] = (g.pnl - sim.COMM * g.qty) / 12.0      # per contract
    out[name] = g
g5 = run(ret=True, pct=20, n=3, thr=0.5, stop=0, scope='hours', minslope=None, mask=above & (slope(5) >= 0)); g5['t'] = pd.to_datetime(g5.t)
days = pd.bdate_range('2021-12-13', '2026-10-27')
d5 = g5.groupby(g5.t.dt.normalize()).net.sum().reindex(days, fill_value=0)
def dd(x): eq = x.cumsum(); return (eq - np.maximum.accumulate(np.maximum(eq, 0))).min()
def line(name, x):
    m = x.resample('ME').sum(); yrs = x.groupby(x.index.year).sum().round(0).astype(int).tolist()
    return '%-34s net $%6.0f  DD $%6.0f  daily Sharpe(ann.) %.2f  losing months %2d/%d  yrs %s' % (name, x.sum(), dd(x), x.mean() / x.std() * np.sqrt(252), (m < 0).sum(), len(m), yrs)
print('per 1 contract each, after commission; 2021-12..2026-10\n')
for name, g in out.items():
    d15 = g.groupby(g.entry_time.dt.normalize()).net.sum().reindex(days, fill_value=0)
    both = (d15 != 0) & (d5 != 0)
    ins = sum(((g.entry_time <= t) & (g.exit_time > t)).any() for t in g5.t)
    print('==', name, '| trades 15m %d, 5m %d' % (len(g), len(g5)))
    print('daily P&L correlation (all days): %.2f | on days both trade: %.2f | monthly: %.2f' % (d15.corr(d5), d15[both].corr(d5[both]), d15.resample('ME').sum().corr(d5.resample('ME').sum())))
    print('days with a 15m trade: %d, with a 5m trade: %d, both: %d | 5m entries while a 15m trade is open: %d%%' % ((d15 != 0).sum(), (d5 != 0).sum(), both.sum(), 100 * ins / len(g5)))
    print(line('15m alone', d15)); print(line('5m alone', d5)); print(line('15m + 5m (1 contract each)', d15 + d5))
    s15 = d15[d15 != 0]; print('5m on the days the 15m loses: $%.0f, on the days the 15m wins: $%.0f\n' % (d5[d15 < 0].sum(), d5[d15 > 0].sum()))
