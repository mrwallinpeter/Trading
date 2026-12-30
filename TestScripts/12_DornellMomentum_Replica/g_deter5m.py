import sys; sys.path.insert(0, '.')
exec(open('g_regime_sma.py').read().split("P = lambda")[0])
M = above & (slope(5) >= 0)
B = dict(pct=20, n=3, thr=0.5, stop=0, scope='hours', minslope=None)
V5 = b5.Volume.values.astype(float)
sma5 = sma_nt(C, 20)
sl5 = np.full(len(C), np.nan); sl5[3:] = (sma5[3:] - sma5[:-3]) / 3 / atr[3:]
vol30 = pd.Series(V5).rolling(6).sum().values
hh = pd.Series(hhmm)
rv_base = pd.Series(vol30).groupby(hh).transform(lambda x: x.shift(1).rolling(20, min_periods=10).mean()).values
rvol = vol30 / rv_base
sub = np.where(inh(1300))[0]
def past_mean(x):
    out = np.full(len(C), np.nan)
    p = np.searchsorted(sub, np.arange(len(up)), 'left') - 1
    for i in range(len(up)):
        if p[i] >= 2: out[up[i]] = np.nanmean(x[up[sub[p[i] - 2:p[i] + 1]]])
    return out
F = {
    '5m SMA slope now - avg at last 3 crosses (ATR/bar)': sl5 - past_mean(sl5),
    '5m SMA slope now (ATR/bar)': sl5,
    'volume 30 min now / avg at last 3 crosses': vol30 / past_mean(vol30),
    'relative volume now / avg at last 3 crosses': rvol / past_mean(rvol),
    'relative volume now (vs same time, 20 days)': rvol,
    'ATR now / avg at last 3 crosses': atr / past_mean(atr),
}
g = run(ret=True, mask=M, **B); g['t'] = pd.to_datetime(g.t)
kk = np.searchsorted(T, g.t.values.astype('datetime64[ns]').astype(np.int64), 'left') - 1
print('template: %d trades, net $%.0f' % (len(g), g.net.sum()))
for name, x in F.items():
    v = x[kk]; q = pd.qcut(v, 5, labels=False, duplicates='drop')
    rows = []
    for b in range(5):
        s = g.net[q == b]; w = s[s > 0].sum(); l = -s[s <= 0].sum()
        rows.append('%s..%s: $%5.0f PF %.2f' % (('%.2f' % np.nanmin(v[q == b])), ('%.2f' % np.nanmax(v[q == b])), s.sum(), w / l if l else 0))
    print('\n' + name); print('   ' + '\n   '.join(rows))

print('\n== as filters (template + filter), per contract after commission')
P = lambda name, m: print('%-48s' % name, run(mask=M & m, **B), flush=True)
P('template', np.ones(len(C), bool))
x = F['5m SMA slope now (ATR/bar)']
for th in (-0.15, -0.09, -0.05): P('5m SMA slope >= %.2f ATR/bar' % th, ~(x < th))
x = F['5m SMA slope now - avg at last 3 crosses (ATR/bar)']
for th in (-0.2, -0.12): P('slope not %.2f worse than at last 3' % -th, ~(x < th))
x = F['ATR now / avg at last 3 crosses']
for th in (1.25, 1.5, 2.0): P('ATR <= %.2f x avg at last 3' % th, ~(x > th))
for th in (0.5, 0.7): P('ATR >= %.2f x avg at last 3 (no fading)' % th, ~(x < th))
x = F['relative volume now (vs same time, 20 days)']
for th in (1.2, 1.5): P('relative volume <= %.1f' % th, ~(x > th))
x = F['volume 30 min now / avg at last 3 crosses']
for th in (0.3, 0.5): P('volume >= %.1f x avg at last 3 (no drop)' % th, ~(x < th))
