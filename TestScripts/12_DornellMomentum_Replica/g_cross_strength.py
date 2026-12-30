import sys; sys.path.insert(0, '.')
exec(open('g_cross5m.py').read().split("print('slope over 3")[0].replace("out.append((pd.Timestamp(t1[j]).year, (ex - fill) * PV - COMM))", "out.append((pd.Timestamp(t1[j]).year, (ex - fill) * PV - COMM, k))").replace("columns=['y', 'net']", "columns=['y', 'net', 'k']").replace("    return '%5d trades", "    if ret: return g\n    return '%5d trades").replace("def sim(minslope, nbars=3, lim=0.1, stop=2.0, tgt=3.0, slip=TICK):", "def sim(minslope, nbars=3, lim=0.1, stop=2.0, tgt=3.0, slip=TICK, mask=None, ret=False):").replace("        if minslope is not None and not (sl[k] >= minslope): continue", "        if minslope is not None and not (sl[k] >= minslope): continue\n        if mask is not None and not mask[k]: continue"))
O = b5.Open.values; V = b5.Volume.values.astype(float)
mline, _ = macd_nt(C, 5, 36, 5)
prev = lambda x, s=1: np.roll(x, s)
feat = {
    'histogram jump (hist - previous hist) / ATR': (hist - prev(hist)) / atr,
    'histogram on the cross bar / ATR': hist / atr,
    'MACD line slope / ATR': (mline - prev(mline)) / atr,
    'MACD line level / ATR (negative = below zero)': mline / atr,
    'bar move (close - previous close) / ATR': (C - prev(C)) / atr,
    'bar body (close - open) / ATR': (C - O) / atr,
    'close location in the bar (0 low - 1 high)': np.where(H > L, (C - L) / np.maximum(H - L, 1e-9), 0.5),
    'volume / average of last 20 bars': V / pd.Series(V).rolling(20).mean().shift(1).values,
    'dip before the cross: lowest hist of last 12 bars / ATR': pd.Series(hist).rolling(12).min().values / atr,
    '3-bar move (close - close 3 bars ago) / ATR': (C - prev(C, 3)) / atr,
}
g = sim(0.02, ret=True)
print('base (min slope 0.02):', sim(0.02))
def pf(x):
    w = x[x > 0].sum(); l = -x[x <= 0].sum(); return w / l if l else np.nan
for name, f in feat.items():
    v = f[g.k.values]; q = pd.qcut(v, 5, labels=False, duplicates='drop')
    t = g.assign(q=q, v=v).groupby('q').agg(n=('net', 'size'), net=('net', 'sum'), lo=('v', 'min'), hi=('v', 'max'))
    t['pf'] = g.assign(q=q).groupby('q').net.apply(pf)
    print('\n' + name); print('  quintile  range               trades   net    PF')
    for i, r in t.iterrows(): print('  %d   %7.3f .. %-7.3f  %5d  %6.0f  %.2f' % (i + 1, r.lo, r.hi, r.n, r.net, r.pf))
