import sys; sys.path.insert(0, '.')
exec(open('g_cross_strength.py').read().split("g = sim(0.02, ret=True)")[0])
body = feat['bar body (close - open) / ATR']; cloc = feat['close location in the bar (0 low - 1 high)']
hcr = feat['histogram on the cross bar / ATR']; msl = feat['MACD line slope / ATR']; jump = feat['histogram jump (hist - previous hist) / ATR']
nz = lambda x: np.nan_to_num(x, nan=-9)
tests = [('none (min slope 0.02)', None)]
for b in (0.3, 0.4, 0.5, 0.6, 0.8): tests.append(('bar body >= %.1f ATR' % b, nz(body) >= b))
for c in (0.5, 0.6, 0.7): tests.append(('close in top %d%% of bar' % (100 - 100 * c), nz(cloc) >= c))
for h in (0.03, 0.05, 0.08): tests.append(('histogram on cross bar >= %.2f ATR' % h, nz(hcr) >= h))
for m in (0.12, 0.18, 0.25): tests.append(('MACD line slope >= %.2f ATR' % m, nz(msl) >= m))
for b, c in ((0.4, 0.6), (0.5, 0.6), (0.5, 0.7), (0.6, 0.7)): tests.append(('body >= %.1f ATR AND close in top %d%%' % (b, 100 - 100 * c), (nz(body) >= b) & (nz(cloc) >= c)))
for ms in (0.01, 0.015, 0.03):
    tests.append(('[min slope %.3f] body >= 0.5 AND close top 40%%' % ms, ('slope', ms, (nz(body) >= 0.5) & (nz(cloc) >= 0.6))))
for name, m in tests:
    if isinstance(m, tuple): print('%-50s' % name, sim(m[1], mask=m[2]), flush=True)
    else: print('%-50s' % name, sim(0.02, mask=m), flush=True)
