import sys; sys.path.insert(0, '.')
exec(open('g_past15b.py').read().split("ref = trades(None)")[0])
def regime5s(n, side):
    cc = np.searchsorted(tc, T15, side); cs = np.concatenate([[0], np.cumsum(v5)])
    return np.where(cc >= n, (cs[np.minimum(cc, len(v5))] - cs[np.maximum(cc - n, 0)]) / n, np.nan)
for base in ({'max_ext': 2.0}, {'max_ext': 2.0, 'entry_from': 1400}):
    BASE.clear(); BASE.update(base); print('==', base)
    ref = trades(None); show('reference 12', [(ref, 1)])
    for side in ('right', 'left'):
        for n, thr in ((3, -0.25), (5, 0.0)):
            good = ~(regime5s(n, side) < thr); gg, gb = trades(good), trades(~good)
            show('  %s: last %d >= %.2f, good 24 / bad 6' % ('same-time cross counted' if side == 'right' else 'same-time cross NOT counted', n, thr), [(gg, 2), (gb, 0.5)])
