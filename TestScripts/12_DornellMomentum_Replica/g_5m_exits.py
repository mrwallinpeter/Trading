import sys; sys.path.insert(0, '.')
from m5 import *
import itertools
A, B = '2021-12-10', '2026-12-10'
mk = market5_native(A, B)
cache = {}
def cands_for(start):
    if start not in cache:
        st, mid = mk.area_momentum(start, 20.0); idx = np.where(st > 0)[0]
        cache[start] = [(mk.T[i], i, int(mid[i]), mk.C[i], 1) for i in idx]
    return cache[start]
def P(sc, **kw):
    p = dict(q=(5, 5), p1=0.10 * sc, p2=0.25 * sc, stop=0.4 * sc, min_natr=0.1 * 0.545, pullback=0.10, pb_bars=2, max_ext=2.0)
    p.update(kw); return p
rows = []
for start, sc in ((80, 0.35), (40, 0.545)):
    print('\n== start %d, sizes x%.3f' % (start, sc), flush=True)
    grid = []
    for he in (10, 20, 30, 40, 50):
        for slope in (-40, None):
            for hand in (True, False):
                grid.append(('HistExit %d%%, slope %s, hand-over %s' % (he, 'on' if slope else 'off', 'on' if hand else 'off'),
                             P(sc, histexit=he, slope=slope, **({} if hand else {'peak': 1e9}))))
    grid.append(('HistExit off, slope off, hand-over off (stop/partials/session only)', P(sc, histexit=0, slope=None, peak=1e9)))
    for tgt in (0.5, 1.0, 1.5, 2.0):
        for stp in (0.5, 1.0):
            grid.append(('fixed target %.2f / stop %.2f x scale, all 12, no MACD exits' % (tgt, stp),
                         P(sc, q=(12, 0), p1=0.25 * sc * tgt, stop=0.4 * sc * stp, histexit=0, slope=None, peak=1e9)))
    grid.append(('no partials (all 12 on MACD exits + stop)', P(sc, q=(0, 0))))
    for label, p in grid:
        r = stats(run(mk, cands_for(start), p))
        rows.append(dict(start=start, label=label, **{k: r[k] for k in ('n', 'net', 'pf', 'dd', 'avg')}, yrs=r['yrs']))
    g = pd.DataFrame([x for x in rows if x['start'] == start]).sort_values('net', ascending=False)
    pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 80)
    print(g.drop(columns='start').head(12).to_string(index=False)); print('... worst:', g.net.min(), ' share positive: %d of %d' % ((g.net > 0).sum(), len(g)))
pd.DataFrame(rows).to_csv('g5m_exits.csv', index=False)
