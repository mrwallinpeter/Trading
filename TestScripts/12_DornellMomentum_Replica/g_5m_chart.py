"""Test 2: the same strategy on a 5m chart (time-matched settings) vs the 15m reference."""
import sys; sys.path.insert(0, '.')
from m5 import *

A, B = '2021-12-10', '2026-12-10'
BASE = {'max_ext': 2.0}
mk15 = Market(A, B); ref = stats(run(mk15, area_cands(mk15), BASE))
print('15m reference (Dornell_Baseline + max distance 2.0):', ref, flush=True)

rows = []
def go(label, mk, start, p):
    st, mid = mk.area_momentum(start, 20.0)
    idx = np.where(st > 0)[0]
    c = [(mk.T[i], i, int(mid[i]), mk.C[i], 1) for i in idx]
    r = stats(run(mk, c, dict(BASE, **p)), ref)
    rows.append((label, r)); print('%-60s' % label, r, flush=True)

# (a) time-matched: MACD 15/108/15 on 5m (~ the 15m MACD), area x3 bars, half-life x3, slope over 9 bars
mkA = market5(A, B, macd=(15, 108, 15), halflife=12.0)
pA = {'pb_bars': 6, 'slopebars': 9, 'slope': -40 / 3}
for start in (80, 100, 120, 140, 160):
    go('5m, MACD 15/108/15, half-life 12, start %d' % start, mkA, start, pA)
go('5m, MACD 15/108/15, start 120, no slope exit', mkA, 120, dict(pA, slope=None))
# (b) native 5m MACD 5/36/5 (fast signal), same 15m/1h filters and exits structure
mkB = market5(A, B, macd=(5, 36, 5), halflife=4.0)
pB = {'pb_bars': 6, 'slopebars': 3, 'slope': -40}
for start in (30, 40, 60, 80):
    go('5m, MACD 5/36/5, half-life 4, start %d' % start, mkB, start, pB)
for start in (40, 60):
    go('5m, MACD 5/36/5, start %d, pullback valid 2 bars' % start, mkB, start, dict(pB, pb_bars=2))
pd.to_pickle(rows, 'g5m_chart.pkl')
