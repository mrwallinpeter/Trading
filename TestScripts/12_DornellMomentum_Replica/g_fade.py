import sys; sys.path.insert(0,'.')
from sim import *
from g_overnight import st
for w,(a,b) in {'5y':('2021-12-10','2026-12-10'),'26':('2025-12-10','2026-12-10')}.items():
    mk = Market(a,b); md = mk.mline - mk.avg
    for hl in (3, 4, 5, 6, 8, 0):
        mk.hist, mk.area, mk.hmax, mk.age = area_series(md, mk.unit, 41, halflife=float(hl))
        r = st(run(mk, area_cands(mk), {}))
        print(w, 'fade', hl, 'n', r['n'], 'net', r['net'], 'pf', r['pf'], 'dd', r['dd'], 'yrs', r['yrs'], flush=True)
