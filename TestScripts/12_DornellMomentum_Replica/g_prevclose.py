import sys; sys.path.insert(0,'.')
from sim import *
from g_overnight import st
for w,(a,b) in {'5y':('2021-12-10','2026-12-10'),'26':('2025-12-10','2026-12-10')}.items():
    mk = Market(a,b); C=mk.C; O=mk.O; base = area_cands(mk)
    lim = lambda x: float(rt(C[x[1]] - 0.10*mk.atr14[x[1]]))
    V = {'now': base,
         'A: close > previous close': [x for x in base if C[x[1]] > C[x[1]-1]],
         'B1: skip if limit <= previous close': [x for x in base if lim(x) > C[x[1]-1]],
         'B2: limit at least previous close + 1 tick': [x[:3]+((x[3], max(lim(x), C[x[1]-1]+0.25)),)+x[4:] for x in base],
         'C: green signal bar': [x for x in base if C[x[1]] > O[x[1]]]}
    for name, c in V.items():
        df = run(mk, c, {}); r = st(df)
        print(w, '%-44s'%name, 'n', r['n'], 'net', r['net'], 'pf', r['pf'], 'dd', r['dd'], 'yrs', r['yrs'], flush=True)
