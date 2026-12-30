import sys; sys.path.insert(0,'.')
from sim import *
from g_overnight import st
tests = [('15m close only (now)', None), ('every 1m', {'every': 1}), ('every 5m', {'every': 5}),
         ('1m, 2 in a row', {'every': 1, 'confirm': 2}), ('1m, 3 in a row', {'every': 1, 'confirm': 3}),
         ('5m, 2 in a row', {'every': 5, 'confirm': 2}), ('zero cross only, 1m', {'every': 1, 'fade': False}),
         ('zero cross only, 5m', {'every': 5, 'fade': False})]
for w,(a,b) in {'5y':('2021-12-10','2026-12-10'),'26':('2025-12-10','2026-12-10')}.items():
    mk = Market(a,b); c = area_cands(mk)
    for name, ib in tests:
        df = run(mk, c, {'intra': ib}); r = st(df)
        hold = ((df.exit_time-df.entry_time).dt.total_seconds()/60).median()
        print(w, '%-22s'%name, 'n', r['n'], 'net', r['net'], 'pf', r['pf'], 'dd', r['dd'], 'med hold min', round(hold), 'yrs', r['yrs'], 'intra exits', r['exits'].get('HistExitIntra',0), flush=True)
