import os, sys, time, pickle; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import *
from trig import *
_M = {}
def M(w):
    if w not in _M:
        _M[w] = Market(*{'26': ('2025-12-10', '2026-12-10'), '5y': ('2021-12-10', '2026-12-10')}[w])
    return _M[w]
def ev(fn, label, w='26', p=None, show=True):
    mk = M(w); c = fn(mk); df, rej = run(mk, c, p, log_rej=True); s = stats(df, label)
    if show: print(w, s['label'], 'n', s['n'], 'net', s['net'], 'pf', s['pf'], 'win', s.get('win'), 'dd', s['dd'], s.get('years'))
    return s, df
