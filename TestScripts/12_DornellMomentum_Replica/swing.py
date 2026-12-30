import sys; sys.path.insert(0,'.')
from sim import *
import itertools
mk = Market('2021-12-10','2026-12-10')
n = mk.n; O,H,L,C = mk.O,mk.H,mk.L,mk.C
sess = mk.b15.sess.values; last = np.append(sess[1:] != sess[:-1], True)
atr1h = mk.stopatr1; slip = TICK
st_, mid_ = mk.area_momentum()
def masks(d):
    stk = mk.stacked if d > 0 else mk.stacked_dn
    prev = np.roll(stk, 1); prev[0] = False
    onset = stk & ~prev
    pm = np.roll(mid_, 1); pm[0] = -1
    area = stk & (st_ == d) & (mid_ != pm)
    above = d * (C - mk.s15) > 0; pa = np.roll(above, 1); pa[0] = True
    pull = stk & above & ~pa
    return {'onset': onset, 'area': area, 'pullback': pull}
def run15(mask, d, exit_kind, k, overnight, hours, init_k=2.0, q=12):
    tr = []; i = 30
    while i < n - 1:
        if not (mask[i] and (not hours or 1300 <= mk.hhmm[i] < 2100) and atr1h[i] > 0):
            i += 1; continue
        j = i + 1; e = O[j] + d * slip; stop = e - d * init_k * atr1h[i]; best = e; ex = None
        while j < n:
            if d * (O[j] - stop) <= 0: ex = (O[j] - d * slip, 'stop'); break
            if (L[j] <= stop) if d > 0 else (H[j] >= stop): ex = (stop - d * slip, 'stop'); break
            if not overnight and last[j]: ex = (C[j] - d * slip, 'session'); break
            # signals at the close of j, done at the next open
            sig = None
            if exit_kind == 'align' and d * (mk.s15[j] - mk.s1h[j]) < 0: sig = 'align'
            if exit_kind == '4h' and d * (C[j] - mk.s4h[j]) < 0: sig = '4h'
            if sig:
                if j + 1 < n: ex = (O[j + 1] - d * slip, sig); j += 1
                else: ex = (C[j], sig)
                break
            if exit_kind == 'trail' and atr1h[j] > 0:
                best = max(best, C[j]) if d > 0 else min(best, C[j])
                ns = best - d * k * atr1h[j]
                if d * (ns - stop) > 0: stop = ns
            j += 1
        if ex is None: ex = (C[-1], 'end'); j = n - 1
        tr.append(dict(t=pd.Timestamp(mk.T[i]), pnl=d * (ex[0] - e) * PV * q - COMM * q, why=ex[1], hours=(mk.T[min(j, n-1)] - mk.T[i]) / 3.6e12))
        i = j + 1
    return pd.DataFrame(tr)
def st(df):
    if not len(df): return dict(n=0, net=0, pf=0, dd=0)
    p = df.pnl.values; w = p[p > 0].sum(); l = -p[p <= 0].sum()
    eq = np.cumsum(p); dd = (eq - np.maximum.accumulate(np.maximum(eq, 0))).min()
    y = (df.groupby(df.t.dt.year).pnl.sum() / 1000).round(1)
    return dict(n=len(df), net=round(p.sum()), pf=round(w / l, 2) if l else np.inf, dd=round(dd), hold_h=round(df.hours.median(), 1), yrs=[float(y.get(k, 0)) for k in range(2022, 2027)])
rows = []
for d in (1, -1):
    M = masks(d)
    for (en, mask), (ek, k), ov, hr in itertools.product(M.items(), [('align', 0), ('4h', 0), ('trail', 2.0), ('trail', 3.0)], [False, True], [True, False]):
        s = st(run15(mask, d, ek, k, ov, hr))
        rows.append(dict(dir='long' if d > 0 else 'short', entry=en, exit=ek + ('%.0f' % k if k else ''), overnight=ov, hours13_21=hr, **s))
R = pd.DataFrame(rows); R.to_pickle('swing.pkl'); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
for dname in ('long', 'short'):
    print(R[R.dir == dname].sort_values('net', ascending=False).head(12).to_string()); print()
print('share of variants with net > 0:', R.groupby('dir').apply(lambda g: f"{(g.net>0).sum()}/{len(g)}", include_groups=False).to_dict())
