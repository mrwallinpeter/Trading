"""Alternative momentum-start triggers. Each returns time-ordered candidates
(t_dec ns, last closed chart index i, momentum id, ref price) for longs."""
import numpy as np, pandas as pd
from sim import Market, rt


def sub_bars(mk, p):
    """p-minute bars (p divides 15), session aligned; arrays of close time, close, high, low."""
    if getattr(mk, '_sb', None) is None:
        mk._sb = {}
    if p in mk._sb:
        return mk._sb[p]
    d = mk.d
    m = d.m.values
    e = (np.ceil(m / p) * p).astype(int)
    key = d.sess.values.astype('datetime64[ns]').astype(np.int64) + e.astype(np.int64) * 60_000_000_000
    # convert key (Chicago session anchor + minutes) to local close stamps: use 1m stamp + (e-m) min
    loc = mk.t1 + (e - m).astype(np.int64) * 60_000_000_000
    g = pd.DataFrame({'k': key, 't': loc, 'c': mk.c1, 'h': mk.h1, 'l': mk.l1, 'v': mk.v1}).groupby('k', sort=True)
    a = g.agg(t=('t', 'last'), c=('c', 'last'), h=('h', 'max'), l=('l', 'min'), v=('v', 'sum'))
    out = (a.t.values, a.c.values, a.h.values, a.l.values, a.v.values)
    mk._sb[p] = out
    return out


def cross_ids(mk):
    """Per chart bar: id of the current up-stretch of the main histogram (hist > 0), else -1."""
    h = mk.hist
    up = h > 0
    start = up & (mk.age == 0)
    cid = np.cumsum(start)
    return np.where(up, cid, -1)


def end_state(mk, endhist=20.0):
    """Per chart bar: momentum of the current up-stretch already ended by EndHist (hist <= endhist% of max)."""
    ended = np.zeros(mk.n, bool)
    over = False
    for i in range(mk.n):
        if mk.age[i] == 0:
            over = False
        if mk.hist[i] > 0 and abs(mk.hist[i]) <= mk.hmax[i] * endhist / 100 and mk.age[i] > 0:
            over = True
        ended[i] = over
    return ended


def chart_trigger(mk, cond, persist=True, endhist=20.0, need_up=True):
    """Momentum start at chart closes where cond[i] is True, within an up-stretch of the main MACD
    histogram (need_up) that has not faded; one entry per stretch. persist: later bars of the stretch
    stay eligible (entry when flat), like the area start."""
    cid = cross_ids(mk) if need_up else np.arange(mk.n)
    ended = end_state(mk, endhist) if need_up else np.zeros(mk.n, bool)
    started = {}
    out = []
    for i in range(mk.n):
        c = cid[i]
        if c < 0 or ended[i]:
            continue
        if c not in started:
            if cond[i]:
                started[c] = i
            else:
                continue
        elif not persist and started[c] != i:
            continue
        out.append((mk.T[i], i, int(c), mk.C[i]))
    return out


def roc_after_cross(mk, p=3, n=3, thr=0.5, unit='atr', window=4, since_cross=False, endhist=20.0, persist=True):
    """User idea: after the 15m MACD histogram crosses up, at each p-min close within `window` chart
    bars of the cross, ROC over the last n p-min bars (or since the cross close) >= thr
    (thr in ATR14 units or %) starts the momentum. Entry decided at that p-min close."""
    t3, c3, _, _, _ = sub_bars(mk, p)
    cid = cross_ids(mk)
    ended = end_state(mk, endhist)
    T = mk.T
    # last closed chart bar for each p-min close
    ich = np.searchsorted(T, t3, 'right') - 1
    out = []
    started = {}
    for k in range(n, len(t3)):
        i = ich[k]
        if i < 41:
            continue
        c = cid[i]
        if c < 0 or ended[i]:
            continue
        age = mk.age[i]
        if c not in started:
            if window and age >= window:
                continue
            if since_cross:
                ci = i - age            # the cross bar
                base = mk.C[ci]
            else:
                base = c3[k - n]
            mv = c3[k] - base
            val = mv / mk.atr14[i] if unit == 'atr' else mv / c3[k] * 100
            if val >= thr:
                started[c] = k
            else:
                continue
        elif not persist:
            continue
        out.append((t3[k], i, int(c), c3[k]))
    return out


def roc_any(mk, p=3, n=5, thr=0.8, unit='atr', need_up=False, maxper=None):
    """ROC over the last n p-min bars >= thr, at p-min closes, no MACD needed (need_up=False) or
    inside an up-stretch. A new momentum each time ROC crosses above thr."""
    t3, c3, _, _, _ = sub_bars(mk, p)
    T = mk.T
    ich = np.searchsorted(T, t3, 'right') - 1
    cid = cross_ids(mk)
    out = []
    prev = False; mid = 0
    for k in range(n, len(t3)):
        i = ich[k]
        if i < 41:
            continue
        mv = c3[k] - c3[k - n]
        val = mv / mk.atr14[i] if unit == 'atr' else mv / c3[k] * 100
        on = val >= thr and (not need_up or cid[i] >= 0)
        if on and not prev:
            mid += 1
            out.append((t3[k], i, mid + 10_000_000, c3[k]))
        prev = on
    return out
