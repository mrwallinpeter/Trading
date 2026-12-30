"""Test 1: 15m signal + filters as now; the entry is timed on 5m bars after the signal."""
import sys; sys.path.insert(0, '.')
from m5 import *

A, B = '2021-12-10', '2026-12-10'
BASE = dict(DEF, max_ext=2.0)
mk = Market(A, B); cands = area_cands(mk)
b5 = bars5(mk); T5, O5, H5, L5, C5, h5, e9 = b5['T'], b5['O'], b5['H'], b5['L'], b5['C'], b5['hist'], b5['e9']
ref = stats(run(mk, cands, BASE))
print('reference: 15m limit 0.10 ATR, 2 bars:', ref, flush=True)
NS = 60_000_000_000


def trigger(kind, i, W, lim):
    """First 5m bar index (closing after the 15m signal at T[i]) where the trigger fires, or None."""
    k0 = np.searchsorted(T5, mk.T[i], 'right')        # first 5m bar closing after the signal
    dipped = False; low = np.inf
    for k in range(k0, min(k0 + W, len(T5))):
        low = min(low, L5[k])
        if kind == 'delay':
            return k
        if kind == 'dip_resume':                     # a lower close first, then a close above the prior 5m high
            if C5[k] < C5[k - 1]: dipped = True
            elif dipped and C5[k] > H5[k - 1]: return k
        elif kind == 'hist_turn':                    # 5m histogram falls, then turns up again
            if h5[k] < h5[k - 1]: dipped = True
            elif dipped and h5[k] > h5[k - 1]: return k
        elif kind == 'ema9_reclaim':                 # low under the 5m EMA(9), then a close above it
            if L5[k] < e9[k]: dipped = True
            if dipped and C5[k] > e9[k] and C5[k] > O5[k]: return k
        elif kind == 'limit_touch_resume':           # price reaches the usual limit, then a 5m close up
            if L5[k] <= lim: dipped = True
            if dipped and C5[k] > O5[k] and C5[k] > lim: return k
    return None


def run5(kind, W, stop_mode=None, extra=None):
    p = dict(BASE, pullback=0.0, pb_bars=4, **(extra or {}))
    trades = []; entered = set(); free = -1
    for c in cands:
        t_dec, i, mid, ref_px, d = c
        if mid in entered or t_dec < free:
            continue
        entered.add(mid)
        hh = pd.Timestamp(t_dec)
        if filters(mk, i, hh.hour * 100 + hh.minute, mk.nyhhmm[i], p, 1) or i < 14:
            continue
        lim = float(rt(mk.C[i] - 0.10 * mk.atr14[i]))
        k = trigger(kind, i, W, lim)
        if k is None:
            continue
        q = p
        if stop_mode:
            k0 = np.searchsorted(T5, mk.T[i], 'right')
            sw = L5[k0 - 1:k + 1].min() - TICK          # lowest 5m low from the signal bar's last 5m to the trigger
            pct = (C5[k] - sw) / C5[k] * 100
            lo, hi = stop_mode
            q = dict(p, stop=float(np.clip(pct, lo, hi)))
        tr, tfree = sim_trade(mk, T5[k], i, ref_px, q, 1)
        free = tfree
        if tr is not None:
            trades.append(tr)
    df = pd.DataFrame(trades)
    for col in ('entry_time', 'exit_time'):
        if len(df): df[col] = pd.to_datetime(df[col])
    return df


rows = []
def go(label, df):
    r = stats(df, ref); rows.append((label, r)); print('%-58s' % label, r, flush=True)

for W in (3, 6, 9):
    go('delay: market at the first 5m close (W%d)' % W, run5('delay', W)) if W == 3 else None
    for kind in ('dip_resume', 'hist_turn', 'ema9_reclaim', 'limit_touch_resume'):
        go('%s within %d 5m bars' % (kind, W), run5(kind, W))
for kind in ('dip_resume', 'hist_turn', 'ema9_reclaim', 'limit_touch_resume'):
    for sm in ((0.15, 0.4), (0.2, 0.4), (0.25, 0.5)):
        go('%s W6 + swing stop clipped %.2f-%.2f%%' % (kind, sm[0], sm[1]), run5(kind, 6, sm))
# limit at a 5m level instead of 0.10 ATR from the 15m close
def run_lim(f, bars_valid=2):
    out = []
    for c in cands:
        i = c[1]; k0 = np.searchsorted(T5, mk.T[i], 'right')
        out.append((c[0], i, c[2], (mk.C[i], min(mk.C[i], f(i, k0))), c[4]))
    return run(mk, out, dict(BASE, pb_bars=bars_valid))
go('limit at the low of the last 5m bar of the signal', run_lim(lambda i, k0: L5[k0 - 1]))
go('limit at the 5m EMA(9)', run_lim(lambda i, k0: e9[k0 - 1]))
go('limit at the midpoint of the last 5m bar', run_lim(lambda i, k0: (H5[k0 - 1] + L5[k0 - 1]) / 2))
pd.to_pickle(rows, 'g5m_entry.pkl')
