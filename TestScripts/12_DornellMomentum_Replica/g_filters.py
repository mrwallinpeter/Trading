import sys; sys.path.insert(0, '.')
from sim import *
import pandas as pd

mk = Market('2021-12-10', '2026-12-10'); cands = area_cands(mk)
n = mk.n; T = mk.T; C, H, L, O = mk.C, mk.H, mk.L, mk.O
BASE = {'max_ext': 2.0}
YRS = range(2022, 2027)
ci = np.array([c[1] for c in cands])          # candidate chart bars


def st(g):
    if len(g) == 0:
        return dict(n=0, net=0.0, pf=0.0, dd=0.0, yrs=[0.0] * 5)
    pnl = g.pnl.values - COMM * g.qty.values; w = pnl[pnl > 0].sum(); l = -pnl[pnl <= 0].sum()
    eq = np.cumsum(pnl); dd = (eq - np.maximum.accumulate(np.maximum(eq, 0))).min()
    y = g.assign(n=pnl).groupby(g.entry_time.dt.year).n.sum() / 1000
    return dict(n=len(g), net=pnl.sum() / 1000, pf=w / l, dd=dd / 1000, yrs=[float(y.get(k, 0)) for k in YRS])


rows = []
ref = st(run(mk, cands, BASE))


def test(cat, name, p=None, mask=None, cs=None):
    q = dict(BASE, **(p or {}))
    if mask is not None:
        q['mask'] = mask
    r = st(run(mk, cs or cands, q))
    better = sum(a > b + 0.05 for a, b in zip(r['yrs'], ref['yrs']))
    rows.append(dict(cat=cat, name=name, n=r['n'], net=round(r['net'], 1), pf=round(r['pf'], 2), dd=round(r['dd'], 1),
                     yrs_better=better, worst_year_delta=round(min(a - b for a, b in zip(r['yrs'], ref['yrs'])), 1),
                     **{'y%d' % (k % 100): round(v, 1) for k, v in zip(YRS, r['yrs'])}))


def at_cands_quantiles(x, qs):
    v = x[ci]; v = v[np.isfinite(v)]
    return [float(np.quantile(v, q)) for q in qs]


test('ref', 'Dornell_Baseline + max distance 2.0')

# ---------------------------------------------------------------- building blocks
sess = mk.b15.sess.values
natr = {k: atr_nt(H, L, C, k) / C * 100 for k in (4, 8, 14, 20, 50)}
atr920 = mk.atr920
dfb = pd.DataFrame({'sess': sess, 'H': H, 'L': L})
hi_sf = dfb.groupby('sess').H.cummax().values; lo_sf = dfb.groupby('sess').L.cummin().values
day_rng = dfb.groupby('sess').agg(h=('H', 'max'), l=('L', 'min')); day_rng = (day_rng.h - day_rng.l)
avg_rng = day_rng.rolling(20).mean().shift(1)
avg_rng_b = avg_rng.reindex(sess).values
rng_so_far = (hi_sf - lo_sf) / avg_rng_b                 # today's range so far / avg daily range
pos_in_day = np.where(hi_sf > lo_sf, (C - lo_sf) / np.maximum(hi_sf - lo_sf, 1e-9), 0.5)
# session VWAP from 1m bars, sampled at chart closes
d = mk.d
tp = (d.High + d.Low + d.Close) / 3
pv = (tp * d.Volume).groupby(d.sess).cumsum(); vv = d.Volume.groupby(d.sess).cumsum()
vwap1 = (pv / vv.replace(0, np.nan))
vwap = vwap1.reindex(mk.b15.index).values
# higher timeframes
b60 = bars(d, 60)
T60 = b60.index.values.astype('datetime64[ns]').astype(np.int64)
i60 = np.searchsorted(T60, T, 'right') - 1
def g60(a, back=0):
    j = i60 - back
    return np.where(j >= 0, a[np.maximum(j, 0)], np.nan)
atr1h = g60(atr_nt(b60.High.values, b60.Low.values, b60.Close.values, 14))
e15 = ema(C, 20); e1h = g60(ema(b60.Close.values, 20)); e1h_prev = g60(ema(b60.Close.values, 20), 1)
s15, s1h, s4h = mk.s15, mk.s1h, mk.s4h
natr8_pct = np.full(n, np.nan)          # percentile of NATR(8) within the last ~20 days of chart bars
w = 20 * 92
for i in np.unique(ci):
    if i >= w:
        x = natr[8][i - w:i + 1]; natr8_pct[i] = (x <= x[-1]).mean()
ny = mk.nyhhmm; loc = mk.hhmm
dow = pd.DatetimeIndex(mk.b15.index).dayofweek.values
nan0 = lambda x, v: np.where(np.isfinite(x), x, v)

# ---------------------------------------------------------------- 1. volatility (NATR) filter
cat = 'NATR'
test(cat, 'no NATR filter', {'min_natr': 0})
for th in (0.08, 0.09, 0.11, 0.12):
    test(cat, 'NATR(8) >= %.2f (now 0.10)' % th, {'min_natr': th})
share = np.mean(natr[8][ci] < 0.1)          # what the current filter removes among candidates
for k in (4, 14, 20, 50):
    for qq in (share * 0.7, share, share * 1.3):
        th = at_cands_quantiles(natr[k], [qq])[0]
        test(cat, 'NATR(%d) >= %.3f (removes %.0f%% of signals)' % (k, th, 100 * qq), {'min_natr': 0}, nan0(natr[k], 0) >= th)
rel = atr_nt(H, L, C, 8) / atr920
for qq in (0.05, 0.1, 0.15, 0.2, 0.3):
    th = at_cands_quantiles(rel, [qq])[0]
    test(cat, 'ATR(8)/ATR(920) >= %.2f instead (bottom %d%% out)' % (th, 100 * qq), {'min_natr': 0}, nan0(rel, 0) >= th)
    test(cat, 'NATR now AND ATR(8)/ATR(920) >= %.2f' % th, {}, nan0(rel, 0) >= th)
for th in (0.1, 0.2, 0.3, 0.4):
    test(cat, 'NATR(8) percentile of last 20 days >= %.1f instead' % th, {'min_natr': 0}, nan0(natr8_pct, 1) >= th)
    test(cat, 'NATR now AND 20-day percentile >= %.1f' % th, {}, nan0(natr8_pct, 1) >= th)
for qq in (0.05, 0.1, 0.2, 0.3):
    th = at_cands_quantiles(rng_so_far, [qq])[0]
    test(cat, "today's range so far / 20-day avg >= %.2f instead" % th, {'min_natr': 0}, nan0(rng_so_far, 9) >= th)
    test(cat, "NATR now AND today's range so far / avg >= %.2f" % th, {}, nan0(rng_so_far, 9) >= th)
n1h = atr1h / C * 100
for qq in (share * 0.7, share, share * 1.3):
    th = at_cands_quantiles(n1h, [qq])[0]
    test(cat, '1h NATR(14) >= %.3f instead' % th, {'min_natr': 0}, nan0(n1h, 0) >= th)
for qq in (0.9, 0.95, 0.98):
    th = at_cands_quantiles(natr[8], [qq])[0]
    test(cat, 'NATR now AND NATR(8) <= %.3f (top %d%% out)' % (th, 100 - 100 * qq), {}, nan0(natr[8], 0) <= th)

# ---------------------------------------------------------------- 2. time filters
cat = 'time'
test(cat, 'no entry hours (only the no-entry window)', {'entry_from': 0, 'entry_to': 2400})
test(cat, 'no no-entry window', {'noentry': None})
for f in (1230, 1300, 1330, 1400, 1430):
    for t in (2000, 2030, 2100, 2130, 2200):
        if (f, t) != (1300, 2100):
            test(cat, 'local %04d-%04d' % (f, t), {'entry_from': f, 'entry_to': t})
for f in (700, 730, 800, 830, 900, 930):
    for t in (1400, 1430, 1500, 1530, 1600):
        test(cat, 'New York %04d-%04d instead of local' % (f, t), {'entry_from': 0, 'entry_to': 2400}, (ny >= f) & (ny < t))
for a, b in ((930, 945), (1200, 1300), (1130, 1330), (1400, 1430), (1500, 1530), (1330, 1400), (1100, 1130)):
    test(cat, 'also no entries %04d-%04d New York' % (a, b), {}, ~((ny >= a) & (ny < b)))
for k, nm in enumerate(['Mon', 'Tue', 'Wed', 'Thu', 'Fri']):
    test(cat, 'no entries on %s' % nm, {}, dow != k)

# ---------------------------------------------------------------- 3. SMA filter / distance
cat = 'SMA'
rising1h = nan0(s1h, 0) > nan0(mk.s1h_prev, 1e18)
test(cat, 'EMA 15m(20) > EMA 1h(20) | EMA 1h rising, instead of SMAs', {'sma': False}, (nan0(e15, -1) > nan0(e1h, 1e18)) | (nan0(e1h, 0) > nan0(e1h_prev, 1e18)))
test(cat, 'close > VWAP | 1h SMA rising, instead of 15m>1h', {'sma': False}, (nan0(C - vwap, -1) > 0) | rising1h)
test(cat, 'now AND close > session VWAP', {}, nan0(C - vwap, 1) > 0)
for k in (0.5, 1, 1.5, 2, 3):
    test(cat, 'now AND close at most %.1f ATR above VWAP' % k, {}, nan0((C - vwap) / mk.atr14, 0) <= k)
for p in (0.5, 0.6, 0.7, 0.8):
    test(cat, 'now AND close in top %d%% of today\'s range' % (100 - 100 * p), {}, pos_in_day >= p)
for p in (0.95, 0.9):
    test(cat, 'now AND close not at the very top of today\'s range (<= %.2f)' % p, {}, pos_in_day <= p)
dist14 = (s15 - s1h) / mk.atr14
sh = np.mean(nan0(dist14[ci], 0) > 2.0)
for nm, x in (('% of price', (s15 - s1h) / C * 100), ('1h ATR(14)', (s15 - s1h) / atr1h), ('ATR(920)', (s15 - s1h) / atr920),
              ('15m vs 4h SMA, ATR(14)', (s15 - s4h) / mk.atr14), ('close vs 15m SMA, ATR(14)', (C - s15) / mk.atr14)):
    for qq in (sh * 0.7, sh, sh * 1.4):
        th = at_cands_quantiles(x, [1 - qq])[0]
        test(cat, 'distance in %s <= %.3f instead (top %.0f%% out)' % (nm, th, 100 * qq), {'max_ext': None}, nan0(x, 0) <= th)
for th in (1.5, 1.75, 2.25, 2.5):
    test(cat, 'max distance %.2f ATR(14) (now 2.0)' % th, {'max_ext': th})

# ---------------------------------------------------------------- 4. momentum at the entry bar
cat = 'momentum'
test(cat, 'histogram rising on the entry bar', {}, mk.hist > np.roll(mk.hist, 1))
test(cat, 'histogram not rising on the entry bar', {}, ~(mk.hist > np.roll(mk.hist, 1)))
test(cat, 'MACD line above zero', {}, mk.mline > 0)
test(cat, 'MACD line below zero (early)', {}, mk.mline <= 0)
for k in (1, 2, 3, 4, 6, 8):
    test(cat, 'at most %d bars since the cross' % k, {}, mk.age <= k)
apb = mk.area / (mk.age + 1)
for qq in (0.1, 0.2, 0.3):
    th = at_cands_quantiles(apb, [qq])[0]
    test(cat, 'area per bar since cross >= %.1f' % th, {}, apb >= th)
cl = np.where(H > L, (C - L) / (H - L), 0.5)
for p in (0.3, 0.5, 0.7):
    test(cat, 'signal bar closes in top %d%% of its range' % (100 - 100 * p), {}, cl >= p)
br = (H - L) / mk.atr14
for k in (1.0, 1.5, 2.0, 2.5):
    test(cat, 'signal bar range <= %.1f ATR' % k, {}, nan0(br, 0) <= k)
for k in (0.5, 0.75):
    test(cat, 'signal bar range >= %.2f ATR' % k, {}, nan0(br, 9) >= k)

# ---------------------------------------------------------------- 5. pullback entry
cat = 'pullback'
for k in (0.0, 0.05, 0.15, 0.2, 0.3):
    test(cat, 'pullback %.2f ATR (now 0.10)' % k, {'pullback': k})
for b in (1, 3, 4):
    test(cat, 'pullback valid %d bars (now 2)' % b, {'pb_bars': b})
def cs_limit(f):
    out = []
    for c in cands:
        i = c[1]; out.append((c[0], i, c[2], (C[i], f(i)), c[4]))
    return out
for fr in (0.1, 0.2, 0.3, 0.5):
    test(cat, 'limit = close - %.1f x signal bar range' % fr, cs=cs_limit(lambda i, fr=fr: C[i] - fr * (H[i] - L[i])))
test(cat, 'limit = previous bar close', cs=cs_limit(lambda i: min(C[i], C[i - 1])))
test(cat, 'limit = signal bar open', cs=cs_limit(lambda i: min(C[i], O[i])))
for k in (0.02, 0.03, 0.05):
    test(cat, 'limit = close - %.2f%% of price' % k, cs=cs_limit(lambda i, k=k: C[i] * (1 - k / 100)))

df = pd.DataFrame(rows); df.to_csv('filters_res.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
r0 = df.iloc[0]
print('REFERENCE', r0.to_dict())
for cat, g in df[df.cat != 'ref'].groupby('cat', sort=False):
    g = g.sort_values('net', ascending=False)
    print('\n=====', cat, '(top 12 by net, then the rest count)'); print(g.head(12).drop(columns='cat').to_string(index=False))
print('\nCandidates: net >= ref, PF >= ref, at least 3 of 5 years better:')
k = df[(df.net >= r0.net) & (df.pf >= r0.pf) & (df.yrs_better >= 3)]
print(k.sort_values('pf', ascending=False).to_string(index=False))
