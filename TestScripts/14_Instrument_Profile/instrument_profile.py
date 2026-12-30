"""Instrument profile: what is different between two instruments, and where the 15m strategy breaks.

Runs the 15m DornellMomentumStrategy replica (TestScripts/12, settings Dornell_Baseline + max distance 2.0)
unchanged on each instrument and prints them side by side:

  1. Market profile   volatility (ATR in % of price), cost in ATR, trend persistence (variance ratio),
                      volatility and volume by hour of day.
  2. Signal edge      forward move after each momentum start, in ATR, against all bars in the same hour
                      (is there an edge before any filter or exit?).
  3. Strategy         the replica's trades: totals per year, per entry hour, exit reasons, rejections; plus
                      the same strategy with the entry hours opened up to all hours (where would it work?).
  4. Scale check      the strategy's %-of-price settings (stop, targets, min NATR) expressed in ATR,
                      so you can see whether they mean the same on both instruments.

Usage (from this folder):   python instrument_profile.py MES MGC
Each instrument runs in its own process because the replica reads SYM when it is imported.
Results are printed and written as CSV to OUT_DIR.
"""
import os, sys, pickle, subprocess
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPLICA = os.path.join(HERE, '..', '12_DornellMomentum_Replica')
OUT_DIR = r'C:\Users\mrwal\Dropbox\Trading\NinjaTrader\Testscripts\Instrument_Profile'
START, END = '2021-12-10', '2026-12-31'
BASE = {'max_ext': 2.0}                      # Dornell_Baseline + max distance 2.0, as in TestScripts/12
FWD = (4, 8, 16)                             # forward horizons in 15m bars (1h, 2h, 4h)


# --------------------------------------------------------------------------------------- one instrument
def profile_one(sym):
    os.environ['SYM'] = sym
    sys.path.insert(0, REPLICA)
    os.chdir(REPLICA)
    import sim
    mk = sim.Market(START, END)
    out = {}
    T = pd.DatetimeIndex(mk.T)
    C, H, L, A = mk.C, mk.H, mk.L, mk.atr14
    year, hour = T.year, T.hour
    ok = np.isfinite(A) & (A > 0) & (np.arange(mk.n) > 50)

    # ---- 1. market profile -------------------------------------------------------------------------
    cost_pts = sim.COMM / sim.PV + 2 * DEF_SLIP(sim) * sim.TICK          # commission + slippage, points
    ret = np.diff(np.log(C), prepend=np.nan)
    rows = []
    for y in sorted(set(year)):
        m = ok & (year == y)
        r = ret[m]
        rows.append(dict(year=y, price=np.median(C[m]), atr15m_pct=np.median(A[m] / C[m]) * 100,
                         atr15m_pts=np.median(A[m]), cost_in_atr=cost_pts / np.median(A[m]),
                         vr_1h=variance_ratio(C[m], 4), vr_4h=variance_ratio(C[m], 16),
                         ac1=pd.Series(r).autocorr(1)))
    out['market_year'] = pd.DataFrame(rows).set_index('year')
    allm = ok
    out['market_all'] = dict(atr15m_pct=np.median(A[allm] / C[allm]) * 100, cost_in_atr=cost_pts / np.median(A[allm]),
                             vr_1h=variance_ratio(C[allm], 4), vr_4h=variance_ratio(C[allm], 16),
                             tick=sim.TICK, point_value=sim.PV, cost_pts=cost_pts)
    absr = np.abs(ret) * 100
    out['market_hour'] = pd.DataFrame({'move_pct': absr, 'vol': mk.V, 'hour': hour})[ok].groupby('hour').agg(
        abs_15m_move_pct=('move_pct', 'mean'), volume=('vol', 'mean'))
    out['market_hour']['volume_share_%'] = out['market_hour'].volume / out['market_hour'].volume.sum() * 100

    # ---- 2. signal edge: forward move after momentum starts vs all bars in the same hour -----------
    # area_cands lists every bar while a momentum is active; keep only its first bar (the start)
    cands = sim.area_cands(mk, longs=True, shorts=True)
    first = {}
    for c in cands:
        first.setdefault(c[2], c)
    idx = np.array([c[1] for c in first.values()]); dirs = np.array([c[4] for c in first.values()])
    rows = []
    for h in FWD:
        fwd = np.full(mk.n, np.nan); fwd[:-h] = (C[h:] - C[:-h]) / A[:-h]
        base_by_hour = pd.Series(fwd[ok]).groupby(hour[ok]).mean()           # drift of a random bar, per hour
        for d, name in ((1, 'long'), (-1, 'short')):
            s = idx[dirs == d]; s = s[ok[s] & np.isfinite(fwd[s])]
            sig = d * fwd[s]
            rnd = d * base_by_hour.reindex(hour[s]).values
            rows.append(dict(side=name, hours=h * 15 // 60, n=len(s), move_atr=sig.mean(), random_atr=np.nanmean(rnd),
                             edge_atr=sig.mean() - np.nanmean(rnd), hit_rate=(sig > 0).mean() * 100))
    out['signal_edge'] = pd.DataFrame(rows)
    # edge per hour (long starts, 2h horizon), to see where the signal itself works
    h = 8
    fwd = np.full(mk.n, np.nan); fwd[:-h] = (C[h:] - C[:-h]) / A[:-h]
    base = pd.Series(fwd[ok]).groupby(hour[ok]).mean()
    s = idx[(dirs == 1)]; s = s[ok[s] & np.isfinite(fwd[s])]
    e = pd.DataFrame({'hour': hour[s], 'edge': fwd[s] - base.reindex(hour[s]).values})
    out['signal_edge_hour'] = e.groupby('hour').edge.agg(['count', 'mean']).rename(columns={'count': 'n', 'mean': 'long_edge_2h_atr'})

    # ---- 3. strategy, unchanged and with all entry hours -------------------------------------------
    cl = sim.area_cands(mk)
    out['strategy'], out['rejections'], out['trades'] = run_strategy(sim, mk, cl, BASE, A)
    allh = dict(BASE, entry_from=0, entry_to=2400, noentry=None)
    s_all, _, tr_all = run_strategy(sim, mk, cl, allh, A)
    out['strategy_all_hours'] = s_all
    out['all_hours_by_hour'] = by(tr_all, tr_all.entry_time.dt.hour, 'entry_hour') if len(tr_all) else pd.DataFrame()

    # ---- 4. scale check: %-of-price settings in ATR -------------------------------------------------
    p = dict(sim.DEF, **BASE)
    atr_pct = np.median(A[ok] / C[ok]) * 100
    out['scale'] = pd.DataFrame([dict(setting=k, pct_of_price=v, in_atr15m=v / atr_pct) for k, v in
                                 (('stop', p['stop']), ('target 1 (p1)', p['p1']), ('target 2 (p2)', p['p2']),
                                  ('min NATR (atr8 %)', p['min_natr']))]).set_index('setting')
    return out


def DEF_SLIP(sim):
    return sim.DEF.get('slip', 1)


def variance_ratio(c, k):
    """var(k-bar log returns) / (k x var(1-bar)). >1 = moves persist (trending), <1 = moves revert."""
    lc = np.log(c)
    r1 = np.diff(lc); rk = lc[k:] - lc[:-k]
    return np.var(rk) / (k * np.var(r1)) if len(rk) > 10 else np.nan


def run_strategy(sim, mk, cands, p, A):
    tr, rej = sim.run(mk, cands, p, log_rej=True)
    if len(tr) == 0:
        return dict(n=0), rej, tr
    tr['net'] = tr.pnl - sim.COMM * tr.qty
    # per contract, in % of entry price and in ATR, so instruments are comparable
    pts = tr.pnl / sim.PV / tr.qty
    tr['ret_pct'] = pts / tr.entry_price * 100
    tr['ret_atr'] = pts / A[tr.chart_i.values]
    st = sim.stats(tr)
    st.update(avg_ret_pct=tr.ret_pct.mean(), avg_ret_atr=tr.ret_atr.mean())
    return st, rej, tr


def by(tr, key, name):
    g = tr.groupby(key)
    w = lambda x: x[x > 0].sum() / max(-x[x < 0].sum(), 1e-9)
    return pd.DataFrame({'n': g.size(), 'net_$': g.net.sum().round(), 'pf': g.net.apply(w).round(2),
                         'avg_ret_atr': g.ret_atr.mean().round(3)}).rename_axis(name)


# --------------------------------------------------------------------------------------- comparison
def side(results, key, cols=None):
    parts = []
    for sym, r in results.items():
        df = r[key]
        df = df if cols is None else df[cols]
        parts.append(df.add_prefix(sym + ' '))
    return pd.concat(parts, axis=1)


def main(syms):
    os.makedirs(OUT_DIR, exist_ok=True)
    results = {}
    for s in syms:
        pk = os.path.join(OUT_DIR, 'profile_%s.pkl' % s)
        print('running', s, '...', flush=True)
        subprocess.run([sys.executable, os.path.abspath(__file__), '--one', s, pk], check=True)
        with open(pk, 'rb') as f:
            results[s] = pickle.load(f)
    pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)
    f = lambda x: '%.3f' % x
    pd.set_option('display.float_format', f)
    line = lambda t: print('\n' + '=' * 110 + '\n' + t + '\n' + '=' * 110)

    line('1. MARKET PROFILE (whole period)')
    print(pd.DataFrame({s: r['market_all'] for s, r in results.items()}).to_string())
    print('\n   vr = variance ratio: > 1 moves persist (trend), < 1 moves revert. cost_in_atr = commission + 1 tick slippage each side / ATR(14) 15m')
    line('1b. Per year')
    print(side(results, 'market_year', ['atr15m_pct', 'cost_in_atr', 'vr_1h', 'vr_4h']).to_string())
    line('1c. By hour (Stockholm): average 15m move in % of price, share of daily volume')
    print(side(results, 'market_hour', ['abs_15m_move_pct', 'volume_share_%']).to_string())

    line('2. SIGNAL EDGE: forward move after a momentum start, in ATR, minus the average bar in the same hour')
    for s, r in results.items():
        print('\n' + s); print(r['signal_edge'].to_string(index=False))
    line('2b. Long-start edge by hour (2h ahead, ATR)')
    print(side(results, 'signal_edge_hour').to_string())

    line('3. STRATEGY (unchanged, Dornell_Baseline + max distance 2.0; 12 contracts, after commission)')
    for s, r in results.items():
        print('%-4s' % s, {k: v for k, v in r['strategy'].items() if k != 'label'})
    line('3b. Same strategy, entry hours opened to all hours')
    for s, r in results.items():
        print('%-4s' % s, {k: v for k, v in r['strategy_all_hours'].items() if k != 'label'})
    print('\nby entry hour (all hours run):')
    print(side(results, 'all_hours_by_hour').to_string())
    line('3c. Exit reasons and rejections (unchanged strategy)')
    for s, r in results.items():
        tr = r['trades']
        print('\n' + s, 'exit reasons:', tr.exit_reason.value_counts().to_dict() if len(tr) else {})
        print(s, 'rejected:', {'%s %s' % ('L' if k[0] > 0 else 'S', k[1]): v for k, v in sorted(r['rejections'].items(), key=lambda x: -x[1])})

    line('4. SCALE CHECK: settings in % of price, expressed in ATR(14) of the 15m bars')
    print(side(results, 'scale').to_string())
    print('\n   If in_atr15m differs a lot between instruments, the same % setting is a tighter/looser stop or target there.')

    for s, r in results.items():
        for k, v in r.items():
            if isinstance(v, pd.DataFrame) and k != 'trades':
                v.to_csv(os.path.join(OUT_DIR, '%s_%s.csv' % (s, k)))
        if len(r['trades']):
            r['trades'].to_csv(os.path.join(OUT_DIR, '%s_trades.csv' % s), index=False)
    print('\nCSV files written to', OUT_DIR)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--one':
        res = profile_one(sys.argv[2])
        with open(sys.argv[3], 'wb') as f:
            pickle.dump(res, f)
    else:
        main(sys.argv[1:] or ['MES', 'MGC'])
