"""Which entry hours? Walk-forward test of session blocks for the 15m strategy.

The baseline (Dornell_Baseline + max distance 2.0, % exits) runs with the entry-hour limit removed and an
entry mask built from session blocks (Stockholm time, the hour of the decision bar's close):
    Asia 00-08, Europe 08-14, US open 14-18, US late 18-24
Every combination of blocks (15) is scored on the train years (2022-2024) and then checked on the test years
(2025-2026), which the choice never saw. Also prints PF per hour for both halves.

Usage (from this folder):   python hours_wf.py MES MGC
"""
import os, sys, pickle, subprocess, itertools
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPLICA = os.path.join(HERE, '..', '12_DornellMomentum_Replica')
OUT_DIR = r'C:\Users\mrwal\Dropbox\Trading\NinjaTrader\Testscripts\Instrument_Profile'
START, END = '2021-12-10', '2026-12-31'
SPLIT = 2025                                   # train: entries before 2025, test: 2025-2026
BLOCKS = [('Asia', 0, 8), ('Europe', 8, 14), ('US open', 14, 18), ('US late', 18, 24)]
BASE = dict(max_ext=2.0, entry_from=0, entry_to=2400)     # baseline with the hour limit off (NY 10:00-10:30 stays)
CURRENT = ('13-21 (now)', dict(max_ext=2.0))               # the baseline as it is


def pf(x):
    g, l = x[x > 0].sum(), -x[x < 0].sum()
    return g / l if l > 0 else np.nan


def score(tr, sim):
    if len(tr) == 0:
        return dict(n=0, net=0.0, pf=np.nan)
    net = tr.pnl - sim.COMM * tr.qty
    return dict(n=len(tr), net=float(net.sum()), pf=float(pf(net.values)))


def one(sym, pk):
    os.environ['SYM'] = sym
    sys.path.insert(0, REPLICA)
    os.chdir(REPLICA)
    import sim
    mk = sim.Market(START, END)
    cands = sim.area_cands(mk)
    hour = pd.DatetimeIndex(mk.T).hour.values

    def run(p):
        tr = sim.run(mk, cands, p)
        if len(tr) == 0:
            return {}, tr
        yr = tr.entry_time.dt.year
        return dict(train=score(tr[yr < SPLIT], sim), test=score(tr[yr >= SPLIT], sim), all=score(tr, sim)), tr

    rows = []
    res, _ = run(CURRENT[1]); rows.append(dict(window=CURRENT[0], **flat(res)))
    res, tr_all = run(BASE); rows.append(dict(window='all hours', **flat(res)))
    for k in range(1, len(BLOCKS)):
        for combo in itertools.combinations(BLOCKS, k):
            mask = np.zeros(mk.n, bool)
            for _, a, b in combo:
                mask |= (hour >= a) & (hour < b)
            res, _ = run(dict(BASE, mask=mask))
            rows.append(dict(window=' + '.join(c[0] for c in combo), **flat(res)))
            print(sym, rows[-1]['window'], flush=True)
    # per hour, from the all-hours run
    net = tr_all.pnl - sim.COMM * tr_all.qty
    h = pd.DatetimeIndex(tr_all.dec_time).hour
    part = np.where(tr_all.entry_time.dt.year < SPLIT, 'train', 'test')
    by_hour = []
    for hh in range(24):
        r = dict(hour=hh)
        for s in ('train', 'test'):
            x = net[(h == hh) & (part == s)].values
            r[s + '_n'] = len(x); r[s + '_net'] = float(x.sum()); r[s + '_pf'] = float(pf(x)) if len(x) else np.nan
        by_hour.append(r)
    with open(pk, 'wb') as f:
        pickle.dump(dict(windows=rows, hours=by_hour), f)


def flat(res):
    out = {}
    for part in ('train', 'test', 'all'):
        for k, v in res.get(part, dict(n=0, net=0, pf=np.nan)).items():
            out[part + '_' + k] = v
    return out


def main(syms):
    pd.set_option('display.width', 200)
    for s in syms:
        pk = os.path.join(OUT_DIR, 'hours_wf_%s.pkl' % s)
        subprocess.run([sys.executable, os.path.abspath(__file__), '--one', s, pk], check=True)
        with open(pk, 'rb') as f:
            r = pickle.load(f)
        w = pd.DataFrame(r['windows'])
        w.to_csv(os.path.join(OUT_DIR, 'hours_wf_%s.csv' % s), index=False)
        pd.DataFrame(r['hours']).to_csv(os.path.join(OUT_DIR, 'hours_wf_%s_by_hour.csv' % s), index=False)
        blocks = w.iloc[2:]
        pick = blocks[blocks.train_n >= 60].sort_values('train_pf', ascending=False)
        print('\n' + '=' * 100 + '\n' + s + '  (train 2022-2024 -> test 2025-2026; PF after commission)\n' + '=' * 100)
        cols = ['window', 'train_n', 'train_net', 'train_pf', 'test_n', 'test_net', 'test_pf', 'all_net', 'all_pf']
        print(pd.concat([w.iloc[:2], pick])[cols].round(2).to_string(index=False))
        if len(pick):
            print('\nchosen on train:', pick.iloc[0].window, '-> test PF %.2f, net %.0f' % (pick.iloc[0].test_pf, pick.iloc[0].test_net))
        print('\nper hour (all-hours run):')
        print(pd.DataFrame(r['hours']).round(2).to_string(index=False))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--one':
        one(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1:] or ['MES', 'MGC'])
