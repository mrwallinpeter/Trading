"""Parameter ladder: start the 15m strategy with every rule off, then turn the baseline's rules on one
at a time, on each instrument, to see which rule makes the difference between them.

Each instrument's baseline is the settings of its newest NinjaTrader run in ResearchStatistics
(Parameters.csv of the latest DornellMomentumStrategy export of that instrument), so after a backtest
with other settings, rerun this to see the ladder for them. Settings the replica cannot reproduce are
listed (notes) and shown on the dashboard. Without a run, the built-in baseline below is used.

Views, all with the TestScripts/12 replica (long only, $1.30 commission, 1 tick slippage):
  ladder      cumulative: bare, then + rule 1, + rule 2, ... until the full baseline (order matters)
  alone       each rule added on its own to the bare strategy
  without     the full baseline with each rule taken out (what the rule adds when all others are on)
  atr         the baseline with the stop and targets in the other unit (ATR <-> % of price)
  combo       a few combinations that were interesting on MGC (in-sample)

"Bare" = enter at market on every long momentum start, any hour, no filters; exit when the 15m histogram
fades to its exit % of the peak (the momentum end, which every version needs) or at the session close.

Usage (from this folder):   python ladder.py MES MGC     (or double-click Update_ladder.bat)
Writes ladder_<SYM>.csv and ladder.json to OUT_DIR and rebuilds the research dashboard (TestScripts/13).
"""
import os, sys, csv, json, pickle, subprocess
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPLICA = os.path.join(HERE, '..', '12_DornellMomentum_Replica')
OUT_DIR = r'C:\Users\mrwal\Dropbox\Trading\NinjaTrader\Testscripts\Instrument_Profile'
RESEARCH_DIR = r'C:\Users\mrwal\Dropbox\Trading\NinjaTrader\ResearchStatistics'
START, END = '2021-12-10', '2026-12-31'

# Built-in baseline (Dornell_Baseline + max distance 2.0), in NinjaTrader's names; also fills settings an
# older export lacks. The MACD slope exit was removed from the strategy 2026-12-31, so a newer export has
# no EnableSlopeExit. The ladder has no slope rule any more (slope stays off via BARE); an older export
# with it on is reported as not reproduced.
DEFAULT_PARAMS = {
    'EntryFrom': '1300', 'EntryTo': '2100', 'NoEntryFrom': '1000', 'NoEntryTo': '1030',
    'AreaSMA1h': 'True', 'AreaSMA1hRising': 'True', 'MinNATR': '0.1', 'MaxNATR': '0', 'MinRegimeNATR': '0', 'MinATRDollars': '0', 'SMA1hMinSlopeATR': '0', 'SMA1hMaxDistATR': '2',
    'EntryPullbackATR': '0.1', 'EntryPullbackBars': '2', 'EnableSlopeExit': 'False', 'SlopeExitValue': '-40',
    'SlopeExitBars': '3', 'HistExitPct': '20', 'Htf1hOn': 'True', 'Htf4hOn': 'True', 'HandoverPeakPct': '95',
    'Htf1hHistExitPct': '60', 'Htf4hHistExitPct': '80', 'Htf1hStopATR': '1.5', 'Htf4hStopATR': '2',
    'Contracts': '12', 'Partial1Percent': '40', 'Partial1NATR': '0.1', 'Partial2Percent': '40',
    'Partial2NATR': '0.25', 'StopNATR': '0.4', 'ExitUnit': 'PercentOfPrice', 'Partial1ATR': '1',
    'Partial2ATR': '2.5', 'StopATR': '4', 'AreaStart': '40', 'EndHist': '20',
}
# What the replica is built with; a run with another value is reported as not reproduced.
FIXED = {
    'MACDFast': '5', 'MACDSlow': '36', 'MACDSmooth': '5', 'AreaATRPeriod': '920', 'EnableShorts': 'False',
    'AreaEntryMinArea': '0', 'EnableSlopeExit': 'False', 'ATRFilterPeriod': '8', 'MinNATR2': '0', 'MaxNATR2': '0',
    'EntryVwap': 'False', 'EnableHistExit': 'True', 'HandoverCondition': 'HistogramAbovePeak',
    'HandoverSMAStacked': 'True', 'HandoverStopATRPeriod': '8', 'HandoverStopTrailing': 'True',
    'HandoverStopNeverWiden': 'True', 'AddOnHandover': 'False', 'PastSizeOn': 'False',
    'SMA15mPeriod': '20', 'SMA1hPeriod': '20', 'SMA4hPeriod': '20', 'SMA1hSlopeBars': '1',
}

# Every rule off (the MACD area off = enter on the zero-cross bar). The histogram exit and the session close stay: they end the trade.
BARE = dict(area_start=0.0, endhist=0.0, entry_from=0, entry_to=2400, noentry=None, sma=False, sma_rising=False, min_1hslope=0, min_natr=0, max_natr=0, min_regime=0, min_atr_usd=0, max_ext=None,
            pullback=0, pb_bars=2, slope=None, slopebars=3, peak=1e9, lvl_pct=(60, 80), lvl_k=(1.5, 2.0),
            q=(0, 0), p1=0.1, p2=0.25, xa_p1=1.0, xa_p2=2.5, stop=100.0, xa_stop=0.0)
# The rules in ladder order (entry filters, entry type, exits) and the replica settings each one sets.
RULE_KEYS = [
    ('area', ['area_start', 'endhist']), ('hours', ['entry_from', 'entry_to']), ('noentry', ['noentry']), ('sma', ['sma', 'sma_rising', 'min_1hslope']),
    ('natr', ['min_natr', 'max_natr']), ('regime', ['min_regime']), ('dollars', ['min_atr_usd']), ('ext', ['max_ext']), ('pullback', ['pullback', 'pb_bars']),
    ('handover', ['peak', 'lvl_pct', 'lvl_k']),
    ('partials', ['q', 'p1', 'p2', 'xa_p1', 'xa_p2']), ('stop', ['stop', 'xa_stop']),
]


def merged(*parts):
    out = {}
    for p in parts:
        out.update(p)
    return out


def same(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a).strip().lower() == str(b).strip().lower()


def latest_run(sym):
    """(folder name, parameters) of the newest export of this instrument, or (None, {})."""
    found = (None, {})
    if not os.path.isdir(RESEARCH_DIR):
        return found
    for name in sorted(os.listdir(RESEARCH_DIR)):
        pf = os.path.join(RESEARCH_DIR, name, 'Parameters.csv')
        tf = os.path.join(RESEARCH_DIR, name, 'Trades.csv')
        if not os.path.isfile(pf) or not os.path.isfile(tf):
            continue
        with open(tf, encoding='utf-8-sig') as f:   # a run without trades says nothing about the settings: skip it
            if sum(1 for _ in zip(range(2), f)) < 2:
                continue
        try:
            with open(pf, newline='', encoding='utf-8-sig') as f:
                params = {r['parameter']: r['value'] for r in csv.DictReader(f)}
        except (OSError, KeyError, csv.Error):
            continue
        if params.get('Instrument', '').split(' ')[0] == sym:
            found = (name, params)
    return found


def hhmm(v):
    v = int(v)
    return '%02d:%02d' % (v // 100, v % 100)


def baseline(params):
    """NinjaTrader settings -> (replica base settings, rule settings, rule labels, notes)."""
    p = merged(DEFAULT_PARAMS, params)
    f = lambda k: float(p[k])
    b = lambda k: str(p.get(k, '')).strip().lower() == 'true'
    notes = ['%s %s (replica uses %s)' % (k, params[k], v) for k, v in FIXED.items() if k in params and not same(params[k], v)]
    contracts = max(1, int(f('Contracts')))
    part = lambda pct: int(np.ceil(contracts * pct / 100 - 0.5))          # NinjaTrader's rounding
    q1 = part(f('Partial1Percent')); q2 = min(part(f('Partial2Percent')), contracts - q1)
    atr_mode = p.get('ExitUnit', 'PercentOfPrice') == 'ATR'
    base = dict(contracts=contracts, histexit=f('HistExitPct'), atr_mode=atr_mode)
    rules, labels = {}, {}

    rules['area'] = dict(area_start=f('AreaStart'), endhist=f('EndHist'))
    labels['area'] = 'MACD area: start at area %g, end at %g %% of peak bar' % (f('AreaStart'), f('EndHist'))

    rules['hours'] = dict(entry_from=int(f('EntryFrom')), entry_to=int(f('EntryTo')))
    labels['hours'] = 'Entry hours %s-%s Stockholm' % (hhmm(f('EntryFrom')), hhmm(f('EntryTo')))
    ne = (int(f('NoEntryFrom')), int(f('NoEntryTo')))
    rules['noentry'] = dict(noentry=ne if ne[0] != ne[1] else None)
    labels['noentry'] = 'No entry %s-%s New York' % (hhmm(ne[0]), hhmm(ne[1])) if ne[0] != ne[1] else 'No-entry window (off)'
    rules['sma'] = dict(sma=b('AreaSMA1h'), sma_rising=b('AreaSMA1hRising'), min_1hslope=f('SMA1hMinSlopeATR'))
    labels['sma'] = ('Trend filter: 15m SMA > 1h SMA' + (' or 1h rising' if b('AreaSMA1hRising') else '')) if b('AreaSMA1h') else 'Trend filter (off)'
    if f('SMA1hMinSlopeATR') > 0:
        labels['sma'] += ', 1h slope >= %g ATR' % f('SMA1hMinSlopeATR')
    rules['natr'] = dict(min_natr=f('MinNATR'), max_natr=f('MaxNATR'))
    labels['natr'] = 'Volatility: NATR(8) ' + natr_range(f('MinNATR'), f('MaxNATR'))
    rules['regime'] = dict(min_regime=f('MinRegimeNATR'))
    labels['regime'] = 'Regime: NATR(920) >= %g %%' % f('MinRegimeNATR') if f('MinRegimeNATR') > 0 else 'Regime NATR (off)'
    rules['dollars'] = dict(min_atr_usd=f('MinATRDollars'))
    labels['dollars'] = 'Dollar floor: ATR(14) >= $%g per contract' % f('MinATRDollars') if f('MinATRDollars') > 0 else 'Dollar floor (off)'
    rules['ext'] = dict(max_ext=f('SMA1hMaxDistATR') if f('SMA1hMaxDistATR') > 0 else None)
    labels['ext'] = 'Max 15m-1h SMA distance %g ATR' % f('SMA1hMaxDistATR') if f('SMA1hMaxDistATR') > 0 else 'Max SMA distance (off)'
    rules['pullback'] = dict(pullback=f('EntryPullbackATR'), pb_bars=int(f('EntryPullbackBars')))
    labels['pullback'] = 'Pullback entry %g ATR' % f('EntryPullbackATR') if f('EntryPullbackATR') > 0 else 'Pullback entry (off: market)'
    rules['handover'] = dict(peak=f('HandoverPeakPct') if b('Htf1hOn') else 1e9,
                             lvl_pct=(f('Htf1hHistExitPct'), f('Htf4hHistExitPct')), lvl_k=(f('Htf1hStopATR'), f('Htf4hStopATR')))
    labels['handover'] = 'Hand over to 1h / 4h' if b('Htf1hOn') else 'Hand-over (off)'
    if b('Htf1hOn') and not b('Htf4hOn'):
        notes.append('Htf4hOn False (replica always hands over to 4h after 1h)')
    if atr_mode:
        rules['partials'] = dict(q=(q1, q2) if f('Partial1ATR') > 0 or f('Partial2ATR') > 0 else (0, 0),
                                 xa_p1=f('Partial1ATR'), xa_p2=f('Partial2ATR'))
        labels['partials'] = 'Partial sales %d+%d at %g / %g ATR' % (q1, q2, f('Partial1ATR'), f('Partial2ATR'))
        rules['stop'] = dict(xa_stop=f('StopATR'))
        labels['stop'] = 'Stop loss %g ATR' % f('StopATR') if f('StopATR') > 0 else 'Stop loss (off)'
    else:
        rules['partials'] = dict(q=(q1, q2), p1=f('Partial1NATR'), p2=f('Partial2NATR'))
        labels['partials'] = 'Partial sales %d+%d at %g %% / %g %%' % (q1, q2, f('Partial1NATR'), f('Partial2NATR'))
        rules['stop'] = dict(stop=f('StopNATR') if f('StopNATR') > 0 else 100.0)
        labels['stop'] = 'Stop loss %g %%' % f('StopNATR') if f('StopNATR') > 0 else 'Stop loss (off)'
    if q1 + q2 == 0:
        labels['partials'] = 'Partial sales (off)'
    return base, rules, labels, notes


def short_values(params):
    """Each rule's value in a few characters, for the dashboard's chart labels."""
    p = merged(DEFAULT_PARAMS, params)
    f = lambda k: float(p[k])
    b = lambda k: str(p.get(k, '')).strip().lower() == 'true'
    contracts = max(1, int(f('Contracts')))
    part = lambda pct: int(np.ceil(contracts * pct / 100 - 0.5))
    q1 = part(f('Partial1Percent')); q2 = min(part(f('Partial2Percent')), contracts - q1)
    atr = p.get('ExitUnit', 'PercentOfPrice') == 'ATR'
    ne = (int(f('NoEntryFrom')), int(f('NoEntryTo')))
    return {
        'area': 'start %g, end %g %%' % (f('AreaStart'), f('EndHist')),
        'hours': '%s-%s' % (hhmm(f('EntryFrom')), hhmm(f('EntryTo'))),
        'noentry': '%s-%s NY' % (hhmm(ne[0]), hhmm(ne[1])) if ne[0] != ne[1] else 'off',
        'sma': (('15m>1h' + (' or 1h rising' if b('AreaSMA1hRising') else '')) if b('AreaSMA1h') else 'off')
               + (', slope >= %g' % f('SMA1hMinSlopeATR') if f('SMA1hMinSlopeATR') > 0 else ''),
        'natr': natr_range(f('MinNATR'), f('MaxNATR')),
        'regime': '>= %g %%' % f('MinRegimeNATR') if f('MinRegimeNATR') > 0 else 'off',
        'dollars': '>= $%g' % f('MinATRDollars') if f('MinATRDollars') > 0 else 'off',
        'ext': '%g ATR' % f('SMA1hMaxDistATR') if f('SMA1hMaxDistATR') > 0 else 'off',
        'pullback': '%g ATR' % f('EntryPullbackATR') if f('EntryPullbackATR') > 0 else 'off',
        'handover': ('on' if b('Htf4hOn') else '1h only') if b('Htf1hOn') else 'off',
        'partials': ('off' if q1 + q2 == 0 else
                     '%d+%d at %g/%g ATR' % (q1, q2, f('Partial1ATR'), f('Partial2ATR')) if atr else
                     '%d+%d at %g/%g %%' % (q1, q2, f('Partial1NATR'), f('Partial2NATR'))),
        'stop': ('%g ATR' % f('StopATR') if f('StopATR') > 0 else 'off') if atr else
                ('%g %%' % f('StopNATR') if f('StopNATR') > 0 else 'off'),
    }


def natr_range(lo, hi):
    """Min / Max NATR as text: '>= 0.1 %', '0.1-0.2 %', '<= 0.2 %' or 'off'."""
    if lo > 0 and hi > 0:
        return '%g-%g %%' % (lo, hi)
    return '>= %g %%' % lo if lo > 0 else '<= %g %%' % hi if hi > 0 else 'off'


def finalize(p):
    """Replica settings: in ATR mode the stop and targets go in exit_atr."""
    out = dict(p)
    if out.pop('atr_mode', False):
        out['exit_atr'] = dict(stop=out['xa_stop'], p1=out['xa_p1'], p2=out['xa_p2'])
    for k in ('xa_stop', 'xa_p1', 'xa_p2', 'area_start', 'endhist'):
        out.pop(k, None)
    return out


def one(sym, pk):
    os.environ['SYM'] = sym
    run_name, params = latest_run(sym)
    borrowed = None
    if not run_name and sym != 'MES':
        # no NinjaTrader run of this instrument: use the latest MES run's settings, so it is compared like for like
        borrowed, params = latest_run('MES')
        params = {k: v for k, v in params.items() if k != 'Instrument'}
    base, rules, labels, notes = baseline(params)
    if borrowed:
        print('  no NinjaTrader run of %s: settings of the MES run %s used' % (sym, borrowed), flush=True)
        run_name = borrowed
    elif not run_name:
        notes.append('no NinjaTrader run of %s found: built-in baseline used' % sym)
    print('%s baseline from %s' % (sym, run_name or 'built-in settings'), flush=True)
    for n in notes:
        print('  not reproduced:', n, flush=True)
    sys.path.insert(0, REPLICA)
    os.chdir(REPLICA)
    import sim
    mk = sim.Market(START, END)
    cache = {}

    def cands_for(p):   # the MACD area rule changes the entry candidates, so they are built per setting
        k = (p['area_start'], p['endhist'])
        if k not in cache:
            cache[k] = sim.area_cands(mk, start=k[0], endhist=k[1])
        return cache[k]
    A = mk.atr14
    bare = merged(BARE, base)
    full = merged(bare, *[rules[k] for k, _ in RULE_KEYS])
    off = lambda *keys: {k: BARE[k] for key in keys for k in dict(RULE_KEYS)[key]}

    def run(view, key, label, p):
        tr = sim.run(mk, cands_for(p), finalize(p))
        st = sim.stats(tr)
        row = dict(view=view, key=key, label=label, n=st['n'], net=st['net'], pf=st['pf'],
                   win=st.get('win', 0), dd=st['dd'], years=st.get('years', {}))
        if len(tr):
            pts = tr.pnl / sim.PV / tr.qty                       # per contract
            net_pts = pts - sim.COMM / sim.PV
            row['avg_atr'] = round(float((net_pts / A[tr.chart_i.values]).mean()), 4)
            row['avg_pct'] = round(float((net_pts / tr.entry_price * 100).mean()), 4)
        else:
            row['avg_atr'] = row['avg_pct'] = 0.0
        print('%-8s %-10s %5d %9.0f %5.2f %8.3f' % (view, key, row['n'], row['net'], row['pf'] if np.isfinite(row['pf']) else 99, row['avg_atr']), flush=True)
        return row

    rows = []
    p = dict(bare)
    rows.append(run('ladder', 'bare', 'Bare: every rule off', p))
    for key, _ in RULE_KEYS:
        p = merged(p, rules[key])
        rows.append(run('ladder', key, '+ ' + labels[key], p))
    for key, _ in RULE_KEYS:
        rows.append(run('alone', key, 'Bare + ' + labels[key], merged(bare, rules[key])))
    for key, _ in RULE_KEYS:
        rows.append(run('without', key, 'Baseline without ' + labels[key], merged(full, off(key))))
    # the stop and targets in the other unit
    if base['atr_mode']:
        rows.append(run('atr', 'pct_exits', 'Baseline, stop / targets in %% of price (0.4 / 0.10 / 0.25)',
                        merged(full, dict(atr_mode=False, stop=0.4, p1=0.1, p2=0.25))))
    else:
        rows.append(run('atr', 'atr_exits', 'Baseline, stop / targets in ATR (4.0 / 1.0 / 2.5)',
                        merged(full, dict(atr_mode=True, xa_stop=4.0, xa_p1=1.0, xa_p2=2.5))))
    for k in (3.0, 5.0):
        rows.append(run('atr', 'atr_stop%g' % k, 'Baseline, ATR exits with stop %g ATR' % k,
                        merged(full, dict(atr_mode=True, xa_stop=k, xa_p1=1.0, xa_p2=2.5))))
    # Combinations that were interesting on MGC (in-sample: chosen after seeing them).
    atr = dict(atr_mode=True, xa_stop=4.0, xa_p1=1.0, xa_p2=2.5)
    for key, label, chg in [
        ('c_hours', 'Baseline, all hours', off('hours')),
        ('c_hours_natr', 'Baseline, all hours, no volatility filters', off('hours', 'natr', 'regime', 'dollars')),
        ('c_hours_atr', 'Baseline, all hours, ATR exits', merged(off('hours'), atr)),
        ('c_hours_natr_atr', 'Baseline, all hours, no volatility filters, ATR exits', merged(off('hours', 'natr', 'regime', 'dollars'), atr)),
        ('c_hours_natr_nopart', 'Baseline, all hours, no volatility filters, no partials', off('hours', 'natr', 'regime', 'dollars', 'partials')),
    ]:
        rows.append(run('combo', key, label, merged(full, chg)))
    with open(pk, 'wb') as f:
        pickle.dump(dict(rows=rows, run=run_name, borrowed=bool(borrowed), instrument=params.get('Instrument', '') or sym,
                         labels=labels, values=short_values(params), notes=notes), f)


def main(syms):
    os.makedirs(OUT_DIR, exist_ok=True)
    res, source = {}, {}
    for s in syms:
        pk = os.path.join(OUT_DIR, 'ladder_%s.pkl' % s)
        print('running', s, '...', flush=True)
        subprocess.run([sys.executable, os.path.abspath(__file__), '--one', s, pk], check=True)
        with open(pk, 'rb') as f:
            out = pickle.load(f)
        res[s] = out['rows']
        source[s] = {k: out.get(k) for k in ('run', 'borrowed', 'instrument', 'labels', 'values', 'notes')}
        pd.DataFrame(res[s]).drop(columns='years').to_csv(os.path.join(OUT_DIR, 'ladder_%s.csv' % s), index=False)
    clean = lambda v: None if isinstance(v, float) and not np.isfinite(v) else v
    js = {s: [{k: clean(v) for k, v in r.items()} for r in rows] for s, rows in res.items()}
    first = next(iter(source.values()))
    with open(os.path.join(OUT_DIR, 'ladder.json'), 'w') as f:
        json.dump(dict(start=START, end=END, rules=[[k, first['labels'][k]] for k, _ in RULE_KEYS],
                       source=source, results=js), f, indent=1, default=str)
    print('written', OUT_DIR)
    # the research dashboard (TestScripts/13) shows ladder.json at the bottom of its "MES vs MGC" tab
    dash = os.path.join(HERE, '..', '13_Research_Dashboard', 'Dornell_Dashboard.py')
    if os.path.exists(dash):
        subprocess.run([sys.executable, dash])


def page_files():
    """ladder.json -> ladder_rows.json and ladder_years.json ({rows, meta}) for an online page."""
    with open(os.path.join(OUT_DIR, 'ladder.json')) as f:
        js = json.load(f)
    with open(os.path.abspath(__file__), encoding='utf-8') as f:
        code = f.read()
    meta = [dict(label='ladder.py', value=code, type='code', lang='python'),
            dict(label='Input', value='MES / MGC 1m CSVs, %s to %s, TestScripts/12 replica' % (js['start'], js['end']))]
    rows, years = [], []
    for sym, res in js['results'].items():
        for i, r in enumerate(res):
            rows.append(dict(sym=sym, view=r['view'], key=r['key'], id='%s_%s' % (r['view'], r['key']), label=r['label'],
                             step=i, n=r['n'], net=r['net'], pf=r['pf'], win=r['win'], dd=r['dd'], avg_atr=r['avg_atr']))
            for y, v in sorted(r['years'].items()):
                years.append(dict(sym=sym, id='%s_%s' % (r['view'], r['key']), year=int(y), net=v))
    for name, data in (('ladder_rows.json', rows), ('ladder_years.json', years)):
        with open(os.path.join(OUT_DIR, name), 'w') as f:
            json.dump(dict(rows=data, meta=meta), f)
    print('page files written', len(rows), len(years))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--page':
        page_files()
    elif len(sys.argv) > 1 and sys.argv[1] == '--one':
        one(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1:] or ['MES', 'MGC', 'M2K'])
