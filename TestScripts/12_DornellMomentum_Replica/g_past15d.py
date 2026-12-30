import sys; sys.path.insert(0, '.')
exec(open('g_past15c.py').read().split("for base in")[0])
BASE.clear(); BASE.update({'max_ext': 2.0, 'entry_from': 1400})
good = ~(regime5s(5, 'left') < 0.0); gg, gb = trades(good), trades(~good)
g = pd.concat([gg.assign(w=2.0), gb.assign(w=0.5)]).sort_values('entry_time')
g['gross'] = g.pnl * g.w; g['netc'] = g.net * g.w
for lab, x in (('5y', g), ('2025-12-10..2026-10-27', g[g.entry_time >= '2025-12-10'])):
    gr = x.gross; nc = x.netc
    print('%s: %d trades (%d at 24, %d at 6) | before commission $%.0f PF %.2f | after $%.0f PF %.2f' % (lab, len(x), (x.w == 2).sum(), (x.w == 0.5).sum(), gr.sum(), gr[gr > 0].sum() / -gr[gr <= 0].sum(), nc.sum(), nc[nc > 0].sum() / -nc[nc <= 0].sum()))
