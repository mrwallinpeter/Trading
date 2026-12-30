import sys; sys.path.insert(0, '.')
src = open('g_sym15.py').read().split("V('template (Past5mSize")[0]
exec(src)
V('stop x1.35 (0.54)', stop=0.4 * R)
V('partials x1.35', p1=0.10 * R, p2=0.25 * R)
V('min NATR x1.35', min_natr=0.1 * R)
V('all NATR settings x1.35', stop=0.4 * R, p1=0.10 * R, p2=0.25 * R, min_natr=0.1 * R)
V('all x1.35 + no max dist', stop=0.4 * R, p1=0.10 * R, p2=0.25 * R, min_natr=0.1 * R, max_ext=None)
V('no max dist + hist exit 10% + market', max_ext=None, histexit=10, pullback=0.0)
