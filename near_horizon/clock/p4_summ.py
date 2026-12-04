import re, sys, mpmath as mp
mp.mp.dps = 30
delta = mp.mpf('2.05092896617799')
def parse(fn):
    rows = {}
    txt = open(fn).read().replace('\n', ' ')
    for blk in txt.split('x=')[1:]:
        m = re.search(r'd\[AA,BB,AB,phys\]=\{(.*?)\}', blk)
        if not m: continue
        vals = [mp.mpf(re.sub(r'`[\d.]*', '', v.split('+')[0].strip().replace('*^','e'))) if True else 0 for v in m.group(1).split(',')]
        rows[len(rows)] = vals
    return rows
for fn in sys.argv[1:]:
    r = parse(fn); eps = mp.mpf('1e-6')
    for k, name in enumerate(['AA','BB','AB','phys']):
        if len(r) < 5: break
        d0, rp, rm, ip, im = [r[j][k] for j in range(5)]
        cRe = (rp - rm)/(2*eps); cIm = (ip - im)/(2*eps)
        print(fn, name, ' d0=', mp.nstr(d0, 8), ' cRe=', mp.nstr(cRe, 12), ' cIm=', mp.nstr(cIm, 12), ' ratio=', mp.nstr(cIm/cRe, 12) if cRe != 0 else '-', ' (-2delta=', mp.nstr(-2*delta, 10), ')')
