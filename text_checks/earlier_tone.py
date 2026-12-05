"""Compare the digitized fundamental-only amplitudes of Dyer and Moore, Fig. 2, to the Kerr coupling."""
import argparse,csv,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def values(file):
    with file.open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    def amplitudes(panel,series,width,dashes):
        return [float(r['amplitude']) for r in rows if int(r['panel'])==panel and r['series']==series and abs(float(r['linewidth'])-width)<1e-6 and r['dashes']==dashes and float(r['amplitude'])<5]
    parent=statistics.median(amplitudes(0,'blue22',2,'[] 0'))
    cubic=amplitudes(2,'pink_nl',1.2,'[ 4.44 1.92 ] 0')
    with (ROOT/'couplings/same_sign.csv').open(encoding='utf8') as f:
        mode=next(r for r in csv.DictReader(f) if r['channel']=='Z66_000' and float(r['chi'])==.4716)
    mf=.9779
    predicted=abs(complex(float(mode['real']),float(mode['imag'])))/mf**2
    ratio=[c/parent**3/predicted for c in cubic]
    return parent,predicted,min(ratio),max(ratio)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('digitized',type=Path);a=p.parse_args()
    if not a.digitized.is_file():p.error('Acquire the published figure with fetch_data.py published-modes and run extract_mode_amplitudes.py on it.')
    print('parent, Kerr prediction in initial-mass units, minimum and maximum ratio:',*values(a.digitized))
