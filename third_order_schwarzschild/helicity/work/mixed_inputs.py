'Mode labels, binary masters and frequency conventions for the local radial copy.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import json
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from numpy.polynomial import polynomial as P

WORK = Path(__file__).resolve().parent
DATA = WORK.parent / "data"
for folder in ("quadratic", "einstein", "resolvent", "volume"):
    sys.path.insert(0, str(WORK / folder))
from solve_quadratic import (W, complex_pair, forced_master, linear_parent,
                             scri_limit, source_series)
from radial_fields import channel as original_binary

with (DATA / "resolvent_poles.csv").open() as f:
    POLES = {int(row["overtone_n"]): complex(float(row["axial_cf_re"]),
             float(row["axial_cf_im"])) for row in csv.DictReader(f)}
W1 = POLES[1]
FREQ = {"0": W, "1": W1, "c0": -W.conjugate(), "c1": -W1.conjugate()}

# offset diagnostic switches, set once per process before any field is built.
# WEIGHTS maps (pair tag, ell) or (pair tag, None) to a complex multiplier of that
# second-order sector field (default 1); LIPS maps an on-axis pair tag to "plus"
# or "minus" to replace the mean of the two lateral continuations.
WEIGHTS = {}
LIPS = {}


def weight(tag, ell):
    if (tag, ell) in WEIGHTS:
        return WEIGHTS[tag, ell]
    if (tag, None) in WEIGHTS:
        return WEIGHTS[tag, None]
    return WEIGHTS.get((None, None), 1.0)


class Channel:
    def __init__(self, name):
        plus, mirror = name.split("c")
        self.labels = list(dict.fromkeys(plus)) + ["c"+mirror]
        self.KC = tuple(plus.count(lab) if not lab.startswith("c") else 1
                        for lab in self.labels)
        self.zero = tuple(0 for _ in self.labels)
        self.K1 = tuple(tuple(int(i==j) for j in range(len(self.labels)))
                        for i in range(len(self.labels)))
        self.pairs = {}
        for i, a in enumerate(self.K1):
            for j, b in enumerate(self.K1[i:], i):
                key = tuple(x+y for x,y in zip(a,b))
                if all(x <= y for x,y in zip(key,self.KC)):
                    self.pairs[key] = (a,b,self.labels[i]+self.labels[j])
        self.K2 = tuple(self.pairs)
        self.orders = (self.zero, *self.K1, *self.K2, self.KC)

    def freq(self,key):
        return sum(n*FREQ[lab] for n,lab in zip(key,self.labels))

    def m(self,key):
        return sum(n*(-2 if lab.startswith("c") else 2)
                   for n,lab in zip(key,self.labels))

    def sectors(self):
        for key in self.K2:
            m=self.m(key)
            for ell in ((4,) if m else range(5)):
                yield key,ell,m


@lru_cache(None)
def parent(label):
    a=linear_parent(2750,W1 if label[-1]=="1" else W)
    return a.conj() if label.startswith("c") else a


def params(tag):
    return tag[0], tag[1:]


def make_binary(tag,ell):
    a,b=params(tag)
    m=0 if b.startswith("c") else 4
    cfg=json.loads((DATA/f"source_{tag}_{ell}{m}.json").read_text())
    src,_,hdef,sdef=source_series(ell,m,parent(a),parent(b),cfg)
    omega=FREQ[a]+FREQ[b]
    depth=12000
    plus,_=forced_master(ell,omega,src,depth,1)
    plus_end=scri_limit(plus)
    lips={}
    if omega.real==0:
        minus,_=forced_master(ell,omega,src,depth,-1)
        minus_end=scri_limit(minus)
        u=(plus+minus)/2
        end=(plus_end+minus_end)/2
        lips=dict(plus=plus,minus=minus,plus_endpoint=plus_end,minus_endpoint=minus_end)
    else:
        u,end=plus,plus_end
    ct=np.array([complex_pair(row) for row in cfg["ct"]])
    tt0,tt1=complex_pair(cfg["tt0"]),complex_pair(cfg["tt1"])
    np.savez_compressed(DATA/f"binary_{tag}_{ell}.npz", coefficients=u,
                        endpoint=end/6,ct=ct,depth=depth,
                        source=src,omega=omega,defects=[hdef,sdef],
                        strain=tt0+tt1*end,**lips)
    print(tag,ell,"omega",omega,"strain",tt0+tt1*end,
          "source defects",hdef,sdef,
          flush=True)


@lru_cache(None)
def binary(tag,ell):
    lip=LIPS.get((tag,ell),LIPS.get(tag))
    if tag in ("00","0c0"):
        m=4 if tag=="00" else 0
        d=original_binary(ell,m)
        with (DATA/"quadratic_convergence.csv").open() as f:
            rows=[r for r in csv.DictReader(f) if int(r["l"])==ell and int(r["m"])==m]
        row=max(rows,key=lambda r:int(r["N"]))
        if lip and m==0:
            with np.load(DATA/f"quadratic_master_{ell}{m}.npz") as z:
                coeffs=z[lip].copy();tt0=z["tt0"].item();tt1=z["tt1"].item()
            end=complex(float(row[lip+"_re"]),float(row[lip+"_im"]))
            return coeffs,d["p"],end/6,tt0+tt1*end
        return (d["average"],d["p"],complex(float(row["master_re"]),float(row["master_im"]))/6,
                complex(float(row["ratio_re"]),float(row["ratio_im"])))
    with np.load(DATA/f"binary_{tag}_{ell}.npz") as d:
        if lip and lip in d:
            a,b=params(tag)
            cfg=json.loads((DATA/f"source_{tag}_{ell}0.json").read_text())
            tt0,tt1=complex_pair(cfg["tt0"]),complex_pair(cfg["tt1"])
            end=d[lip+"_endpoint"].item()
            return d[lip].copy(),d["ct"],end/6,tt0+tt1*end
        return d["coefficients"],d["ct"],d["endpoint"].item(),d["strain"].item()


def series_eval(c,y,derivative=0):
    radius=np.max(abs(y))
    if radius>=1:
        raise ValueError("Exterior continuation exceeds the horizon Taylor disk")
    count=(derivative+1 if radius==0 else min(len(c),max(derivative+2,
           int(np.ceil((-44-derivative*np.log(len(c)+1))/np.log(radius)))+derivative+2)))
    return P.polyval(y,P.polyder(c[:count],derivative))


def binary_field(tag,ell,grid):
    """Raw strain-normalized master and its fixed-t radial derivative."""
    c,(ct1,ct2),_,_=binary(tag,ell)
    r,y=grid.r,grid.y
    a,b=params(tag)
    u=series_eval(c,y)
    ur=grid.yp*series_eval(c,y,1)
    if ell%2==0:
        pa,pb=parent(a),parent(b)
        v,vb=series_eval(pa,y),series_eval(pb,y)
        prod=v*vb
        counter=r*(ct1+r*ct2)
        u-=counter*prod
        ur-=(ct1+2*r*ct2)*prod+counter*grid.yp*(
            series_eval(pa,y,1)*vb+v*series_eval(pb,y,1))
    return u/6,(ur+1j*(FREQ[a]+FREQ[b])*grid.hp*u)/6


if __name__=="__main__":
    for tag in sys.argv[1:]:
        for ell in ((2,3,4) if params(tag)[1].startswith("c") else (4,)):
            make_binary(tag,ell)
