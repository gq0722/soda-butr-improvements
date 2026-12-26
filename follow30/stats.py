"""One CPU-only image bootstrap per model. Reuse identical draw indices for all contrasts."""
# Import pycocotools before importing the detector, which registers an optimized backend.
from aligned30.paired import ground_truth, events, ap, COCOeval
import argparse
import json
import sys
import numpy as np
from soda_formal.data import require,digest
from soda_formal.train import write_json
from . import protocol as p

N,DRAWS,RNG = 512,1000,20261223


def path(seed,mode):
    return p.folder(seed,mode)/'bootstrap.json'


def load(seed,mode,v):
    r = p.prev.read(path(seed,mode))
    ref = p.reference(seed,mode,v)
    require(r['version']==v and r['ref']==p.fingerprint(ref) and r['rng']==RNG,'stale bootstrap')
    require(r['checksum']==p.fingerprint(r['samples']),'invalid draw checksum')
    for k in p.FIELDS:
        require(len(r['samples'][k])==DRAWS and abs(r['nominal'][k]-ref['metrics'][k])<.001,
                'unmatched bootstrap')
    return r


def samples(categories,weights):
    result = []
    for w in weights:
        x = ap(categories,w)
        result.append(float(x) if np.isfinite(x) else None)
    return result


def compute(seed,mode):
    v = p.version()
    ref = p.reference(seed,mode,v)
    source = p.prediction(seed,mode,v)
    if not source.exists():
        return 85
    try:
        predictions = json.loads(source.read_text())
    except (UnicodeError,json.JSONDecodeError):
        return 85
    require(COCOeval.__module__=='pycocotools.cocoeval','use reference pycocotools')
    gt = ground_truth()
    require(len(gt['images'])==N and len(gt['annotations'])==5554,'wrong ground truth')
    diagnostic = {}
    result = events(gt,predictions,diagnostic)
    nominal = {k:float(ap(cat,np.ones(N,dtype=int))) for k,cat in zip(p.FIELDS,result)}
    if not all(abs(nominal[k]-ref['metrics'][k])<.001 for k in p.FIELDS):
        print('REPLAY_MISMATCH',mode,nominal,flush=True)
        return 85
    weights = np.random.default_rng(RNG).multinomial(N,np.full(N,1/N),DRAWS)
    draws = {k:samples(cat,weights) for k,cat in zip(p.FIELDS,result)}
    obj = dict(ref=p.fingerprint(ref),version=v,nominal=nominal,samples=draws,diagnostic=diagnostic,
               checksum=p.fingerprint(draws),rng=RNG,source_sha256=digest(source))
    path(seed,mode).parent.mkdir(parents=True,exist_ok=True)
    write_json(path(seed,mode),obj)
    return 0


def contrast(cache,coeffs):
    # Missing-class resamples are removed jointly, never on just one side.
    out = dict(coefficients=coeffs,images=N,draws=DRAWS,rng=RNG)
    for k in p.FIELDS:
        d = sum(c*np.asarray(cache[m]['samples'][k],dtype=float) for m,c in coeffs.items())
        ok = d[np.isfinite(d)]
        require(len(ok)>=.95*DRAWS,'too few paired draws')
        delta = sum(c*cache[m]['nominal'][k] for m,c in coeffs.items())
        out[k] = dict(delta=delta,valid=len(ok),interval95=np.percentile(ok,[2.5,97.5]).tolist())
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed',type=int,choices=(41,42,43))
    parser.add_argument('mode',choices=sorted(set(p.HISTORY)|set(p.BASE)))
    a = parser.parse_args()
    sys.exit(compute(a.seed,a.mode))
