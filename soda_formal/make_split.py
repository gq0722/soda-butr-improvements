"""Reproduce a nested 30% split from the pinned mid50, seed 41."""
import hashlib, json, math, zipfile
from pathlib import Path
import numpy as np

F = Path(__file__).resolve().parent/'frozen'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    s=json.loads((F/'stats.json').read_text())
    assert digest(Path('labels.zip'))==s['labels_sha256']
    dims=json.loads((F/'sizes.json').read_text())
    def read(k):
        f=F/(k+'.txt')
        assert digest(f)==s['stats'][k]['sha256']
        return set(f.read_text().splitlines())
    quick,mid,pool,dev=map(read,('quick20','mid50','pool100','dev'))
    assert quick<mid<pool and not pool&dev
    n=math.floor(.30*len(pool)+.5)
    rng=np.random.default_rng(41)
    groups={};rows={}
    with zipfile.ZipFile('labels.zip') as z:
        for name in sorted(mid):
            w,h=dims[name]
            a=np.fromstring(z.read('labels/train/'+name+'.txt').decode(),sep=' ').reshape(-1,5)
            counts=np.bincount(a[:,0].astype(int),minlength=9)
            area=np.rint(w*a[:,3])*np.rint(h*a[:,4])
            es=int((area<=144).sum())
            tiles=math.prod(1+math.ceil(max(0,v-800)/650) for v in (w,h))
            key=(len(a)>4,len(a)>=16,es>0)
            rows[name]=np.array([tiles,len(a),es,*counts],float)
            if name not in quick:groups.setdefault(key,[]).append(name)
    m=n-len(quick)
    quotas=np.array([len(g)*m/(len(mid)-len(quick)) for g in groups.values()])
    sizes=quotas.astype(int)
    sizes[np.argsort(sizes-quotas)[:m-sizes.sum()]]+=1
    target=sum(rows.values())*n/len(mid)
    start=sum(rows[i] for i in quick)
    best=float('inf')
    for _ in range(128):
        extra=[g[j] for g,k in zip(groups.values(),sizes) for j in rng.choice(len(g),size=k,replace=False)]
        v=start+sum(rows[i] for i in extra)
        err=np.square((v-target)/np.maximum(target,1)).sum()
        if err<best:best,selected,totals=err,sorted(quick|set(extra)),v
    assert len(selected)==n and quick<set(selected)<mid
    p=F/'screen30.txt'
    p.write_bytes(''.join(i+'\n' for i in selected).encode('ascii'))
    out=dict(seed=41,images=n,sha256=digest(p),tiles=int(totals[0]),boxes=int(totals[1]),
             es=int(totals[2]),classes=totals[3:].astype(int).tolist())
    (F/'screen30.json').write_bytes(json.dumps(out,sort_keys=True).encode('ascii'))
    print(out)

if __name__=='__main__':main()
