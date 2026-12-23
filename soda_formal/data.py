"""Dynamic crop from the verified original archive, no JPEG recompression."""
import json, hashlib, io, os, zipfile, itertools
from pathlib import Path
from collections import OrderedDict
import numpy as np
from PIL import Image
import torch

F=Path(__file__).resolve().parent/'frozen'
IMAGE_HASH='3d4f55284fc6edc4e13bf30d3f92f42c8fd93be818856c6aa2dbdfbbe827201d'
PROTOCOL={'screen':('screen30','fastdev'),'mid':('mid50','fastdev'),'pool':('pool100','confirm726')}


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()


def require(ok,message):
    if not ok:raise ValueError(message)


def origins(n):
    end=max(n-800,0)
    return sorted(set(range(0,end,650))|{end})


def manifests(labels):
    require(digest(F/'stats.json')=='b70f24b5221d65a3eef013d84f1246e156348ea10691db3e6b108c3b6ca527e3','stats')
    require(digest(F/'sizes.json')=='f1f69279b94cc83fd02a389eb3acb31dc591492cddb2198c68ea329350ac1050','sizes')
    meta=json.loads((F/'stats.json').read_text())
    require(digest(labels)==meta['labels_sha256'],'wrong labels')
    sizes=json.loads((F/'sizes.json').read_text())
    s=meta['stats']
    s['screen30']=dict(images=3344,tiles=72760,sha256='85f349a0257ad40c5f4997d6a3ba76618b624a37b68108f685596afaf7dd5e97')
    s['confirm726']=dict(images=726,tiles=15791,sha256='01339de28d46bb805244b41aedf782026290878647841b71b21273e8cd708297')
    ids={}
    for k in ['quick20','screen30','mid50','pool100','dev','fastdev','confirm726']:
        f=F/(k+'.txt')
        require(digest(f)==s[k]['sha256'],k)
        rows=f.read_text().splitlines()
        require(len(set(rows))==len(rows)==s[k]['images'],'id counts')
        require(sum(len(origins(sizes[i][0]))*len(origins(sizes[i][1])) for i in rows)==s[k]['tiles'],'tile count '+k)
        ids[k]=set(rows)
    require(ids['quick20']<ids['screen30']<ids['mid50']<ids['pool100'],'not nested')
    require(not ids['pool100']&ids['dev'] and ids['pool100']|ids['dev']==set(sizes),'train leakage')
    require(ids['confirm726']==ids['dev']-ids['fastdev'] and ids['fastdev']<ids['dev'],'dev leakage')
    return sizes,{k:sorted(v) for k,v in ids.items()}


def boxes_for(raw,w,h):
    rows=np.fromstring(raw.decode(),sep=' ').reshape(-1,5)
    cls,cx,cy,bw,bh=rows.T
    b=np.rint(np.array([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h],
                       dtype=np.float32).T).astype(np.int64)
    require(np.isfinite(rows).all() and ((cls>=0)&(cls<9)&(cls==cls.astype(int))).all(),'classes')
    require((b[:,2:]>b[:,:2]).all(),'box size')
    return b,cls.astype(np.int64)


def crop_target(b,c,w,h,x,y):
    local=(b-[x,y,x,y]).clip(0,800)
    idx=np.flatnonzero((local[:,2:]>local[:,:2]).all(1))
    a=local[idx].astype(np.float32)
    a[:,2:]-=a[:,:2]
    a[:,:2]+=a[:,2:]/2
    full=b[idx]
    l,t,r,bot=full.T
    vis=np.stack([l>=x,r<=x+800,t>=y,bot<=y+800],1).astype(np.float32)
    vis[np.stack([l<=0,r>=w,t<=0,bot>=h],1)]=-1
    return dict(boxes=torch.from_numpy(a/800),labels=torch.from_numpy(c[idx]),
                visible=torch.from_numpy(vis),original_row=torch.from_numpy(idx),
                original_area=torch.from_numpy((full[:,2:]-full[:,:2]).prod(1)))


class Tiles:
    def __init__(self,images,labels,sizes,names):
        self.paths=(images,labels)
        self.sizes=sizes
        self.names=names
        self.rows=[(n,x,y) for n in names for y in origins(sizes[n][1]) for x in origins(sizes[n][0])]
        self.pid=None
        self.cache=OrderedDict()

    def __len__(self):return len(self.rows)

    def load(self,n):
        if self.pid!=os.getpid():
            self.images,self.labels=map(zipfile.ZipFile,self.paths)
            self.pid=os.getpid()
            self.cache.clear()
        if n not in self.cache:
            w,h=self.sizes[n]
            im=Image.open(io.BytesIO(self.images.read(n+'.jpg'))).convert('RGB')
            require(im.size==(w,h),'wrong dimensions '+n)
            self.cache[n]=(im,*boxes_for(self.labels.read('labels/train/'+n+'.txt'),w,h))
            if len(self.cache)>6:self.cache.popitem(last=False)
        self.cache.move_to_end(n)
        return self.cache[n]

    def __getitem__(self,i):
        n,x,y=self.rows[i]
        im,b,c=self.load(n)
        w,h=im.size
        data=torch.from_numpy(np.array(im.crop((x,y,x+800,y+800)))).permute(2,0,1)
        flags=torch.tensor([x>0,x+800<w,y>0,y+800<h])
        return data,flags,crop_target(b,c,w,h,x,y),(n,x,y)

    def order(self,seed):
        rng=np.random.default_rng(seed)
        # Shuffle original image blocks, interleave 4 originals; shuffle tiles within blocks.
        blocks=[list(g) for _,g in itertools.groupby(range(len(self.rows)),lambda j:self.rows[j][0])]
        rng.shuffle(blocks)
        order=[]
        for j in range(0,len(blocks),4):
            group=sum(blocks[j:j+4],[])
            rng.shuffle(group)
            order.extend(group)
        return order+order[:(-len(order))%16]


def collate(batch):
    x,f,t,meta=zip(*batch)
    return torch.stack(x),torch.stack(f),list(t),meta
