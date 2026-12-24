"""Frozen full train/val IDs. Decode once per image block, stream bounded batches."""
import io
import itertools
import threading
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from soda_formal.data import boxes_for, crop_target, manifests, origins, require

EFFECTIVE = 16
SEED = 42


def split_ids(labels):
    sizes,_ = manifests(labels)
    with zipfile.ZipFile(labels) as z:
        def ids(split):
            return sorted(Path(k).stem for k in z.namelist()
                          if k.startswith('labels/'+split+'/') and k.endswith('.txt'))
        train,val = ids('train'),ids('val')
    require(len(train)==len(sizes)==12383 and set(train)==set(sizes),'training IDs')
    require(len(set(val))==len(val)==5017 and not set(train)&set(val),'validation overlap')
    return sizes,train,val


def rows(w,h):
    return [(x,y) for y in origins(h) for x in origins(w)]


def positive(b,coords):
    xy = np.array(coords)[:,None,:]
    return ((b[None,:,2:]>xy)&(b[None,:,:2]<xy+800)).all(2).any(1)


def index_data(labels,images,check):
    sizes,tr,va = split_ids(labels)
    data,empty,positives = {},0,0
    with zipfile.ZipFile(labels) as z, zipfile.ZipFile(images) as archive:
        for split,names,expected in [('train',tr,134301),('val',va,56050)]:
            total = 0
            for j,n in enumerate(names):
                if j%256==0:
                    check()
                key = n+'.jpg'
                archive.getinfo(key)
                if split=='val':
                    with archive.open(key) as fp, Image.open(fp) as image:
                        sizes[n] = image.size
                w,h = sizes[n]
                b,c = boxes_for(z.read(f'labels/{split}/{n}.txt'),w,h)
                total += len(c)
                coords = rows(w,h)
                buckets = None
                if split=='train':
                    hit = positive(b,coords)
                    require(hit.any(),'no positive tile for '+n)
                    positives += int(hit.sum())
                    buckets = [-1 if ok else next_id for ok,next_id in zip(hit,
                        (empty+np.cumsum(~hit)-1)%8)]
                    empty += int((~hit).sum())
                data[n] = (w,h,b,c,coords,buckets)
            require(total==expected,'unexpected number of '+split+' boxes')
    require((positives,empty)==(57789,211554),'wrong tile distribution')
    return data,tr,va


def plan(data,names,epoch):
    # Epoch 1 is exhaustive. Further epochs repeat all positives and cycle empty tiles.
    rng = np.random.default_rng(SEED+epoch)
    names = list(names)
    if epoch:
        rng.shuffle(names)
    blocks = []
    for start in range(0,len(names),8):
        group = names[start:start+8]
        tasks = []
        for n in group:
            _,_,_,_,coords,buckets = data[n]
            for k,(x,y) in enumerate(coords):
                if epoch>1 and buckets[k] not in (-1,(epoch-2)%8):
                    continue
                tasks.append((n,x,y))
        if epoch:
            rng.shuffle(tasks)
        blocks.append((group,tasks))
    if epoch:
        pad = -sum(len(ts) for _,ts in blocks)%EFFECTIVE
        # Only repeat tiles from the first block. Never drop the last partial batch.
        if pad:
            blocks[0][1].extend(list(itertools.islice(itertools.cycle(blocks[0][1]),pad)))
    return blocks


def count(blocks):
    return sum(len(ts) for _,ts in blocks)


def train_steps(epoch):
    n = 269343 if epoch==1 else 57789+211554//8+int((epoch-2)%8<211554%8)
    return (n+EFFECTIVE-1)//EFFECTIVE


def crop(im,record,x,y,flip=False,train=True):
    w,h,b,c = record[:4]
    arr = np.asarray(im.crop((x,y,x+800,y+800)))
    flags = torch.tensor([x>0,x+800<w,y>0,y+800<h])
    target = crop_target(b,c,w,h,x,y) if train else None
    if flip:
        arr = arr[:,::-1]
        flags = flags[[1,0,2,3]]
        target['boxes'][:,0] = 1-target['boxes'][:,0]
        target['visible'] = target['visible'][:,[1,0,2,3]]
    return torch.from_numpy(arr.copy()).permute(2,0,1),flags,target


def stream(data,images,blocks,epoch,batch,workers,skip=0,pin=True):
    local = threading.local()
    handles = []
    def decode(n):
        if not hasattr(local,'z'):
            local.z = zipfile.ZipFile(images)
            handles.append(local.z)
        with Image.open(io.BytesIO(local.z.read(n+'.jpg'))) as im:
            require(im.size==data[n][:2],'image size mismatch '+n)
            return im.convert('RGB')

    index = 0
    queue = deque()
    iterator = iter(blocks)
    buf = []
    def collect():
        x,f,t,meta = zip(*buf)
        x = torch.stack(x)
        return (x.pin_memory() if pin else x),torch.stack(f),list(t),meta
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            def ahead():
                nonlocal index
                while len(queue)<2:
                    item = next(iterator,None)
                    if item is None:
                        break
                    group,tasks = item
                    if not queue and index+len(tasks)<=skip:
                        index += len(tasks)
                        continue
                    queue.append(({n:pool.submit(decode,n) for n in group},tasks))
            ahead()
            while queue:
                decoded,tasks = queue.popleft()
                for n,x,y in tasks:
                    k = index
                    index += 1
                    if k<skip:
                        continue
                    flip = bool(epoch and ((k*2654435761+epoch*2246822519)&0xffffffff)<2**31)
                    buf.append((*crop(decoded[n].result(),data[n],x,y,flip,epoch!=0),(n,x,y)))
                    if len(buf)==batch:
                        yield collect()
                        buf.clear()
                decoded.clear()
                ahead()
            if buf:
                yield collect()
    finally:
        for h in handles:
            h.close()


def prefetched(source):
    # One outstanding batch, no forked CUDA contexts and no /dev/shm dependency.
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(next,source,None)
            while True:
                item = future.result()
                if item is None:
                    return
                future = pool.submit(next,source,None)
                yield item
    finally:
        source.close()
