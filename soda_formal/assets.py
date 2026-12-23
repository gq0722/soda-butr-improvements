"""Download missing pinned assets only. Never adopt an unverified partial archive."""
import os
import shutil
import time
from pathlib import Path

import requests

from .data import digest, require
from .guard import ROOT

WEIGHTS_URL='https://github.com/zhangyi-magic/BUTR/releases/download/checkpoints/butr_s_visdrone.pth'
IMAGE_PATH='/datasets/VoltaLemon/SODA-D/resolve/2f6ae9d52f9aa989aa9fa995a1cb408000b1da54/Images.zip?download=true'
SIZE=26754343886


def fetch(path,url,expected,size,halt):
    if path.is_file():
        print('Found',path,'will verify before training',flush=True)
        return
    if path.parent!=ROOT:
        raise FileNotFoundError(f'Explicit asset missing: {path}')
    part=path.with_suffix(path.suffix+'.part')
    if part.is_symlink() or path.is_symlink():raise ValueError('unexpected symlink')
    errors=0
    while True:
        halt()
        left=part.stat().st_size if part.exists() else 0
        if size and left==size:break
        if size and left>size:raise ValueError('oversized partial archive')
        if shutil.disk_usage(ROOT).free < (size or 0)-left+24*2**30:
            raise RuntimeError('need space for remaining download plus 24 GiB')
        headers={'Accept-Encoding':'identity'}
        if size:headers['Range']=f'bytes={left}-'
        try:
            with requests.get(url,headers=headers,stream=True,timeout=(15,60)) as r:
                r.raise_for_status()
                if r.headers.get('Content-Encoding','identity')!='identity':
                    raise ValueError('unexpected encoding')
                if size and r.status_code==206:
                    require(r.headers.get('Content-Range')==f'bytes {left}-{size-1}/{size}','bad range')
                elif r.status_code!=200 or (size and left):
                    raise ValueError('server ignored resume range; .part preserved')
                with part.open('ab' if size else 'wb') as out:
                    for j,b in enumerate(r.iter_content(2**20)):
                        if j%16==0:halt()
                        if size and out.tell()+len(b)>size:raise ValueError('size overflow')
                        out.write(b)
                        if size and (j+1)%128==0:print('Images.zip',round(100*out.tell()/size,2),'%',flush=True)
            if not size or part.stat().st_size==size:break
            raise requests.ConnectionError('short read')
        except requests.RequestException as exc:
            errors=0 if size and part.exists() and part.stat().st_size>left else errors+1
            if errors>=6:raise RuntimeError(f'download failed: {path.name}, partial retained') from None
            delay=min(180,10*2**errors)
            if getattr(exc.response,'status_code',0)==429:delay=max(delay,300)
            print('RETRY',path.name,type(exc).__name__,delay,flush=True)
            time.sleep(delay)
    halt()
    require(digest(part)==expected,f'bad SHA256: {part.name}, retained for inspection')
    if path.exists():raise FileExistsError(path)
    part.rename(path)


def prepare(weights,images,weight_hash,image_hash,halt):
    host=os.environ.get('SODA_HF_ENDPOINT','https://huggingface.co').rstrip('/')
    require(host in ('https://huggingface.co','https://hf-mirror.com'),'unknown download host')
    fetch(weights,WEIGHTS_URL,weight_hash,None,halt)
    require(digest(weights)==weight_hash,'incorrect VisDrone checkpoint')
    fetch(images,host+IMAGE_PATH,image_hash,SIZE,halt)
