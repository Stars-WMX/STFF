"""LDVv2 cache for existing Full6 starter. No ZIP or HEVC encoder required."""
import argparse, csv, json, hashlib, math, os, random, shutil, subprocess, tempfile, time
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LDV = ROOT.parent / 'LDVv2'
CACHE = HERE / 'data/qp37_moc3'
OUT = CACHE / 'ldv_expand_v1'
GIB = 2**30

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def read_csv(p):
    with p.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def write_csv(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.replace(tmp,p)

def write_json(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2),encoding='utf-8'); os.replace(t,p)

def save_npy(p,a):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix('.tmp')
    with t.open('wb') as f: np.save(f,a,allow_pickle=False)
    os.replace(t,p)

def centers(n,count): return np.linspace(1,n-2,min(n-2,count)).astype(int).tolist()

def load_pairs():
    rows=read_csv(LDV/'selection/verified_pairs.csv'); seen=set(); result=[]
    for r in rows:
        split,key=r['split'],r['id']; w,h,n=int(r['width']),int(r['height']),int(r['gt_frames'])
        if split not in ('train','valid') or not key.isdigit() or (split,key) in seen or n<3 or w%2 or h%2 or n!=int(r['lq_frames']) or r['gt_pix_fmt']!='yuv420p' or r['lq_pix_fmt']!='yuv420p': raise ValueError(f'Bad pair: {r}')
        seen.add((split,key)); paths={k:LDV/f'{split}_{k}'/f'{key}.mkv' for k in ('gt','lq')}
        for k,p in paths.items():
            if not p.is_file() or p.stat().st_size!=int(r[k+'_bytes']): raise ValueError(f'Missing or wrong size {p}')
        result.append(dict(split=split,id=key,name=f'LDVv2_{split}_{key}',w=w,h=h,n=n,paths=paths))
    if len([x for x in result if x['split']=='train'])!=20 or len(result)!=23: raise ValueError('Expected original selection: 20 train + 3 valid')
    return result

@contextmanager
def decoded(r):
    # Native Y values; no RGB conversion, no range remapping, no fps duplication.
    with tempfile.TemporaryDirectory(prefix='ldv_y_',dir=OUT) as tmp:
        arrays={}
        try:
            for k,p in r['paths'].items():
                dst=Path(tmp)/f'{k}.y'
                cmd=['ffmpeg','-nostdin','-v','error','-xerror','-i',str(p),'-map','0:v:0','-an','-sn','-dn','-vf','extractplanes=y','-pix_fmt','gray','-fps_mode','passthrough','-f','rawvideo',str(dst)]
                subprocess.run(cmd,check=True)
                if dst.stat().st_size!=r['n']*r['h']*r['w']: raise ValueError(f'Decoded frame count mismatch: {p}')
                arrays[k]=np.memmap(dst,mode='r',dtype=np.uint8,shape=(r['n'],r['h'],r['w']))
            yield arrays['gt'],arrays['lq']
        finally:
            for a in arrays.values(): a._mmap.close()

def alignment(r,gt,lq):
    ids=np.linspace(2,r['n']-3,min(16,r['n']-4)).astype(int) if r['n']>4 else [1]
    errors={}
    for lag in (-2,-1,0,1,2):
        use=[int(t) for t in ids if 0<=t+lag<r['n']]
        errors[lag]=float(np.mean([np.abs(gt[t].astype(np.float32)-lq[t+lag]).mean() for t in use])) if use else None
    best=min((k for k in errors if errors[k] is not None),key=errors.get)
    zero=errors[0]; flag=(best!=0 and errors[best]<zero*.9 and zero-errors[best]>.25) or zero>30
    return dict(video=r['name'],frames=r['n'],mae_minus2=errors[-2],mae_minus1=errors[-1],mae_zero=zero,mae_plus1=errors[1],mae_plus2=errors[2],best_lag=best,review=int(flag))

def config(rows):
    # Fingerprint all selected input files, scripts and historical protocol.
    old=CACHE/'cache_settings.json'
    settings=json.loads(old.read_text(encoding='utf-8'))
    if settings['tile']!=192 or settings['halo']!=32: raise ValueError('Unexpected old cache tiling')
    files={r['name']:{k:sha(p) for k,p in r['paths'].items()} for r in rows}
    return dict(version=1,frame_count=64,train_tiles=4,seed=42,core=192,halo=32,old_cache_sha=sha(old),source_sha=settings['source_sha256'],files=files,script_sha=sha(Path(__file__)),ffmpeg_version=subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0])

def setup_model(cfg):
    import torch
    import cache_stff_full6 as legacy
    from farr_v2.eval_moc3 import checkpoints, windows
    from farr_v2.data import Sequence
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.backends.cudnn.benchmark=False
    device=torch.device('cuda')
    entries,gt,lq=legacy.inventory(SimpleNamespace(gt_animals=ROOT.parent/'train/18ANIMALS-12_1920x1080_168.yuv',test8_gt=None,test8_start=None))
    model,_,info=checkpoints(device,gt,lq)
    old=json.loads((legacy.OLD/'settings.json').read_text(encoding='utf-8'))
    if info['source_sha256']!=cfg['source_sha'] or info['checkpoints']!=old['checkpoints'] or info['pilot_csv_sha256']!=old['pilot_csv_sha256']: raise ValueError('Historical checkpoint/config mismatch')
    return torch,legacy,model,device,entries,windows,Sequence

def tile_result(seq,t,model,device,outer,inner):
    import torch
    from torch.nn.functional import pad
    clip,_=seq.clip(t,outer); x=torch.from_numpy(clip).unsqueeze(0).to(device)
    h,w=x.shape[-2:]
    if h%32 or w%32: x=pad(x,(0,-w%32,0,-h%32),mode='replicate')
    with torch.no_grad(): base,*_=model.parts(x)
    a=base[0,0][inner].cpu().numpy()
    if not np.isfinite(a).all(): raise ValueError('Nonfinite STFF')
    return np.clip(a,0,1)

def dst_slice(outer,inner):
    return tuple(slice(o.start+i.start,o.start+i.stop) for o,i in zip(outer,inner))

def tiles_for(r,t,win):
    # Rotate shuffled groups across the spatial grid; independent of image content.
    seed=int.from_bytes(hashlib.sha256(f'42:{r["name"]}:{t}'.encode()).digest()[:8],'big')
    return sorted(random.Random(seed).sample(range(len(win)),4))

def valid_cache(bp,gp,truth):
    if not (bp.is_file() and gp.is_file()): return False
    b=np.load(bp,allow_pickle=False); g=np.load(gp,allow_pickle=False)
    if b.shape!=truth.shape or b.dtype!=np.float32 or g.dtype!=np.float32 or not np.isfinite(b).all() or b.min()<0 or b.max()>1 or not np.array_equal(g,truth): raise ValueError(f'Invalid cache pair: {bp}')
    return True

def records_for(r,t,win):
    if r['split']=='train':
        for idx in tiles_for(r,t,win):
            dst=dst_slice(*win[idx]); yield f'{t:06d}_tile{idx:02d}',idx,dst
    else: yield f'{t:06d}',None,(slice(0,r['h']),slice(0,r['w']))

def paths(r,key):
    folder=OUT/r['split']/r['name']; return folder/'stff_y'/f'{key}.npy',folder/'raw_y'/f'{key}.npy'

def psnr(a,b): return float(-10*np.log10(max(np.mean((a.astype(np.float64)-b)**2),1e-16)))

def check(rows,cfg):
    reports=[]
    for r in rows:
        with decoded(r) as (gt,lq): rep=alignment(r,gt,lq)
        reports.append(rep); print(f'ALIGN {r["name"]}: MAE={rep["mae_zero"]:.3f} best_lag={rep["best_lag"]} review={rep["review"]}',flush=True)
    write_csv(OUT/'alignment.csv',reports)
    if any(x['review'] for x in reports): raise RuntimeError('Alignment heuristic flagged a pair; inspect alignment.csv before proceeding')
    torch,legacy,model,dev,entries,windows,Sequence=setup_model(cfg)
    seq=entries[0][1]; t=1
    old=np.load(CACHE/'train'/seq.name/'stff_y'/f'{t:06d}.npy',allow_pickle=False)
    full=legacy.infer(seq,t,model,dev); truth=seq.gt[t].astype(np.float32)/255
    diff=abs(psnr(full,truth)-psnr(old,truth)); mx=float(np.max(np.abs(full-old)))
    print(f'OLD PARITY: delta={diff:.9f} dB max_pixel={mx:.8g}',flush=True)
    if diff>1e-4 or mx>1e-4: raise RuntimeError('Old cache parity failed')
    for r in [rows[0],rows[-1]]:
        with decoded(r) as (gt,lq):
            seq=Sequence(r['name'],r['split'],r['w'],r['h'],r['n'],gt,lq); t=r['n']//2
            full=legacy.infer(seq,t,model,dev); win=list(windows(r['h'],r['w'],192,32)); mx=0.
            for i in (0,len(win)//2,len(win)-1):
                a=tile_result(seq,t,model,dev,*win[i]); b=full[dst_slice(*win[i])]; mx=max(mx,float(np.max(np.abs(a-b))))
            print(f'TILE PARITY {r["name"]}: max_pixel={mx:.8g}',flush=True)
            if mx>1e-5: raise RuntimeError('Selected tile parity failed')
            del seq
    write_json(OUT/'check_pass.json',cfg)
    print('LDV CHECK PASS: decode, alignment screen and tiled protocol parity',flush=True)

def full(rows,cfg):
    marker=OUT/'check_pass.json'
    if not marker.is_file() or json.loads(marker.read_text(encoding='utf-8'))!=cfg: raise RuntimeError('Run --stage check first with unchanged inputs/code')
    torch,legacy,model,dev,entries,windows,Sequence=setup_model(cfg)
    pending=0
    for r in rows:
        win=list(windows(r['h'],r['w'],192,32))
        for t in centers(r['n'],64):
            for key,idx,dst in records_for(r,t,win):
                if not all(p.is_file() for p in paths(r,key)): pending+=8*math.prod(s.stop-s.start for s in dst)+256
    if shutil.disk_usage(OUT).free<pending+6*GIB: raise RuntimeError('Insufficient disk: pending cache plus 6 GiB reserve')
    train=[]; val=[]; start=time.perf_counter(); total_tiles=0
    for j,r in enumerate(rows,1):
        win=list(windows(r['h'],r['w'],192,32)); ids=centers(r['n'],64)
        with decoded(r) as (gt,lq):
            seq=Sequence(r['name'],r['split'],r['w'],r['h'],r['n'],gt,lq)
            for i,t in enumerate(ids,1):
                for key,idx,dst in records_for(r,t,win):
                    bp,gp=paths(r,key); truth=gt[t][dst].astype(np.float32)/255
                    if not valid_cache(bp,gp,truth):
                        b=legacy.infer(seq,t,model,dev) if idx is None else tile_result(seq,t,model,dev,*win[idx]); total_tiles+=len(win) if idx is None else 1
                        save_npy(bp,b); save_npy(gp,truth)
                    target=train if r['split']=='train' else val
                    target.append(dict(video=r['name'],frame=key,base=bp.relative_to(CACHE).as_posix(),gt=gp.relative_to(CACHE).as_posix()))
                if i==1 or i%8==0 or i==len(ids): print(f'{j}/{len(rows)} {r["name"]} {i}/{len(ids)} center={t} new_tiles={total_tiles} elapsed_min={(time.perf_counter()-start)/60:.1f}',flush=True)
            del seq
    oldtrain=read_csv(CACHE/'manifests/full6/train.csv'); oldval=read_csv(CACHE/'manifests/full6/paris_full.csv')
    if len(oldtrain)!=937 or len(oldval)!=1063: raise ValueError('Unexpected Full6 manifest')
    if len(train)!=5120 or len(val)!=192: raise ValueError('Unexpected LDV row count')
    for r in oldtrain+oldval:
        if not all((CACHE/r[k]).is_file() for k in ('base','gt')): raise ValueError(f'Missing Full6 cache: {r}')
    ten=set(random.Random(42).sample(sorted(set(x['video'] for x in train)),10))
    m=OUT/'manifests'; write_csv(m/'train25.csv',oldtrain+train); write_csv(m/'train15.csv',oldtrain+[r for r in train if r['video'] in ten]); write_csv(m/'ldv_train_tiles.csv',train); write_csv(m/'ldv_val64.csv',val); write_csv(m/'val4.csv',oldval+val)
    print(f'LDV CACHE PASS: 1280 train centers / {len(train)} tile pairs; {len(val)} whole val frames; train25={len(oldtrain+train)} rows, val4={len(oldval+val)} rows',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stage',required=True,choices=['check','full']); a=p.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    rows=load_pairs(); cfg=config(rows)
    # Prevent stale cache reuse with different inputs, code or old model.
    meta=OUT/'settings.json'
    if meta.exists() and json.loads(meta.read_text(encoding='utf-8'))!=cfg: raise RuntimeError('LDV cache settings changed; preserve old output and investigate')
    if not meta.exists():
        if any(OUT.iterdir()): raise RuntimeError('Nonempty LDV cache without settings')
        write_json(meta,cfg)
    if a.stage=='check': check(rows,cfg)
    else: full(rows,cfg)

if __name__=='__main__': main()
