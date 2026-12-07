"""Finish six MOC3 sequences without Animals inference; keep existing cache and metadata."""
import argparse, csv, json, math, os, sys, time, shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn.functional import pad
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Important: original 'model' package must precede starter/model.py.
sys.path.insert(0, str(ROOT))
from farr_v2.eval_moc3_all import inventory
from farr_v2.eval_moc3 import checkpoints, windows
from farr_v2.data import centers
from farr_v2.metrics import psnr
from farr_v2.run import fingerprint
OLD = ROOT / 'exp/v2_20261120_130356/moc3_all_full_tile192_6f297b6f413598ab'
ROLE = {'pilot_train':'train','pilot_validation':'val','extra_validation':'probe'}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def atomic_npy(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.save(f, array, allow_pickle=False)
    os.replace(tmp, path)


@torch.no_grad()
def infer(seq, t, model, device):
    s = np.empty((seq.height, seq.width), np.float32)
    for outer, inner in windows(seq.height, seq.width, 192, 32):
        clip, _ = seq.clip(t, outer)
        x = torch.from_numpy(clip).unsqueeze(0).to(device)
        h,w = x.shape[-2:]
        if h % 32 or w % 32:
            x = pad(x, (0,-w%32,0,-h%32), mode='replicate')
        # Identical forward path to eval_moc3_all.measure. Never use A2/gate output.
        base, _, _, _, _ = model.parts(x)
        ys,xs = outer; iy,ix = inner
        dst = (slice(ys.start+iy.start, ys.start+iy.stop), slice(xs.start+ix.start, xs.start+ix.stop))
        s[dst] = base[0,0][inner].cpu().numpy()
    if not np.isfinite(s).all():
        raise ValueError(f'Nonfinite STFF output {seq.name}/{t}')
    return np.clip(s, 0, 1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['full'], default='full')
    p.add_argument('--out', type=Path, default=HERE/'data/qp37_moc3')
    p.add_argument('--tol',type=float, default=1e-4,help='Maximum absolute per-frame PSNR difference from MOC3')
    a=p.parse_args(); out=a.out.resolve()
    if a.tol <= 0: p.error('positive tolerance required')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.backends.cudnn.benchmark=False
    device=torch.device('cuda')
    old_config=json.loads((OLD/'settings.json').read_text(encoding='utf-8'))
    if old_config['tile'] != 192 or old_config['halo'] != 32: raise ValueError('Unexpected MOC3 tile settings')
    old_videos={v['name']:v for v in old_config['sequences']}
    entries, gt, lq=inventory(SimpleNamespace(gt_animals=ROOT.parent/'train/18ANIMALS-12_1920x1080_168.yuv',test8_gt=None,test8_start=None))
    old={}
    with (OLD/'frames.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['method']=='STFF':
                key=(r['sequence'],int(r['frame']))
                if key in old: raise ValueError(f'Duplicate baseline {key}')
                old[key]=(float(r['sse']),int(r['pixels']))
    model, _, config=checkpoints(device,gt,lq)
    if config['source_sha256'] != old_config['source_sha256'] or config['pilot_csv_sha256'] != old_config['pilot_csv_sha256']:
        raise ValueError('Old source/manifest fingerprints differ')
    if config['checkpoints'] != old_config['checkpoints']:
        raise ValueError('Old gate checkpoint metadata differs; investigate before continuing')
    videos=[]
    for role,seq,raw,compressed in entries:
        ids=centers(seq.frames,seq.frames-2)
        v=old_videos[seq.name]
        if v['role'] != role or ids != v['frame_ids'] or ids != sorted(t for name,t in old if name==seq.name):
            raise ValueError(f'Historical frame IDs differ: {seq.name}')
        if fingerprint(raw)!=v['gt_sha256'] or fingerprint(compressed)!=v['lq_sha256']:
            raise ValueError(f'YUV fingerprint changed: {seq.name}')
        videos.append({'name':seq.name,'role':role,'width':seq.width,'height':seq.height,'frame_ids':ids,'gt_sha256':v['gt_sha256'],'lq_sha256':v['lq_sha256']})
    meta={'format':1,'tile':192,'halo':32,'clip_base':True,'dtype':'float32','source_sha256':config['source_sha256'],'old_frames_sha256':fingerprint(OLD/'frames.csv'),'videos':videos}
    out.mkdir(parents=True,exist_ok=True)
    meta_path=out/'cache_settings.json'
    if meta_path.exists():
        if json.loads(meta_path.read_text(encoding='utf-8'))!=meta: raise ValueError('Cache configuration changed; use a fresh --out folder')
    else:
        if any(out.iterdir()): raise ValueError('Nonempty cache without metadata')
        meta_path.write_text(json.dumps(meta,indent=2),encoding='utf-8')
    # Preserve the original seven-video cache metadata and fingerprints.
    # Only omit Animals from inference and from the new six-video manifests.
    selected=[(entry,v) for entry,v in zip(entries,videos) if entry[0]!='extra_validation']
    if len(selected)!=6: raise ValueError('Expected exactly six sequences')
    pending=0
    for (role,seq,_,_),v in selected:
        ids=v['frame_ids'] if a.stage=='full' else centers(seq.frames,3)
        for t in ids:
            folder=out/ROLE[role]/seq.name
            if not all((folder/k/f'{t:06d}.npy').is_file() for k in ('stff_y','raw_y')): pending+=seq.width*seq.height*8+256
    if shutil.disk_usage(out).free < pending+512*2**20: raise RuntimeError('Insufficient free storage for cache')
    audits=[]; manifests={k:[] for k in ('train','paris_full','paris32','all')}
    for (role,seq,_,_),v in selected:
        ids=v['frame_ids'] if a.stage=='full' else centers(seq.frames,3)
        uniform=set(centers(seq.frames,32)); total=0.; ref_total=0.; pixels=0
        folder=out/ROLE[role]/seq.name
        for i,t in enumerate(ids,1):
            start=time.perf_counter()
            bp=folder/'stff_y'/f'{t:06d}.npy'; gp=folder/'raw_y'/f'{t:06d}.npy'
            truth=seq.gt[t].astype(np.float32)/255.0
            cached=bp.is_file() and gp.is_file()
            if cached:
                base=np.load(bp,allow_pickle=False); saved=np.load(gp,allow_pickle=False)
                if base.dtype!=np.float32 or base.shape!=truth.shape or not np.isfinite(base).all() or base.min()<0 or base.max()>1 or not np.array_equal(saved,truth):
                    raise ValueError(f'Invalid cached pair {seq.name}/{t}')
            else:
                base=infer(seq,t,model,device)
            sse=float(np.square(base.astype(np.float64)-truth).sum()); ref,n=old[(seq.name,t)]
            if n!=truth.size: raise ValueError(f'Pixel count mismatch {seq.name}/{t}')
            diff=psnr(sse,n)-psnr(ref,n)
            if abs(diff)>a.tol:
                raise RuntimeError(f'PARITY FAIL {seq.name}/{t}: {diff:+.9f} dB; stop before training')
            if not cached:
                atomic_npy(bp,base); atomic_npy(gp,truth)
            total+=sse; ref_total+=ref; pixels+=n
            audits.append(dict(role=role,sequence=seq.name,frame=t,pixels=n,sse=sse,old_sse=ref,psnr_y=psnr(sse,n),old_psnr_y=psnr(ref,n),difference_db=diff,cache_reused=int(cached),seconds=round(time.perf_counter()-start,3)))
            row=dict(video=seq.name,frame=f'{t:06d}',base=bp.relative_to(out).as_posix(),gt=gp.relative_to(out).as_posix())
            manifests['all'].append(row)
            key={'pilot_train':'train','pilot_validation':'paris_full','extra_validation':'animals_full'}[role]; manifests[key].append(row)
            if t in uniform and role!='pilot_train': manifests['paris32' if role=='pilot_validation' else 'animals32'].append(row)
            if i==1 or i%10==0 or i==len(ids): print(f'{seq.name} {i}/{len(ids)} t={t} parity={diff:+.8f} dB reused={cached}',flush=True)
        print(f'SEQUENCE {seq.name}: {len(ids)} frames, pooled PSNR={psnr(total,pixels):.8f}, old={psnr(ref_total,pixels):.8f}',flush=True)
    write_csv(out/'audit_full6.csv',audits)
    if a.stage=='full':
        expected={'train':937,'paris_full':1063,'paris32':32,'all':2000}
        for key,rows in manifests.items():
            if len(rows)!=expected[key]: raise ValueError(f'Manifest {key}: {len(rows)} != {expected[key]}')
            write_csv(out/'manifests'/'full6'/f'{key}.csv',rows)
    print(f'CACHE FULL6 PASS: {len(audits)} frames, max |difference|={max(abs(r["difference_db"]) for r in audits):.9f} dB; {out}',flush=True)

if __name__=='__main__': main()
