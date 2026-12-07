"""D7.0/D7.1 training with immutable, checksummed checkpoints and resume.
Uses existing data.py and run_moc3.py, not STFF inference. Trusted local/Drive files only.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, random, shutil, time, tempfile
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.nn import functional as F
from data import BalancedCrops, pair, read_manifest
from run import check_disjoint, seed_everything, tiled_forward
from run_moc3 import evaluate
from d7_model import DeepPostCNN


def strict():
    if hasattr(torch.backends, 'fp32_precision'):
        torch.backends.fp32_precision = 'ieee'
        torch.backends.cudnn.fp32_precision = 'ieee'
        torch.backends.cudnn.conv.fp32_precision = 'ieee'
        torch.backends.cuda.matmul.fp32_precision = 'ieee'
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_atomic(p, content):
    p = Path(p)
    tmp = p.with_name(p.name+'.tmp')
    tmp.write_text(content, encoding='utf-8')
    os.replace(tmp,p)


def verified(p):
    marker = p.with_suffix('.sha256')
    try:
        return p.is_file() and marker.is_file() and sha(p)==marker.read_text().strip()
    except OSError:
        return False


def save(p, state):
    # Keep previous numbered files intact. Publish the checksum last.
    if verified(p):
        raise FileExistsError(f'Valid checkpoint already exists: {p}')
    marker = p.with_suffix('.sha256')
    marker.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as td:
        local = Path(td)/p.name
        torch.save(state, local)
        digest = sha(local)
        tmp = p.with_name(p.name+'.tmp')
        shutil.copyfile(local, tmp)
        if sha(tmp) != digest:
            raise IOError(f'Checkpoint copy failed: {tmp}')
        os.replace(tmp,p)
        write_atomic(marker,digest+'\n')
    print(f'CHECKPOINT SAVED: {p} | sha256 verified',flush=True)


def latest(out):
    for p in sorted(out.glob('step_*.pt'), reverse=True):
        if verified(p):
            return p
        print('Skipping incomplete/corrupt checkpoint:',p.name,flush=True)
    raise RuntimeError('No valid checkpoint available for resume')


class Crops(BalancedCrops):
    halo=10
    def draw(self):
        video=self.rng.choice(self.videos)
        row=self.rng.choice(self.group[video])
        x,y=pair(row)
        h,w=x.shape; c,k=self.crop,self.halo
        if min(h,w)<c+2*k:
            raise ValueError(f'{video}/{row["frame"]}: need >= {c+2*k}px per side; got {x.shape}')
        # Same draws as P2 except ROI margin changes from 3 to 10.
        t=min(max(self.rng.randrange(h-c+1),k),h-c-k)
        l=min(max(self.rng.randrange(w-c+1),k),w-c-k)
        return (torch.from_numpy(np.ascontiguousarray(x[t-k:t+c+k,l-k:l+c+k])).unsqueeze(0),
                torch.from_numpy(np.ascontiguousarray(y[t:t+c,l:l+c])).unsqueeze(0))


def loss_roi(model, x, y):
    k=model.halo
    pred=model(x)[...,k:-k,k:-k]
    if pred.shape != y.shape:
        raise ValueError(f'ROI mismatch {pred.shape} vs {y.shape}')
    return F.mse_loss(pred,y)


def count(m):
    return sum(p.numel() for p in m.parameters())


def smoke(device):
    seed_everything(42)
    for c,n in [(32,74593),(64,296641)]:
        m=DeepPostCNN(c).to(device)
        assert count(m)==n
        x=torch.rand(1,1,100,104,device=device)
        with torch.no_grad():
            assert torch.equal(m(x),x)
            m.out.weight.normal_(0,.003)
            m.out.bias.fill_(.01)
            full=m(x)[...,15:79,17:81]
            patch=m(x[...,5:89,7:91])[...,10:-10,10:-10]
            torch.testing.assert_close(full,patch,atol=1e-6,rtol=1e-5)
            a=x[0,0].cpu().numpy()
            b=tiled_forward(m,a,device,tile=43)
            np.testing.assert_allclose(b,m(x)[0,0].cpu().numpy(),atol=1e-6,rtol=1e-5)
        loss_roi(m,x[...,5:89,7:91],x[...,15:79,17:81]).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        print(f'D7 SMOKE PASS: channels={c}, params={n}, halo=10, identity/ROI/tile/gradient',flush=True)


def rng_state(ds):
    ns=np.random.get_state()
    return dict(sampler=ds.rng.getstate(),python=random.getstate(),
                numpy=(ns[0],ns[1].tolist(),ns[2],ns[3],ns[4]),
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(s,ds,device):
    ds.rng.setstate(s['sampler']); random.setstate(s['python'])
    n=s['numpy']; np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(s['torch'])
    if device.type=='cuda':
        if len(s['cuda'])!=torch.cuda.device_count():
            raise RuntimeError('CUDA device count changed; exact resume not supported')
        torch.cuda.set_rng_state_all(s['cuda'])


def log_csv(out, history):
    if not history: return
    p=out/'training_log.csv'; tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
    os.replace(tmp,p)


def train(a):
    seed_everything(a.seed)
    dev=torch.device(a.device)
    a.out.mkdir(parents=True,exist_ok=True)
    src=Path(__file__).resolve().parent
    config=dict(variant='D7-deep-residual',mode=a.mode,channels=a.channels,halo=10,crop=a.crop,
                batch=a.batch,lr=a.lr,seed=a.seed,steps=a.steps,save_every=a.save_every,
                fixed_crops=a.fixed_crops,tile=a.tile,train_sha256=sha(a.train),
                val_sha256=sha(a.val) if a.val else None,device_type=dev.type,
                code_sha256={n:sha(src/n) for n in ['d7_train.py','d7_model.py','data.py','run.py','run_moc3.py']},
                protocol='MOC3 clipped pooled SSE; shave=0; balanced video sampling; FP32 deterministic; Adam constant LR')
    env=dict(torch=str(torch.__version__),cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(dev) if dev.type=='cuda' else 'cpu')
    rows=read_manifest(a.train,a.data_root); val=read_manifest(a.val,a.data_root) if a.val else []
    check_disjoint(rows,val,[])
    if a.mode=='main' and not val: raise ValueError('main requires --val')
    if a.mode=='overfit' and val: raise ValueError('overfit uses fixed train crops only')
    m=DeepPostCNN(a.channels).to(dev); opt=torch.optim.Adam(m.parameters(),lr=a.lr)
    ds=Crops(rows,a.crop,a.seed)
    xf=yf=None
    if a.mode=='overfit':
        fixed=[ds.draw() for _ in range(a.fixed_crops)]
        xf=torch.stack([x for x,y in fixed]).to(dev); yf=torch.stack([y for x,y in fixed]).to(dev)
    start=0; history=[]; best=None; best_step=None
    if a.resume:
        p=latest(a.out); cp=torch.load(p,map_location='cpu',weights_only=True)
        if cp['config']!=config: raise ValueError('Resume config/code/manifest changed; use new run directory')
        if cp['environment']!=env: print('WARNING: GPU/library environment changed; bitwise replay not guaranteed',flush=True)
        m.load_state_dict(cp['model']); opt.load_state_dict(cp['optimizer']); restore_rng(cp['rng'],ds,dev)
        start=cp['step']+1; history=cp['history']; best=cp['best_score']; best_step=cp['best_step']
        print(f'RESUME PASS: {p.name}, next_step={start}',flush=True)
        log_csv(a.out,history)
    else:
        if any(a.out.iterdir()): raise FileExistsError('Use empty --out for fresh run, or --resume')
        write_atomic(a.out/'config.json',json.dumps(config,indent=2))
        write_atomic(a.out/'environment.json',json.dumps(env,indent=2))
    print(f'Train rows={len(rows)}, videos={len(ds.videos)}, val frames={len(val)}, params={count(m)}, input={a.crop+20}, ROI={a.crop}',flush=True)
    end=min(a.steps,a.stop_after) if a.stop_after is not None else a.steps
    if end<start:
        if start==a.steps+1: print('RUN ALREADY COMPLETE'); return
        raise ValueError('stop-after precedes next step')
    for step in range(start,end+1):
        loss=None
        if step:
            m.train()
            if xf is not None:
                ids=torch.randint(a.fixed_crops,(a.batch,),device=dev); x,y=xf[ids],yf[ids]
            else:
                x,y=ds.batch(a.batch); x,y=x.to(dev),y.to(dev)
            l=loss_roi(m,x,y)
            if not torch.isfinite(l): raise RuntimeError(f'Nonfinite loss at {step}')
            opt.zero_grad(set_to_none=True); l.backward(); opt.step(); loss=l.item()
        metric=delta=None
        # Validation cadence independent from interruption/save cadence.
        do_eval=(step==0 or step==a.steps or (a.mode=='overfit' and step%100==0)
                 or (a.mode=='main' and (step==300 or step%1000==0)))
        if do_eval:
            if xf is not None:
                m.eval()
                with torch.no_grad(): metric=loss_roi(m,xf,yf).item()
                print(f'FIXED MSE step={step}: {metric:.10f}',flush=True)
                score=-metric
            else:
                result=evaluate(val,m,dev,tile=a.tile,shave=0,clip=True,
                                output_csv=a.out/f'val_step_{step:06d}.csv',verbose=True)
                metric=result['_all_frames']['cnn_psnr_y']; delta=result['_all_frames']['delta_psnr_y']; score=metric
            if best is None or score>best: best,best_step=score,step
        if step%50==0 or do_eval:
            print(f'step={step} loss={loss}',flush=True)
            history.append(dict(step=step,train_loss=loss,fixed_mse=metric if xf is not None else None,
                                val_psnr_y=metric if xf is None else None,val_delta_db=delta))
        if do_eval or step%a.save_every==0 or step==end:
            state=dict(model=m.state_dict(),optimizer=opt.state_dict(),scheduler=None,step=step,
                       rng=rng_state(ds),best_score=best,best_step=best_step,history=history,
                       config=config,environment=env)
            save(a.out/f'step_{step:06d}.pt',state)
            log_csv(a.out,history)
            write_atomic(a.out/'best_step.txt',str(best_step)+'\n')
    print(f'RUN {"COMPLETE" if end==a.steps else "PAUSED"}: step={end}, best_step={best_step}',flush=True)


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('smoke'); s.add_argument('--device',default='cuda')
    t=sub.add_parser('train')
    for n in ('data-root','train','val','out'):
        t.add_argument('--'+n,type=Path,required=n!='val')
    t.add_argument('--mode',choices=['overfit','main'],required=True)
    for n,d in [('channels',32),('crop',64),('batch',8),('seed',42),('steps',10000),('save-every',500),('fixed-crops',16),('tile',256)]:
        t.add_argument('--'+n,type=int,default=d)
    t.add_argument('--lr',type=float,default=1e-4); t.add_argument('--device',default='cuda')
    t.add_argument('--stop-after',type=int); t.add_argument('--resume',action='store_true')
    a=p.parse_args(); strict()
    if a.cmd=='smoke': smoke(torch.device(a.device))
    else:
        if a.channels not in (32,64) or min(a.crop,a.batch,a.steps,a.save_every,a.fixed_crops,a.tile)<=0 or a.lr<=0: p.error('Invalid training parameters')
        train(a)
if __name__=='__main__': main()
