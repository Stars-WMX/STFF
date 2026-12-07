"""Use starter training unchanged, with MOC3 pooled-SSE and clipped evaluation."""
import csv, json, sys, time
from collections import defaultdict
import numpy as np
import torch
import run as starter
from data import pair


def score(sse,pixels):
    return float(-10*np.log10(max(sse/pixels,1e-16)))


def evaluate(rows,model,device,tile=256,shave=0,clip=False,output_csv=None,verbose=True):
    if shave!=0: raise ValueError('MOC3 requires shave=0')
    if model is not None: model.eval()
    frames=[]; groups=defaultdict(list)
    for row in rows:
        s,gt=pair(row); start=time.perf_counter()
        with torch.inference_mode():
            pred=s if model is None else starter.tiled_forward(model,s,device,tile)
        if device.type=='cuda': torch.cuda.synchronize(device)
        ms=(time.perf_counter()-start)*1000 if model is not None else 0.
        if not np.isfinite(pred).all(): raise ValueError('Nonfinite CNN prediction')
        b=float(np.square(np.clip(s,0,1).astype(np.float64)-gt).sum())
        e=float(np.square(np.clip(pred,0,1).astype(np.float64)-gt).sum())
        n=gt.size; bp=score(b,n); ep=score(e,n)
        r=dict(video=row['video'],frame=row['frame'],pixels=n,baseline_sse=b,cnn_sse=e,psnr_baseline=bp,psnr_cnn=ep,delta_db=ep-bp,cnn_ms_frame=ms)
        frames.append(r); groups[row['video']].append(r)
    def aggregate(items):
        n=sum(r['pixels'] for r in items); b=score(sum(r['baseline_sse'] for r in items),n); e=score(sum(r['cnn_sse'] for r in items),n)
        return dict(n_frames=len(items),baseline_psnr_y=b,cnn_psnr_y=e,delta_psnr_y=e-b,positive_frames=sum(r['delta_db']>1e-8 for r in items),negative_frames=sum(r['delta_db']< -1e-8 for r in items),mean_cnn_ms_frame=float(np.mean([r['cnn_ms_frame'] for r in items])),mean_frame_psnr_baseline=float(np.mean([r['psnr_baseline'] for r in items])),mean_frame_psnr_cnn=float(np.mean([r['psnr_cnn'] for r in items])))
    summary={k:aggregate(v) for k,v in sorted(groups.items())}; summary['_all_frames']=aggregate(frames)
    if output_csv:
        output_csv.parent.mkdir(parents=True,exist_ok=True)
        with output_csv.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(frames[0])); w.writeheader(); w.writerows(frames)
        output_csv.with_suffix('.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if verbose:
        print('MOC3 pooled-SSE | video | frames | baseline | CNN | delta dB')
        for k,r in summary.items(): print(f'{k:42} {r["n_frames"]:5d} {r["baseline_psnr_y"]:.8f} {r["cnn_psnr_y"]:.8f} {r["delta_psnr_y"]:+.8f}')
    return summary

if __name__=='__main__':
    starter.evaluate=evaluate
    if len(sys.argv)>1 and sys.argv[1] in ('train','evaluate') and '--clip' not in sys.argv:
        sys.argv.append('--clip')
    starter.main()
