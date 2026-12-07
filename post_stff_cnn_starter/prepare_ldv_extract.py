"""Select and extract paired LDVv2 MKVs, without re-encoding or changing Full6."""
import argparse, csv, json, math, random, shutil, subprocess, tempfile, zipfile, zlib
from fractions import Fraction
from pathlib import Path, PurePosixPath

GIB = 1024**3
FIELDS = ['split','id','gt_member','lq_member','width','height','tiles','lq_pix_fmt','gt_bytes','lq_bytes','fps','gt_frames','lq_frames','gt_pix_fmt','gt_path','lq_path']

def index(z):
    out = {}
    for info in z.infolist():
        p = PurePosixPath(info.filename.replace('\\','/'))
        if info.is_dir() or p.suffix.lower() != '.mkv' or '__MACOSX' in p.parts: continue
        key = p.stem.casefold()
        if key in out: raise ValueError(f'Duplicate video ID in {z.filename}: {key}')
        out[key] = info
    return out

def probe(p, count=False):
    cmd = ['ffprobe','-v','error','-select_streams','v:0']
    if count: cmd += ['-count_frames']
    cmd += ['-show_entries','stream=codec_name,width,height,pix_fmt,avg_frame_rate,r_frame_rate,nb_read_frames,nb_frames,color_range,color_space','-of','json',str(p)]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout)['streams']
    if len(streams) != 1: raise ValueError(f'No video stream: {p}')
    return streams[0]

def fps(s):
    for k in ['avg_frame_rate','r_frame_rate']:
        try:
            n = Fraction(s.get(k,'0/1'))
            if n > 0: return n
        except (ValueError, ZeroDivisionError): pass
    raise ValueError('Cannot determine FPS')

def write_csv(p, rows):
    with p.open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)

def archives(root, split):
    return [root/'archives'/f'{split}_{s}_mkv.zip' for s in ['gt','lq']]

def scan(root, split):
    gp,lp = archives(root,split)
    rows=[]
    with zipfile.ZipFile(gp) as g, zipfile.ZipFile(lp) as l, tempfile.TemporaryDirectory(prefix='ldv_scan_',dir=root) as temp:
        gi,li=index(g),index(l)
        common=sorted(gi.keys() & li.keys())
        print(f'{split}: GT={len(gi)} LQ={len(li)} matched={len(common)}',flush=True)
        if gi.keys()!=li.keys():
            print('GT-only:', sorted(gi.keys()-li.keys())[:12]); print('LQ-only:',sorted(li.keys()-gi.keys())[:12])
            raise ValueError('GT/LQ IDs differ. Inspect archive names; no automatic renaming.')
        for i,key in enumerate(common,1):
            p=Path(temp)/'probe.mkv'
            with l.open(li[key]) as src, p.open('wb') as dst: shutil.copyfileobj(src,dst)
            s=probe(p); w,h=int(s['width']),int(s['height'])
            rows.append(dict(split=split,id=key,gt_member=gi[key].filename,lq_member=li[key].filename,width=w,height=h,tiles=math.ceil(w/192)*math.ceil(h/192),lq_pix_fmt=s.get('pix_fmt',''),gt_bytes=gi[key].file_size,lq_bytes=li[key].file_size,fps=str(fps(s))))
            if i%25==0 or i==len(common): print(f'{split}: scanned {i}/{len(common)}',flush=True)
    return rows

def select(rows,n,seed):
    # Restrict to cheapest up to 2*n candidates, randomize reproducibly within that pool.
    pool=sorted(rows,key=lambda r:(r['tiles'],int(r['width'])*int(r['height']),r['id']))[:2*n]
    if len(pool)<n: raise ValueError(f'Only {len(pool)} matched videos for {n} requested')
    return sorted(random.Random(seed).sample(pool,n),key=lambda r:r['id'])

def crc(p):
    c=0
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): c=zlib.crc32(b,c)
    return c & 0xffffffff

def extract_one(z, info, dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if dest.stat().st_size==info.file_size and crc(dest)==info.CRC: return
        raise ValueError(f'Existing file differs; will not overwrite: {dest}')
    tmp=dest.with_suffix(dest.suffix+'.part')
    if tmp.exists(): raise ValueError(f'Partial file exists; remove only this partial file then retry: {tmp}')
    try:
        with z.open(info) as src,tmp.open('xb') as dst: shutil.copyfileobj(src,dst)
        if tmp.stat().st_size!=info.file_size: raise ValueError('Extracted size mismatch')
        tmp.rename(dest)
    finally:
        if tmp.exists(): tmp.unlink()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--ldv',type=Path,default=Path(__file__).resolve().parents[2]/'LDVv2'); p.add_argument('--stage',choices=['plan','extract'],required=True); p.add_argument('--train',type=int,default=20); p.add_argument('--valid',type=int,default=3); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); root=a.ldv.resolve()
    report=root/'selection'; report.mkdir(parents=True,exist_ok=True)
    if not shutil.which('ffprobe'): raise RuntimeError('ffprobe is not on PATH')
    if a.stage=='plan':
        if min(a.train,a.valid)<1: raise ValueError('Counts must be positive')
        tr,va=scan(root,'train'),scan(root,'valid'); write_csv(report/'candidates.csv',tr+va)
        rows=select(tr,a.train,a.seed)+select(va,a.valid,a.seed+1)
        write_csv(report/'selected.csv',rows)
        print(f'PLAN READY: {a.train} train + {a.valid} valid; selected MKV bytes={sum(r["gt_bytes"]+r["lq_bytes"] for r in rows)/GIB:.3f} GiB')
        print(report/'selected.csv'); return
    with (report/'selected.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    if not rows or any(r['split'] not in ['train','valid'] for r in rows): raise ValueError('Invalid selection')
    required=sum(int(r['gt_bytes'])+int(r['lq_bytes']) for r in rows)
    if shutil.disk_usage(root).free < required+5*GIB: raise RuntimeError('Not enough free space for selected MKVs plus 5 GiB reserve (conservative, includes existing files).')
    verified=[]
    for split in ['train','valid']:
        gp,lp=archives(root,split)
        with zipfile.ZipFile(gp) as g,zipfile.ZipFile(lp) as l:
            gi,li=index(g),index(l)
            for r in [x for x in rows if x['split']==split]:
                key=r['id']; gm,lm=gi[key],li[key]
                if gm.filename!=r['gt_member'] or lm.filename!=r['lq_member']: raise ValueError('Archive differs from selection')
                gt=root/f'{split}_gt'/PurePosixPath(gm.filename.replace('\\','/')).name; lq=root/f'{split}_lq'/PurePosixPath(lm.filename.replace('\\','/')).name
                extract_one(g,gm,gt); extract_one(l,lm,lq)
                gs,ls=probe(gt,True),probe(lq,True)
                gn,ln=int(gs['nb_read_frames']),int(ls['nb_read_frames'])
                if (gs['width'],gs['height'])!=(ls['width'],ls['height']) or gn!=ln or gn<3 or fps(gs)!=fps(ls): raise ValueError(f'GT/LQ geometry, frame count or FPS mismatch: {split}/{key}')
                if (ls['width'],ls['height'])!=(int(r['width']),int(r['height'])): raise ValueError('Resolution changed')
                if ls.get('codec_name')!='hevc': raise ValueError(f'LQ is not HEVC: {lq}')
                r.update(gt_frames=gn,lq_frames=ln,gt_pix_fmt=gs.get('pix_fmt',''),lq_pix_fmt=ls.get('pix_fmt',''),gt_path=str(gt),lq_path=str(lq))
                verified.append(r); write_csv(report/'verified_pairs.csv',verified)
                print(f'PAIR OK {split}/{key} {gs["width"]}x{gs["height"]} {gn} frames GT={gs.get("pix_fmt")} LQ={ls.get("pix_fmt")}',flush=True)
    print(f'EXTRACT PASS: {len(verified)} pairs; metadata checks only, not proof of frame content alignment or QP.')

if __name__=='__main__': main()
