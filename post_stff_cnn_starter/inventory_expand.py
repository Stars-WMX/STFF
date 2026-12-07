"""Read-only YUV dataset inventory for Post-STFF CNN; writes CSV reports only."""
import argparse, csv, os, re, shutil
from pathlib import Path

PAT = re.compile(r'^(?P<name>.+?)_(?P<w>\d+)x(?P<h>\d+)_(?P<n>\d+)(?:_.*)?$', re.I)
OLD = {'waterfall_352x288_260','hallmonitor_352x288_300','videosrc001_640x360_150','videosrc009_640x360_150','11skateboarding-10_1920x1080_87','paris_352x288_1065','18animals-12_1920x1080_168'}

def info(p):
    m = PAT.fullmatch(p.stem)
    if not m: return None
    w,h,n = (int(m.group(k)) for k in ('w','h','n'))
    if min(w,h,n)<=0 or w%2 or h%2: return None
    key = f'{m.group("name")}_{w}x{h}_{n}'.lower()
    suffix = p.stem[len(key):].lower()
    parts = {x.lower() for x in p.parent.parts}
    # Never classify enhanced/archived outputs as RAW or compressed inputs.
    if ('results' in parts or 'exp' in parts or 'experiments' in parts or
        'archive' in parts or 'stff' in suffix or 'enhanced' in suffix):
        kind = 'enhanced_or_result'
    elif 'qp37' in parts or re.search(r'(?:^|_)qp_?37(?:_|$)',suffix):
        kind = 'qp37_candidate'
    elif suffix == '' and (parts & {'raw','train','train_108','validation','val','valid','test','test_18'}):
        kind = 'raw_candidate'
    else: kind = 'unknown'
    role = ('test' if parts & {'test','test_18','test_gt','test_lq'} else
            'validation' if parts & {'validation','val','valid','valid_gt','valid_lq'} else
            'train' if parts & {'train','train_108','train_gt','train_lq'} else 'unknown')
    size=p.stat().st_size; expected=w*h*3//2*n
    return dict(key=key,width=w,height=h,frames=n,kind=kind,role=role,bytes=size,expected_yuv420p8_bytes=expected,exact_size=int(size==expected),path=str(p.resolve()))

def write(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        out=csv.DictWriter(f, fieldnames=fields); out.writeheader(); out.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scan-root',type=Path,default=Path(__file__).resolve().parents[2]); p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'dataset_inventory')
    a=p.parse_args(); root=a.scan_root.resolve(); out=a.out.resolve()
    if not root.is_dir(): p.error(f'not a directory: {root}')
    rows=[]; unknown=[]; archives=[]; errors=[]
    for folder, dirs, files in os.walk(root, followlinks=False, onerror=lambda e:errors.append(str(e))):
        dirs[:]=[d for d in dirs if d.lower() not in {'.git','__pycache__','.venv','venv','qp37_moc3'}]
        for d in dirs:
            if d.lower().endswith('.lmdb'): archives.append(dict(kind='lmdb_dir',path=str(Path(folder)/d),bytes=''))
        for name in files:
            f=Path(folder)/name
            try:
                if f.suffix.lower()=='.yuv':
                    item=info(f)
                    if item: rows.append(item)
                    else: unknown.append(dict(path=str(f),bytes=f.stat().st_size))
                elif f.suffix.lower() in {'.zip','.7z','.rar','.mkv','.mp4','.y4m','.lmdb'}:
                    archives.append(dict(kind=f.suffix.lower(),path=str(f),bytes=f.stat().st_size))
            except OSError as e: errors.append(str(e))
    groups={}
    for r in rows: groups.setdefault(r['key'],[]).append(r)
    candidates=[]
    for key,group in sorted(groups.items()):
        raw=[r for r in group if r['kind']=='raw_candidate' and r['exact_size']]
        lq=[r for r in group if r['kind']=='qp37_candidate' and r['exact_size']]
        enhanced=[r for r in group if r['kind']=='enhanced_or_result']
        g=group[0]; roles={r['role'] for r in raw+lq}; role='test' if 'test' in roles else 'validation' if 'validation' in roles else 'train' if roles=={'train'} else 'unknown'
        status=('existing_full6_or_animals' if key in OLD else 'ambiguous' if len(raw)>1 or len(lq)>1 else 'paired_candidate' if len(raw)==len(lq)==1 else 'raw_only' if raw else 'lq_only' if lq else 'needs_review')
        tiles=((g['width']+191)//192)*((g['height']+191)//192)
        sample=min(64,max(0,g['frames']-2))
        candidates.append(dict(key=key,role=role,status=status,width=g['width'],height=g['height'],frames=g['frames'],tiles_per_frame=tiles,sample_frames=sample,estimated_tiles=sample*tiles,cache_pair_mib=round(sample*g['width']*g['height']*8/2**20,2),raw_candidates=len(raw),qp37_candidates=len(lq),enhanced_candidates=len(enhanced),raw_paths=' | '.join(r['path'] for r in raw),qp37_paths=' | '.join(r['path'] for r in lq),enhanced_paths=' | '.join(r['path'] for r in enhanced)))
    candidates.sort(key=lambda r:(r['role']!='train',r['status']!='paired_candidate',r['estimated_tiles'],r['key']))
    out.mkdir(parents=True,exist_ok=True)
    write(out/'yuv_files.csv',['key','width','height','frames','kind','role','bytes','expected_yuv420p8_bytes','exact_size','path'],rows)
    write(out/'candidates.csv',['key','role','status','width','height','frames','tiles_per_frame','sample_frames','estimated_tiles','cache_pair_mib','raw_candidates','qp37_candidates','enhanced_candidates','raw_paths','qp37_paths','enhanced_paths'],candidates)
    write(out/'unparsed_yuv.csv',['path','bytes'],unknown)
    write(out/'other_media.csv',['kind','path','bytes'],archives)
    with (out/'summary.txt').open('w',encoding='utf-8') as f:
        lines=[f'Scan root: {root}',f'Free space: {shutil.disk_usage(root).free/2**30:.2f} GiB',f'Parsed YUV files: {len(rows)}',f'Unparsed YUV files: {len(unknown)}',f'New paired train candidates: {sum(r["role"]=="train" and r["status"]=="paired_candidate" for r in candidates)}',f'New raw-only train candidates: {sum(r["role"]=="train" and r["status"]=="raw_only" for r in candidates)}',f'Scan errors: {len(errors)}', 'Candidate paths and exact file sizes do not prove matching content, frame alignment, bit depth, or encoder settings.',*errors]
        f.write('\n'.join(lines)+'\n'); print('\n'.join(lines))
    print(f'INVENTORY DONE: {out}')
if __name__=='__main__': main()
