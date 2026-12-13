#!/usr/bin/env python3
"""Preserve external train/val/test assignments and prepare mesh experiments."""
import argparse, collections, csv, hashlib, json, math, os, shutil
from pathlib import Path

SPLITS={'train','val','test'}
def read(path):
    path=Path(path)
    if path.suffix=='.csv':
        with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    with path.open() as f:return [json.loads(x) for x in f if x.strip()]
def write(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in rows))
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def require_new(p):
    if p.exists():raise ValueError(f'Output exists; choose a new run directory: {p}')
def prepare(a):
    source=Path(a.splits).resolve();out=Path(a.out).resolve();require_new(out)
    files=[source] if source.is_file() else sorted(p for p in source.iterdir() if p.suffix in ('.jsonl','.csv') and p.stem in SPLITS)
    if not files:raise ValueError('Expected split JSONL/CSV or a folder containing train/test/val.jsonl or .csv')
    rows=[];ids=set();owners={};warnings=[]
    for f in files:
        for r in read(f):
            split=r.get('split') or f.stem
            if split=='validation':split='val'
            if split not in SPLITS:raise ValueError(f'Invalid split {split!r}')
            dataset=r.get('dataset_id') or a.dataset_id
            clip=r.get('clip_id');rel=r.get('image_path') or r.get('video_path') or r.get('path')
            if not dataset or not clip or not rel:raise ValueError('Each row needs dataset_id, clip_id and image_path/video_path/path')
            path=(Path(a.data_root)/rel).resolve()
            if not path.is_file():raise ValueError(f'Missing media: {path}')
            media='image' if path.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'} else 'video'
            uid=str(r.get('sample_id') or hashlib.sha256(f'{dataset}\0{clip}\0{rel}'.encode()).hexdigest()[:24])
            if uid in ids:raise ValueError(f'Duplicate sample_id: {uid}')
            ids.add(uid)
            subject=r.get('subject_id') or r.get('actor_id')
            # Group all views of a recording if recording_id is supplied.
            groups=[('clip',str(dataset),str(clip)),('path',str(path))]
            if r.get('recording_id'):groups.append(('recording',str(dataset),str(r['recording_id'])))
            if subject:groups.append(('subject',str(dataset),str(subject)))
            else:warnings.append(f'{uid}: no subject identity; subject independence cannot be checked')
            sha=r.get('video_sha256') or r.get('sha256')
            if a.hash_media:sha=digest(path)
            if sha:groups.append(('content',sha))
            for key in groups:
                if key in owners and owners[key]!=split:raise ValueError(f'Cross-split leakage: {key} in {owners[key]} and {split}')
                owners[key]=split
            rows.append({**r,'sample_id':uid,'dataset_id':dataset,'clip_id':clip,'subject_id':subject,'split':split,'media_type':media,'media_path':os.path.relpath(path,Path(a.data_root).resolve()),'activity':r.get('activity',r.get('label','unknown')),'occlusion':r.get('occlusion','unknown'),'sha256':sha})
    counts=collections.Counter(r['split'] for r in rows)
    if not counts['train'] or not counts['test']:raise ValueError('Both train and test must be nonempty')
    if not counts['val']:warnings.append('No validation split: freeze all hyperparameters before test; do not select checkpoints on test.')
    out.mkdir(parents=True)
    for split in sorted(SPLITS):write(out/f'{split}.jsonl',[r for r in rows if r['split']==split])
    summary={'status':'prepared','counts':dict(counts),'by_dataset_split':dict(collections.Counter(f"{r['dataset_id']}/{r['split']}" for r in rows)),'source_files':{str(f):digest(f) for f in files},'media_root_at_preparation':str(Path(a.data_root).resolve()),'warnings':warnings,'policy':'Assignments preserved. No automatic resplitting. Unknown labels retained.'}
    (out/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'out':str(out),'counts':dict(counts),'warnings':len(warnings)},indent=2))
def frames(a):
    rows=read(a.manifest);out=Path(a.out).resolve();require_new(out)
    if len({r['split'] for r in rows})!=1:raise ValueError('Stage exactly one split at a time')
    if a.stride<1:raise ValueError('stride must be positive')
    staged=[];out.mkdir(parents=True);(out/'images').mkdir()
    for r in rows:
        p=Path(a.data_root)/r['media_path']
        if r['media_type']=='image':
            dest=out/'images'/f"{r['sample_id']}{p.suffix.lower()}";shutil.copy2(p,dest)
            staged.append({**r,'frame_id':r['sample_id'],'frame_index':r.get('frame_index',0),'image_path':str(dest.relative_to(out))})
        else:
            import cv2
            cap=cv2.VideoCapture(str(p));i=0;kept=0
            if not cap.isOpened():raise ValueError(f'Cannot open {p}')
            while True:
                ok,img=cap.read()
                if not ok:break
                if i%a.stride==0:
                    uid=f"{r['sample_id']}_{i:08d}";dest=out/'images'/f'{uid}.jpg'
                    if not cv2.imwrite(str(dest),img):raise ValueError(f'Cannot write {dest}')
                    # Clip activity is preserved as clip_activity, not asserted as a frame event label.
                    item={**r,'clip_activity':r['activity'],'frame_id':uid,'frame_index':i,'image_path':str(dest.relative_to(out))}
                    item.pop('keypoints2d',None);item.pop('joints3d_mm',None)
                    staged.append(item);kept+=1
                    if a.max_frames and kept>=a.max_frames:break
                i+=1
            cap.release()
            if not kept:raise ValueError(f'No frames decoded: {p}')
    write(out/'frames.jsonl',staged)
    (out/'sampling.json').write_text(json.dumps({'stride':a.stride,'max_frames_per_clip':a.max_frames,'frames':len(staged),'manifest_sha256':digest(a.manifest)},indent=2))
    print(f'Staged {len(staged)} frames in {out}')
def config(a):
    import yaml
    root=Path(a.project).resolve();frames=Path(a.frames).resolve();rows=read(frames/'frames.jsonl')
    if not rows or len({r['split'] for r in rows})!=1:raise ValueError('Expected one nonempty split')
    if not Path(a.checkpoint).is_file():raise ValueError('Supply a real downloaded/trained ADHMR generator checkpoint')
    cfg=yaml.safe_load((root/'external/ADHMR/ADHMR/config/infer/local-image.yaml').read_text())
    cfg['inference'].update(img_dir=str(frames/'images'),out_dir=str(Path(a.output).resolve()),render=False)
    cfg['training']['scorenet']['test_path']=str(Path(a.checkpoint).resolve())
    cfg['sampling']['multihypo_n']=a.hypotheses;cfg['sampling']['batch_size']=1
    target=Path(a.config).resolve();require_new(target);target.parent.mkdir(parents=True,exist_ok=True);target.write_text(yaml.safe_dump(cfg,sort_keys=False))
    print(f'Config written: {target}\nRun from external/ADHMR/ADHMR with torchrun --standalone --nproc_per_node=1 main/main.py --config CONFIG --exp experiment/split-inference --doc SPLIT --inference')
def summarize(a):
    expected=read(a.manifest);pred=read(a.predictions);byid={}
    for r in pred:
        key=r['frame_id']
        if key in byid:raise ValueError(f'Duplicate frame result {key}; aggregate detections to one frame record first')
        byid[key]=r
    ids={r['frame_id'] for r in expected}
    if set(byid)-ids:raise ValueError('Predictions contain frames outside the requested split')
    groups={}
    for r in expected:
        p=byid.get(r['frame_id'],{});ok=p.get('status')=='ok'
        keys=['overall',f"dataset/{r['dataset_id']}",f"activity/{r['activity']}",f"occlusion/{r['occlusion']}"]
        for key in keys:
            g=groups.setdefault(key,{'expected':0,'success':0,'missing':0,'failed':0})
            g['expected']+=1;g['success']+=int(ok);g['missing']+=int(not p);g['failed']+=int(bool(p) and not ok)
    for g in groups.values():g['success_rate']=g['success']/g['expected']
    result={'groups':groups,'accuracy_metrics':None,'note':'Coverage is not 3D accuracy. Compute MPJPE/PVE only with aligned, independent 3D ground truth; fall/ADL labels are not mesh ground truth.'}
    target=Path(a.out);require_new(target);target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    q=s.add_parser('prepare');q.add_argument('--splits',required=True);q.add_argument('--data-root',required=True);q.add_argument('--dataset-id');q.add_argument('--out',required=True);q.add_argument('--hash-media',action='store_true');q.set_defaults(fn=prepare)
    q=s.add_parser('frames');q.add_argument('--manifest',required=True);q.add_argument('--data-root',required=True);q.add_argument('--out',required=True);q.add_argument('--stride',type=int,default=30);q.add_argument('--max-frames',type=int,default=0);q.set_defaults(fn=frames)
    q=s.add_parser('adhmr-config');q.add_argument('--project',required=True);q.add_argument('--frames',required=True);q.add_argument('--checkpoint',required=True);q.add_argument('--config',required=True);q.add_argument('--output',required=True);q.add_argument('--hypotheses',type=int,default=10);q.set_defaults(fn=config)
    q=s.add_parser('report');q.add_argument('--manifest',required=True);q.add_argument('--predictions',required=True);q.add_argument('--out',required=True);q.set_defaults(fn=summarize)
    a=p.parse_args()
    try:a.fn(a)
    except (ValueError,OSError,KeyError) as e:p.exit(2,str(e)+'\n')
if __name__=='__main__':main()
