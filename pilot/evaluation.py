"""Report coverage first; independent annotated metrics are optional, never invented."""
import math
from collections import defaultdict
from pathlib import Path

from .common import confined, fresh_dir, read_rows, write_json, write_rows


def keypoint_error(predicted,target):
    import numpy as np
    p,t=np.asarray(predicted,dtype=float),np.asarray(target,dtype=float)
    if p.ndim!=2 or p.shape[1]!=2 or t.shape!=(len(p),3):
        raise ValueError('Expected predicted Jx2 and target Jx3 (x,y,visible), same joint order')
    valid=t[:,2]>0
    if not np.isfinite(t[:,2]).all() or not np.isfinite(t[valid,:2]).all() or not np.isfinite(p[valid]).all():
        raise ValueError('Non-finite visible keypoint')
    return float(np.linalg.norm(p[valid]-t[valid,:2],axis=1).mean()) if valid.any() else None


def mask_iou(predicted,target):
    import numpy as np
    p,t=np.asarray(predicted),np.asarray(target)
    if p.shape!=t.shape or p.ndim!=2:
        raise ValueError('Masks must have equal HxW dimensions in original image coordinates')
    p,t=p>0,t>0
    union=np.logical_or(p,t).sum()
    return float(np.logical_and(p,t).sum()/union) if union else None


def summarize(rows):
    success=[r for r in rows if r['status']=='success']
    mean=lambda values: sum(values)/len(values) if values else None
    result={'expected':len(rows),'success':len(success),
            'failure_rate':1-len(success)/len(rows) if rows else None}
    for key in ['fit_render_seconds','keypoint_error_px','silhouette_iou']:
        values=[r[key] for r in success if r.get(key) is not None]
        result[key+'_mean']=mean(values)
        result[key+'_n']=len(values)
    return result


def evaluate(selected_path, results_path, out, annotations=None, predictions=None):
    selected=read_rows(selected_path)
    def unique(rows,key):
        index={r[key]:r for r in rows}
        if len(index)!=len(rows): raise ValueError(f'Duplicate {key}')
        return index
    expected=unique(selected,'sample_id')
    results=unique(read_rows(results_path),'sample_id') if results_path else {}
    if set(results)-set(expected): raise ValueError('Results contain unexpected samples')
    ann=unique(read_rows(annotations),'sample_id') if annotations else {}
    pred=unique(read_rows(predictions),'sample_id') if predictions else {}
    if set(ann)-set(expected) or set(pred)-set(expected):
        raise ValueError('Annotation/prediction has unknown sample ID')
    rows=[]
    for sid,source in expected.items():
        r=results.get(sid,{'sample_id':sid,'status':'not_run'})
        if r['status'] not in {'success','failed','not_run'}:
            raise ValueError('Unknown result status')
        for key in ['actor_id','clip_id','label']:
            if key in r and r[key]!=source[key]: raise ValueError('Result ownership mismatch')
        row={**r,**{k:source[k] for k in ['actor_id','clip_id','label']}}
        if r['status']=='success':
            for key in ['mesh_path','overlay_path']:
                path=confined(Path(results_path).parent,r[key])
                if not path.is_file(): raise ValueError('Success result missing artifact')
            seconds=r.get('fit_render_seconds')
            if seconds is None or not math.isfinite(seconds) or seconds<0:
                raise ValueError('Invalid runtime')
        if sid in ann and sid in pred and r['status']=='success':
            a,p=ann[sid],pred[sid]
            if a.get('source')!='independent_manual':
                raise ValueError('Accuracy metrics require independent_manual annotations, not fitting pseudo-targets')
            if a.get('coordinate_space')!='original_image_pixels' or p.get('coordinate_space')!='original_image_pixels':
                raise ValueError('Metrics require original image pixel coordinates')
            if 'keypoints' in a and 'keypoints' in p:
                if not a.get('joint_names') or a['joint_names']!=p.get('joint_names'):
                    raise ValueError('Explicit matching joint names required')
                row['keypoint_error_px']=keypoint_error(p['keypoints'],a['keypoints'])
            if 'mask_path' in a and 'mask_path' in p:
                from PIL import Image
                with Image.open(confined(Path(annotations).parent,a['mask_path'])) as am, Image.open(confined(Path(predictions).parent,p['mask_path'])) as pm:
                    if am.size!=(source['width'],source['height']): raise ValueError('Mask/image dimensions differ')
                    row['silhouette_iou']=mask_iou(pm.convert('L'),am.convert('L'))
        rows.append(row)
    report={'overall':summarize(rows),'metrics_note':'Missing metrics are null. No 3D ground truth is available locally. Runtime includes fitting/rendering, excludes upstream cue preprocessing.',
            'by_actor':{},'by_label':{},'by_clip':{}}
    for field,name in [('actor_id','by_actor'),('label','by_label'),('clip_id','by_clip')]:
        groups=defaultdict(list)
        for r in rows: groups[r[field]].append(r)
        report[name]={k:summarize(v) for k,v in sorted(groups.items())}
    report['actor_macro_failure_rate']=sum(v['failure_rate'] for v in report['by_actor'].values())/len(report['by_actor']) if rows else None
    report['clip_macro_failure_rate']=sum(v['failure_rate'] for v in report['by_clip'].values())/len(report['by_clip']) if rows else None
    out=fresh_dir(out)
    write_rows(out/'per_sample.jsonl',rows)
    write_json(out/'summary.json',report)
    return report
