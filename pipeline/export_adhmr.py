"""Normalize a trusted, locally produced ADHMR output.pkl for coverage reporting."""
import argparse,json,pickle
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--frames',required=True);p.add_argument('--output-pkl',required=True);p.add_argument('--out',required=True)
a=p.parse_args();out=Path(a.out)
if out.exists():p.error('Choose a new output directory')
rows=[json.loads(x) for x in Path(a.frames).read_text().splitlines() if x.strip()]
expected={Path(r['image_path']).name:r for r in rows}
if len(expected)!=len(rows):p.error('Frame image basenames must be unique')
# Only load outputs from your own trusted model run. Pickle is executable serialization.
with open(a.output_pkl,'rb') as f:pred=pickle.load(f)
keys=sorted(pred)
if keys!=list(range(len(keys))) or len(keys)<3:p.error('Expected ADHMR candidate dictionary including selected and mean entries')
# Index 0 has an artificial high score, and the final entry is a mean pose.
# Select only actual hypotheses, without using held-out ground truth.
actual=keys[1:-1];people={}
for k in actual:
 for person_id,item in pred[k].items():
  name=Path(item['img_path']).name
  if name not in expected:p.error(f'Output contains an unexpected frame: {name}')
  score=float(np.asarray(item['score']).item())
  if not np.isfinite(score):continue
  key=(name,person_id)
  if key not in people or score>people[key][0]:people[key]=(score,k,item)
out.mkdir(parents=True);(out/'meshes').mkdir();records=[]
for name,r in expected.items():
 detections=[]
 for (image,person_id),(score,k,item) in people.items():
  if image!=name:continue
  rel=f"meshes/{r['frame_id']}_{len(detections):03d}.npz"
  mesh=np.asarray(item['pred_mesh'])
  if mesh.ndim!=2 or mesh.shape[1]!=3 or not np.isfinite(mesh).all():continue
  np.savez_compressed(out/rel,vertices=mesh,joints17=np.asarray(item['xyz_17']),keypoints24=np.asarray(item['uvd_24']),focal_length=np.asarray(item['focal_l']),center=np.asarray(item['center_pt']))
  detections.append({'person_id':str(person_id),'hypothesis':k,'score':score,'mesh_path':rel})
 records.append({'frame_id':r['frame_id'],'split':r['split'],'status':'ok' if detections else 'no_detection','detections':detections,'selection':'highest ScoreNet score among original hypotheses; no ground truth'})
(out/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
print(f'Exported {len(records)} frame records; coordinates retain upstream convention, not a verified metric/world calibration.')
