"""Run the pinned upstream class, preserving upstream files and exporting actual vertices.

Only execute inside the licensed GPU environment. Native upstream NPZ files contain
pickled objects; load only locally generated/trusted pipeline outputs.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from pilot.mesh import export_mesh
    sys.path.insert(0,str(args.repo/'annyfit'))
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from annyfit import Annyfit
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark=False

    class ExportingFit(Annyfit):
        def render_optimized_people(self,img_path,final_vertices,faces,camera_intrinsics,save_path):
            # Export exactly the arrays passed to the official renderer, avoiding
            # parameter-order/topology reconstruction assumptions.
            if '_final_allpeople' in str(save_path):
                destination=Path(save_path).parents[1]/'mesh'
                as_numpy=lambda x: x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)
                vertices=as_numpy(final_vertices)
                triangles=as_numpy(faces)
                K=as_numpy(camera_intrinsics).reshape(3,3)
                export_mesh(destination,vertices,triangles,K)
            return super().render_optimized_people(img_path,final_vertices,faces,camera_intrinsics,save_path)

    run=args.run.resolve()
    cfg=OmegaConf.load(run/'fit.yaml')
    fit=ExportingFit(cfg,device=torch.device('cuda'))
    selected=[json.loads(line) for line in (run/'selected.jsonl').read_text().splitlines()]
    failures=0
    with (run/'results.jsonl').open('x') as log:
        for row in selected:
            sid=row['sample_id']
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            result={'sample_id':sid,'clip_id':row['clip_id'],'actor_id':row['actor_id'],'label':row['label']}
            try:
                fit.optimize_image(sid)
                folder=run/'results/annyfit'/f'version_{sid}'
                mesh=folder/'mesh/mesh.npz'
                overlay=folder/'vis'/f'{sid}_final_allpeople.jpg'
                params=folder/'params.npz'
                if not all(f.is_file() for f in [mesh,overlay,params]):
                    raise RuntimeError('Upstream skipped image or did not produce every required output')
                result.update(status='success',mesh_path=str(mesh.relative_to(run)),overlay_path=str(overlay.relative_to(run)))
            except Exception as e:
                failures+=1
                result.update(status='failed',error=f'{type(e).__name__}: {e}')
            torch.cuda.synchronize()
            result['fit_render_seconds']=time.perf_counter()-start
            result['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
            log.write(json.dumps(result,allow_nan=False)+'\n')
            log.flush()
    return 1 if failures else 0


if __name__=='__main__':
    raise SystemExit(main())
