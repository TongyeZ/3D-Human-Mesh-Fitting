"""Version-checked bridge to the official Anny-Fit image-folder pipeline."""
import importlib.util
import itertools
import os
import platform
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from .common import confined, fresh_dir, read_json, read_rows, sha256, write_json, write_rows

FIT_COMMIT = 'b03ec1920e3ad16828a40940338b401387e9d631'
ANNY_COMMIT = 'ff262ebfb5c947f39c5f363282120c29aa4f7eed'
CHECKPOINTS = [
    'multiHMR_672_L_anny.pt', 'sam2.1_hiera_large.pt', 'vitpose_huge_wholebody.pth',
    'vitpose_backbone.pth', 'cam_model_cleaned.ckpt', 'densekp.ckpt',
    'model_final_f05665.pkl', 'body_models/SMPL_NEUTRAL.pkl',
    'body_models/joint_regressors/J_regressor_coco_hip_smpl.npy',
    'body_models/joint_regressors/smplx2smpl.pkl',
    'body_models/joint_regressors/downsample_mat.pkl',
    'hrnet_w48_coco_wholebody_384x288_dark-f5726563_20200918.pth',
    'hrnetv2_w18_coco_wholebody_hand_256x256_dark-a9228c9c_20210908.pth',
]


def revision(repo):
    return subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()


def doctor(repo=None):
    report = {'platform':platform.platform(),'python':sys.version,'executable':sys.executable,
              'packages':{m:importlib.util.find_spec(m) is not None for m in ['av','numpy','PIL','torch','anny','detectron2','pyrender','yaml','hydra','omegaconf','roma','cv2','mmpose','sam2','unidepth','transformers','pytorch_lightning']},
              'blockers':[]}
    required = ['numpy','PIL','torch','anny','detectron2','pyrender','yaml','hydra','omegaconf','roma','cv2','mmpose','sam2','unidepth','transformers','pytorch_lightning']
    missing = [m for m in required if not report['packages'][m]]
    if missing:
        report['blockers'].append('Missing fitting packages: '+', '.join(missing))
    if platform.system() != 'Linux':
        report['blockers'].append('Official full preprocessing targets Linux/NVIDIA CUDA; this host is not that environment.')
    if not report['packages']['torch']:
        report['blockers'].append('PyTorch is not installed in this interpreter.')
    else:
        import torch
        report['cuda_available'] = torch.cuda.is_available()
        if not report['cuda_available']:
            report['blockers'].append('NVIDIA CUDA is unavailable.')
    if report['packages']['anny']:
        import inspect
        import anny
        report['anny_legacy_api'] = hasattr(anny,'create_fullbody_model') and 'default_pose_parameterization' in inspect.signature(anny.create_fullbody_model).parameters
        if not report['anny_legacy_api']:
            report['blockers'].append('Installed Anny does not expose the legacy API required by pinned Anny-Fit.')
    else:
        report['blockers'].append('Anny is not installed.')
    if repo is None or not Path(repo).is_dir():
        report['blockers'].append('Provide --repo pointing to an existing official Anny-Fit checkout.')
    else:
        repo = Path(repo).resolve()
        report['repo'] = str(repo)
        report['commit'] = revision(repo)
        if report['commit'] != FIT_COMMIT:
            report['blockers'].append('Anny-Fit revision differs from the inspected pin.')
        dirty = subprocess.check_output(['git','-C',str(repo),'diff','--name-only','HEAD'],text=True).strip()
        report['tracked_changes'] = dirty.splitlines()
        if any(not p.startswith('submodules/') for p in dirty.splitlines()):
            report['blockers'].append('Anny-Fit tracked source differs from the inspected revision.')
        # Official installation edits some submodules; record, do not hide them.
        sub = subprocess.check_output(['git','-C',str(repo),'submodule','status'],text=True)
        report['submodule_status'] = sub.splitlines()
        if any(line.startswith(('-', '+', 'U')) for line in sub.splitlines()):
            report['blockers'].append('Submodules are absent or differ from recorded revisions.')
        report['missing_checkpoints'] = [p for p in CHECKPOINTS if not (repo/'checkpoints'/p).is_file() or (repo/'checkpoints'/p).stat().st_size == 0]
        if report['missing_checkpoints']:
            report['blockers'].append('Required local checkpoint/body-model files are missing; see missing_checkpoints.')
        report['additional_assets'] = ['UniDepthV2 and Qwen2.5-VL-7B Hugging Face assets may download on first use.',
                                       'Anny SMPL-X retopology assets are non-commercial and cached on demand.']
    return report


def choose_samples(frames, splits, fold, partition, limit):
    allowed = {r['clip_id'] for r in splits if r['fold']==fold and r['split']==partition}
    if not allowed:
        raise ValueError('No clips for requested fold/partition')
    groups = defaultdict(list)
    for r in frames:
        if r['clip_id'] in allowed:
            groups[(r['actor_id'],r['label'])].append(r)
    # Alternate actor/class buckets; prefer different clips before adjacent frames.
    buckets = [sorted(groups[k],key=lambda r:(r['frame_index'],r['clip_id'])) for k in sorted(groups)]
    selected = [r for group in itertools.zip_longest(*buckets) for r in group if r is not None]
    return selected[:limit] if limit else selected


def prepare(frames_path, splits_path, repo, out, fold=1, partition='train', limit=8, protocol=None):
    import yaml
    repo = Path(repo).resolve(strict=True)
    if revision(repo) != FIT_COMMIT:
        raise ValueError('Repository does not match pinned Anny-Fit revision')
    if partition == 'test' and protocol is None:
        raise ValueError('Test preparation requires --protocol with a frozen fitting YAML selected without test tuning')
    frames,splits = read_rows(frames_path),read_rows(splits_path)
    from .data import validate_splits
    base = [{k:v for k,v in r.items() if k not in {'fold','split'}} for r in splits if r['fold']==1]
    validate_splits(base,splits)
    provenance = read_json(Path(frames_path).parent/'provenance.json')
    if provenance['splits_sha256'] != sha256(splits_path):
        raise ValueError('Frame extraction provenance refers to different splits')
    # Ownership and source hashes must agree before constructing input folders.
    ownership = {(r['fold'],r['clip_id']):r for r in splits}
    for r in frames:
        source = ownership.get((fold,r['clip_id']))
        if source is None or any(source[k] != r[k] for k in ['actor_id','label','video_sha256']):
            raise ValueError('Frame/split ownership mismatch')
    selected = choose_samples(frames,splits,fold,partition,limit)
    if not selected:
        raise ValueError('No images selected')
    out = fresh_dir(out).resolve()
    images = out/'images'
    images.mkdir()
    for row in selected:
        src = confined(Path(frames_path).parent,row['image_path'])
        if sha256(src) != row['image_sha256']:
            raise ValueError('Input image hash mismatch')
        # Upstream strips exactly four characters from image filenames: use .png.
        shutil.copyfile(src,images/f'{row["sample_id"]}.png')
    source_config = Path(protocol) if protocol else repo/'annyfit/configs/demo/multihmr.yaml'
    cfg = yaml.safe_load(source_config.read_text())
    cfg['data'] = {'dataset_folder':str(out/'person_dataset_10_headcrop'),
                   'mesh_folder':str(out/'multihmr_multiHMR_672_L_anny')}
    cfg['logger']['save_dir'] = str(out/'results')
    cfg['logger']['name'] = 'annyfit'
    cfg['logger_enabled'] = False
    (out/'fit.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    write_rows(out/'selected.jsonl',selected)
    write_json(out/'plan.json',{'fold':fold,'partition':partition,'sample_count':len(selected),
               'fit_commit':FIT_COMMIT,'anny_candidate_commit':ANNY_COMMIT,
               'frames_sha256':sha256(frames_path),'splits_sha256':sha256(splits_path),
               'selected_sha256':sha256(out/'selected.jsonl'),'config_sha256':sha256(out/'fit.yaml'),
               'source_config_sha256':sha256(source_config),'test_protocol_frozen':protocol is not None,
               'status':'prepared_not_run'})
    return out


def execute(run,repo,accept_noncommercial=False):
    run,repo = Path(run).resolve(strict=True),Path(repo).resolve(strict=True)
    report = doctor(repo)
    if report['blockers']:
        raise ValueError('Inference blocked: ' + ' '.join(report['blockers']))
    if not accept_noncommercial:
        raise ValueError('Review docs/LICENSING.md and obtain required registrations before using --accept-noncommercial')
    plan = read_json(run/'plan.json')
    if sha256(run/'fit.yaml') != plan['config_sha256'] or sha256(run/'selected.jsonl') != plan['selected_sha256']:
        raise ValueError('Prepared inputs/configuration changed; create a new run directory')
    for row in read_rows(run/'selected.jsonl'):
        if sha256(run/'images'/f'{row["sample_id"]}.png') != row['image_sha256']:
            raise ValueError('Staged image changed')
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(repo),str(repo/'submodules/multi-hmr'),str(repo/'submodules/CameraHMR')])
    env['PYOPENGL_PLATFORM'] = 'egl'
    env['ANNY_CACHE_DIR'] = str(run.parent/'.cache/anny')
    env['HF_HOME'] = str(run.parent/'.cache/huggingface')
    write_json(run/'environment.json',report)
    write_rows(run/'checkpoint_hashes.jsonl',[{'path':p,'sha256':sha256(repo/'checkpoints'/p)} for p in CHECKPOINTS])
    (run/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    commands = [([sys.executable,'-m','preprocess.build_test_dataset','--data_root',str(run),
                 '--dataset_name','multi_person','--preprocess_data','--detector','detectron2','--vlm_batch_size','1'],repo),
                ([sys.executable,str(Path(__file__).resolve().parents[1]/'scripts/run_official_fit.py'),
                  '--repo',str(repo),'--run',str(run)],repo/'annyfit')]
    for index,(cmd,cwd) in enumerate(commands):
        with (run/f'stage_{index}.log').open('x') as log:
            result = subprocess.run(cmd,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            write_json(run/'failure.json',{'stage':index,'returncode':result.returncode,'log':f'stage_{index}.log'})
            raise RuntimeError(f'Upstream stage {index} failed; see {run}/stage_{index}.log')


def contact_sheet(run,out):
    from PIL import Image, ImageDraw, ImageOps
    run = Path(run)
    rows = read_rows(run/'selected.jsonl')
    rows = rows[:24]
    sheet = Image.new('RGB',(4*320,math_ceil_div(len(rows),4)*220),'white')
    draw = ImageDraw.Draw(sheet)
    for i,r in enumerate(rows):
        with Image.open(run/'images'/f'{r["sample_id"]}.png') as im:
            thumb = ImageOps.contain(im.convert('RGB'),(320,180))
            x,y = (i%4)*320,(i//4)*220
            sheet.paste(thumb,(x,y))
            draw.text((x+4,y+184),r['sample_id'],fill='black')
            draw.text((x+4,y+201),'INPUT ONLY — no mesh inference',fill='black')
    with Path(out).open('xb') as f:
        sheet.save(f,format='PNG')


def math_ceil_div(a,b):
    return (a+b-1)//b
