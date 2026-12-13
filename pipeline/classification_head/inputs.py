"""Consume existing MEGA and SMPLify-X runs or launch the local fitters."""
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from .files import confined, read_json, read_rows

BODY_MODELS = {
    'mega': 'external/mega/MEGA/body_models/smplh/neutral/model.npz',
    'smplx': 'external/smpl/models/smplx/SMPLX_NEUTRAL.npz',
}
DEFAULT_PROJECT = Path(__file__).resolve().parents[2]


def fit(source, out, project, backend, stride, device):
    """Run the user's existing video code. OpenCV also reads one still as one frame."""
    if backend == 'mega':
        script = project / 'pipeline/mega_video.py'
        python = sys.executable
        extra = []
    else:
        script = project / 'pipeline/smplx_openpose_video.py'
        python = project / 'external/smpl/smplifyx-env/bin/python'
        extra = ['--skip-video', '--frame-stride', str(stride), '--python', python]
    if not script.is_file() or not Path(python).is_file():
        raise FileNotFoundError(f'Check --project. Need {script} and {python}')
    env = os.environ.copy()
    env.setdefault('YOLO_CONFIG_DIR', str(out / 'yolo'))
    env.setdefault('MPLCONFIGDIR', str(out / 'mpl'))
    env.setdefault('XDG_CACHE_HOME', str(out / 'cache'))
    run = out / 'fit'
    with (out / 'fit.log').open('x') as log:
        result = subprocess.run([python, script, '--video', source, '--out', run,
                                 '--device', device, *extra], env=env, stdout=log,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{backend} failed. See {out / "fit.log"}')
    return run


def mega_frames(run, meta):
    rows = read_rows(run / 'frames.jsonl')
    if len(rows) != meta['frame_count'] or not rows:
        raise ValueError('Empty or incomplete MEGA frame manifest')
    for index, row in enumerate(rows):
        paths, boxes = row['mesh_paths'], row['boxes_xyxy']
        if (row['frame_index'] != index or len(paths) != row['person_count']
                or len(boxes) != len(paths) or not math.isfinite(row['timestamp_s'])):
            raise ValueError(f'Invalid MEGA record at frame {index}')
        people = [(i, confined(run, path), boxes[i]) for i, path in enumerate(paths)]
        yield index, row['timestamp_s'], people


def smplx_frames(run, meta):
    stride, fps = meta['frame_stride'], meta['source_fps']
    if stride < 1 or not math.isfinite(fps) or fps <= 0 or meta['frames_sampled'] <= 0:
        raise ValueError('Invalid SMPL-X timing')
    frames = defaultdict(list)
    for path in sorted((run / 'meshes').glob('*.obj')):
        match = re.fullmatch(r'frame_(\d+)_person_(\d+)\.obj', path.name)
        if not match:
            raise ValueError(f'Unexpected SMPL-X OBJ name: {path.name}')
        index, person = map(int, match.groups())
        if index % stride or index // stride >= meta['frames_sampled']:
            raise ValueError(f'Unexpected frame index: {index}')
        frames[index].append((person, path, None))
    if sum(map(len, frames.values())) != meta['meshes_exported']:
        raise ValueError('Incomplete SMPL-X mesh export')
    for i in range(meta['frames_sampled']):
        index = i * stride
        yield index, index / fps, frames[index]


def run_backend(run):
    meta = read_json(run / 'run.json')
    if meta.get('model') == 'MEGA-CVQMAE-HRNet':
        return 'mega', mega_frames(run, meta)
    if meta.get('method') == 'OpenPose BODY_25 + SMPLify-X with SMPL-X':
        return 'smplx', smplx_frames(run, meta)
    raise ValueError('Expected a completed MEGA or SMPL-X run')
