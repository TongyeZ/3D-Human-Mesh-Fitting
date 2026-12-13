"""Recognize actions from a MEGA or SMPL-X run, OBJ, image or video."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

from .files import fresh_dir, write_json, write_rows
from .geometry import Projector
from .inputs import BODY_MODELS, DEFAULT_PROJECT, fit, run_backend
from .download import DIGEST, NTU_DIGEST, NTU_WEIGHTS, WEIGHTS, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Run folder, person OBJ, image or video')
    parser.add_argument('--out', required=True, type=Path, help='New output directory')
    parser.add_argument('--project', type=Path, default=os.getenv('MESH_PROJECT', DEFAULT_PROJECT),
                        help='Root containing pipeline/ and external/ (or set MESH_PROJECT)')
    parser.add_argument('--backend', choices=BODY_MODELS, help='Default MEGA, inferred for run folders')
    parser.add_argument('--body-model', type=Path, help='Override the matching neutral model NPZ')
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--mobility-only', action='store_true',
                        help='Skip the longer NTU60 daily activity head')
    parser.add_argument('--stride', type=int, default=1, help='Frame stride for new SMPL-X fits')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu', help='Fitter device')
    args = parser.parse_args()
    source = args.source.expanduser().resolve(strict=True)
    project = args.project.expanduser().resolve()
    obj = source.suffix.lower() == '.obj'
    if source.is_dir():
        backend, frames = run_backend(source)
        if args.backend and backend != args.backend:
            parser.error('--backend disagrees with run.json')
    else:
        backend = args.backend or 'mega'
    if args.stride < 1 or (args.stride != 1 and (backend != 'smplx' or obj or source.is_dir())):
        parser.error('--stride must be positive and applies only to new SMPL-X fits')
    weights = args.weights.expanduser()
    verify(weights)
    if not args.mobility_only:
        verify(NTU_WEIGHTS, NTU_DIGEST)
    body = args.body_model or project / BODY_MODELS[backend]
    projector = Projector(body.expanduser(), backend)
    out = fresh_dir(args.out.expanduser().resolve())
    if not source.is_dir():
        if obj:
            frames = [(0, 0., [(0, source, None)])]
        else:
            run = fit(source, out, project, backend, args.stride, args.device)
            actual, frames = run_backend(run)
            if actual != backend:
                raise ValueError('Unexpected fitter output')
    # Start the classifier runtime only after the memory-intensive fitter exits.
    import torch
    from .activities import ACTIVITIES, ActivityHead, MIN_SCORE
    from .mobility import TRANSITIONS
    from .model import ClassificationHead, LABELS
    from .pipeline import classify, summarize
    torch.set_num_threads(min(4, torch.get_num_threads()))
    activities = None if args.mobility_only else ActivityHead.load()
    rows = classify(frames, projector, ClassificationHead.load(weights), activities)
    summary = dict(summarize(rows), backend=backend, source=source.name,
                   model='TSSTG', checkpoint_sha256=DIGEST)
    summary['vocabulary'] = dict(mobility=LABELS, transitions=TRANSITIONS,
                                 activities=list(ACTIVITIES.values()) if activities else [])
    if activities:
        summary.update(activity_model='ST-GCN NTU60', activity_checkpoint_sha256=NTU_DIGEST,
                       activity_min_score=MIN_SCORE)
    write_rows(out / 'predictions.jsonl', rows)
    columns = ['frame_index', 'timestamp_s', 'person_index', 'status', 'mode',
               'window_start_frame', 'action', 'action_source', 'score', 'mobility',
               'mobility_score', 'activity', 'activity_score', 'activity_window_start_frame',
               *LABELS, *ACTIVITIES.values()]
    with (out / 'predictions.csv').open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **row.get('scores', {}), **row.get('activity_scores', {})})
    write_json(out / 'summary.json', summary)
    if summary['frames'] == 1:
        print(json.dumps(rows, indent=2))
    else:
        print(json.dumps({k: v for k, v in summary.items() if k != 'segments'}, indent=2))
    print(f'Saved {out / "predictions.jsonl"}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        sys.exit(f'classification_head: {exc}')
