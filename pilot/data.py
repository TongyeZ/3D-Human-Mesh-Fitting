"""Read-only source inspection, deterministic actor folds, timestamp sampling."""
import csv
import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from .common import confined, fresh_dir, read_rows, sha256, write_json, write_rows

# Corrections are limited to inspected source rows, with exact-content guards.
# The raw CSV remains untouched and its checksum is recorded in inventory.json.
CSV_REPAIRS = {
    ('Subject 2/Fall.csv','24.mp4'): (
        ['24.mp4','07','Day\tT-Shirt & Pants 2','Standing from the bed and then falling sideways on the ground.'],
        ['24.mp4','07','Day','T-Shirt & Pants 2','Standing from the bed and then falling sideways on the ground.']),
    ('Subject 3/Fall.csv','14.mp4'): (
        ['14.mp4','12','Day','Full T-shirt',' Shirt  & Trouser','Falling backward on the floor while removing the shirt and trying to hang it on the hangar.'],
        ['14.mp4','12','Day','Full T-shirt, Shirt  & Trouser','Falling backward on the floor while removing the shirt and trying to hang it on the hangar.']),
    ('Subject 3/Fall.csv','17.mp4'): (
        ['17.mp4','8','Night','Full T-shirt (different) & Trouser;Reading newspaper then falling Backward on the bed.'],
        ['17.mp4','8','Night','Full T-shirt (different) & Trouser','Reading newspaper then falling Backward on the bed.']),
}


def metadata(root):
    records, warnings, sources = {}, [], []
    for p in sorted(root.glob('Subject */*.csv')):
        sources.append({'path': p.relative_to(root).as_posix(), 'sha256': sha256(p)})
        with p.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.reader(f)
            header = [v.strip() for v in next(reader)]
            if header[0] != 'File Name' or header[-1] != 'Description':
                raise ValueError(f'Unrecognized CSV schema: {p}')
            for line, cells in enumerate(reader, 2):
                if not cells or not any(v.strip() for v in cells):
                    continue
                repair = CSV_REPAIRS.get((p.relative_to(root).as_posix(),cells[0]))
                if repair:
                    original, corrected = repair
                    if cells != original:
                        raise ValueError(f'Known malformed row changed; inspect before updating repair: {p}:{line}')
                    warnings.append({'file':p.relative_to(root).as_posix(),'line':line,'raw':cells,'corrected':corrected})
                    cells = corrected
                if len(cells) < len(header):
                    raise ValueError(f'Short metadata row: {p}:{line}')
                if len(cells) > len(header):
                    warnings.append(f'{p.relative_to(root)}:{line}: joined unquoted commas in final Description')
                values = cells[:len(header)-1] + [','.join(cells[len(header)-1:])]
                row = dict(zip(header, [v.strip() for v in values]))
                key = f'{p.parent.name}/{p.stem}/{row["File Name"]}'
                if key in records:
                    raise ValueError(f'Duplicate metadata key: {key}')
                records[key] = row
    return records, warnings, sources


def inspect(root, out):
    import av
    root = Path(root).expanduser().resolve(strict=True)
    meta, warnings, sources = metadata(root)
    rows, seen = [], set()
    paths = sorted(root.rglob('*.mp4'))
    if not paths:
        raise ValueError('No MP4 files under data root')
    for p in paths:
        rel = p.relative_to(root).as_posix()
        match = re.fullmatch(r'Subject (\d+)/(ADL|Fall)/(\d+)\.mp4', rel)
        if not match or rel not in meta:
            raise ValueError(f'Unexpected or unannotated clip: {rel}')
        actor, label, number = match.groups()
        source = confined(root, rel)
        if source.stat().st_size < 1024:
            raise ValueError(f'Empty clip or Git LFS pointer: {rel}')
        with av.open(str(source)) as c:
            if len(c.streams.video) != 1:
                raise ValueError(f'Expected one video stream: {rel}')
            s = c.streams.video[0]
            first = next(c.decode(s), None)
            if first is None or first.pts is None:
                raise ValueError(f'Undecodable or untimestamped clip: {rel}')
            duration = float(s.duration * s.time_base) if s.duration is not None else None
            rows.append({'clip_id': f's{actor}_{label.lower()}_{number}', 'actor_id': f's{actor}',
                         'label': label, 'video_path': rel, 'video_sha256': sha256(source),
                         'bytes': source.stat().st_size, 'width': s.width, 'height': s.height,
                         'average_fps': float(s.average_rate) if s.average_rate else None,
                         'container_frames': s.frames, 'duration_s': duration,
                         'metadata': meta[rel], 'session_id': None,
                         'first_frame_decoded': True, 'full_decode_validated': False})
        seen.add(rel)
    if set(meta) != seen:
        raise ValueError(f'Metadata without clips: {sorted(set(meta)-seen)}')
    out = fresh_dir(out)
    write_rows(out / 'clips.jsonl', rows)
    write_json(out / 'inventory.json', {'dataset_root': str(root), 'clips': len(rows),
               'by_actor_label': dict(Counter(f'{r["actor_id"]}/{r["label"]}' for r in rows)),
               'metadata_sources': sources, 'warnings': warnings,
               'annotation_status': 'Clip descriptions only; no 2D/3D ground truth found by local inspection.'})
    return rows


def make_folds(clips):
    actors = sorted({r['actor_id'] for r in clips})
    if len(actors) < 3:
        raise ValueError('At least three actors required for disjoint train/val/test')
    result = []
    for i, test in enumerate(actors):
        val = actors[(i + 1) % len(actors)]
        for r in clips:
            result.append({**r, 'fold': i+1, 'split': 'test' if r['actor_id'] == test else 'val' if r['actor_id'] == val else 'train'})
    validate_splits(clips, result)
    return result


def validate_splits(clips, rows):
    index = {r['clip_id']: r for r in clips}
    if not clips or len(index) != len(clips):
        raise ValueError('Empty or duplicate clip IDs')
    actors = sorted({r['actor_id'] for r in clips})
    if {r['fold'] for r in rows} != set(range(1, len(actors)+1)):
        raise ValueError('Missing or extra outer folds')
    for fold in range(1, len(actors)+1):
        part = [r for r in rows if r['fold'] == fold]
        if len(part) != len(index) or {r['clip_id'] for r in part} != set(index):
            raise ValueError(f'Fold {fold}: missing or repeated clips')
        ownership = {key: {} for key in ['actor_id', 'video_path', 'video_sha256']}
        for r in part:
            if r['split'] not in {'train','val','test'}:
                raise ValueError('Invalid split')
            if any(r[k] != index[r['clip_id']][k] for k in index[r['clip_id']]):
                raise ValueError('Split row disagrees with source manifest')
            for key, owners in ownership.items():
                value = r[key]
                if value in owners and owners[value] != r['split']:
                    raise ValueError(f'Leakage in fold {fold}: {key}={value}')
                owners[value] = r['split']
        test = {r['actor_id'] for r in part if r['split']=='test'}
        val = {r['actor_id'] for r in part if r['split']=='val'}
        if test != {actors[fold-1]} or val != {actors[fold % len(actors)]}:
            raise ValueError('Fold assignment differs from fixed cyclic protocol')
        if not any(r['split']=='train' for r in part):
            raise ValueError('Empty training split')
    return True


def split(clips_path, out):
    clips = read_rows(clips_path)
    rows = make_folds(clips)
    out = fresh_dir(out)
    write_rows(out/'splits.jsonl', rows)
    counts = Counter((r['fold'],r['split'],r['actor_id'],r['label']) for r in rows)
    with (out/'counts.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['fold','split','actor','label','clips'])
        writer.writerows([*key,n] for key,n in sorted(counts.items()))
    write_json(out/'diagnostics.json', {'clips_manifest_sha256': sha256(clips_path),
               'exact_leakage_checks': 'passed', 'counts': [{'fold':k[0],'split':k[1],'actor':k[2],'label':k[3],'clips':v} for k,v in sorted(counts.items())],
               'cautions': ['Actors 2 and 3 share a room; folds are actor-disjoint, not room-disjoint.',
                            'Session IDs unavailable. Actor grouping encloses all local sessions.',
                            'Re-encoded duplicates require content audit; byte hashes are not sufficient.']})
    return rows


def dhash(image):
    import numpy as np
    a = np.asarray(image.convert('L').resize((9,8)))
    bits = (a[:,1:] > a[:,:-1]).flatten()
    return f'{sum(int(bit) << i for i,bit in enumerate(bits)):016x}'


def sample_decoded(container, stream, hz):
    """First decoded frame at or after each time threshold; never duplicates a frame."""
    start, last, next_t, count = None, None, 0.0, 0
    for index, frame in enumerate(container.decode(stream)):
        if frame.pts is None:
            raise ValueError('Missing presentation timestamp')
        absolute = float(frame.pts * frame.time_base)
        if not math.isfinite(absolute) or (last is not None and absolute < last):
            raise ValueError('Invalid or decreasing timestamp')
        if start is None:
            start = absolute
        last = absolute
        t = absolute - start
        selected = t + 1e-8 >= next_t
        if selected:
            next_t = (math.floor((t + 1e-8) * hz) + 1) / hz
        count += 1
        yield index, frame, t, selected
    if count == 0:
        raise ValueError('Video has no decoded frames')


def extract(root, clips_path, splits_path, out, hz):
    import av
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError('Sampling rate must be finite and positive')
    root = Path(root).expanduser().resolve(strict=True)
    clips, splits = read_rows(clips_path), read_rows(splits_path)
    validate_splits(clips, splits)
    out = fresh_dir(out)
    frames, decoding = [], []
    for clip in clips:
        src = confined(root,clip['video_path'])
        if sha256(src) != clip['video_sha256']:
            raise ValueError(f'Source changed: {src}')
        directory = out/'images'/clip['clip_id']
        directory.mkdir(parents=True)
        count, sampled = 0, 0
        with av.open(str(src)) as c:
            s = c.streams.video[0]
            if int(s.metadata.get('rotate','0')) % 360:
                raise ValueError('Rotation metadata requires an explicit coordinate policy')
            for index, frame, t, selected in sample_decoded(c,s,hz):
                count += 1
                if not selected:
                    continue
                rgb = frame.to_image().convert('RGB')
                sid = f'{clip["clip_id"]}_f{index:06d}'
                path = directory/f'{sid}.png'
                rgb.save(path)
                frames.append({'sample_id': sid,'clip_id':clip['clip_id'], 'actor_id':clip['actor_id'],
                               'label':clip['label'],'frame_index':index,'pts':frame.pts,
                               'time_base':str(frame.time_base),'timestamp_s':t,
                               'image_path':path.relative_to(out).as_posix(),
                               'image_sha256':sha256(path),
                               'pixel_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),
                               'dhash':dhash(rgb),'width':rgb.width,'height':rgb.height,
                               'crop_xywh':[0,0,rgb.width,rgb.height],
                               'image_from_source_3x3':[[1,0,0],[0,1,0],[0,0,1]],
                               'video_sha256':clip['video_sha256']})
                sampled += 1
        if clip['container_frames'] and count != clip['container_frames']:
            raise ValueError(f'Decode count mismatch: {clip["clip_id"]}: {count} vs {clip["container_frames"]}')
        decoding.append({'clip_id':clip['clip_id'],'decoded_frames':count,'sampled_frames':sampled,'status':'ok'})
    write_rows(out/'frames.jsonl',frames)
    assignments = {(r['clip_id'],r['fold']):r['split'] for r in splits}
    folds = sorted({r['fold'] for r in splits})
    write_rows(out/'frame_splits.jsonl',[
        {'sample_id':r['sample_id'],'clip_id':r['clip_id'],'actor_id':r['actor_id'],
         'fold':fold,'split':assignments[(r['clip_id'],fold)]}
        for fold in folds for r in frames])
    write_rows(out/'decode_validation.jsonl',decoding)
    write_json(out/'provenance.json', {'clips_sha256':sha256(clips_path),'splits_sha256':sha256(splits_path),
               'sampling_hz':hz,'policy':'first frame at or after each relative PTS threshold',
               'decoder':av.__version__,'source_root':str(root), 'resize':False, 'crop':False})
    return frames


def audit(clips_path, splits_path, frames_path, out):
    clips, splits, frames = map(read_rows,[clips_path,splits_path,frames_path])
    validate_splits(clips,splits)
    index = {r['clip_id']:r for r in clips}
    seen, pixels, near = set(), {}, []
    per_clip = defaultdict(list)
    for r in frames:
        if r['sample_id'] in seen or r['clip_id'] not in index:
            raise ValueError('Duplicate sample or unknown source clip')
        seen.add(r['sample_id'])
        if any(r[k] != index[r['clip_id']][k] for k in ['actor_id','label','video_sha256']):
            raise ValueError('Frame ownership differs from source clip')
        p = confined(Path(frames_path).parent,r['image_path'])
        if sha256(p) != r['image_sha256']:
            raise ValueError(f'Frame changed: {p}')
        from PIL import Image
        with Image.open(p) as image:
            rgb = image.convert('RGB')
            if rgb.size != (r['width'],r['height']) or hashlib.sha256(rgb.tobytes()).hexdigest() != r['pixel_sha256'] or dhash(rgb) != r['dhash']:
                raise ValueError('Frame content metadata mismatch')
        owner = pixels.setdefault(r['pixel_sha256'],r['actor_id'])
        if owner != r['actor_id']:
            raise ValueError('Identical decoded RGB frame occurs under different actors')
        per_clip[r['clip_id']].append(r)
    if set(per_clip) != set(index):
        raise ValueError('Some clips have no sampled frames')
    for rows in per_clip.values():
        indices = [r['frame_index'] for r in rows]
        times = [r['timestamp_s'] for r in rows]
        if len(set(indices)) != len(indices) or indices != sorted(indices) or times != sorted(times):
            raise ValueError('Invalid frame order or repeated frame index')
    # Candidate review only: similar backgrounds can cause false positives.
    for i,a in enumerate(frames):
        for b in frames[i+1:]:
            if a['actor_id'] != b['actor_id']:
                dist = (int(a['dhash'],16)^int(b['dhash'],16)).bit_count()
                if dist <= 4:
                    near.append({'sample_a':a['sample_id'],'sample_b':b['sample_id'],'hamming_distance':dist})
    out = fresh_dir(out)
    write_rows(out/'near_duplicate_candidates.jsonl',near)
    write_json(out/'validation.json',{'exact_checks':'passed','clips':len(clips),'frames':len(frames),
               'near_duplicate_candidates':len(near),'near_duplicate_review':'required' if near else 'no candidates at dHash distance <=4',
               'limitation':'Heuristic screening cannot certify absence of re-encoded/visually altered duplicates.'})
    return {'clips':len(clips),'frames':len(frames),'near_candidates':len(near)}
