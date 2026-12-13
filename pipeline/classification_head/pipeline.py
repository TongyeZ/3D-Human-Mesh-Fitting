"""Generate per-person predictions without treating detector order as a track ID."""
from collections import Counter, deque

from .activities import ACTIVITIES, LENGTH, select_activity
from .mobility import transition
from .model import WINDOW


def overlap(a, b):
    if a is None or b is None:
        return True  # SMPLify-X has no bounding boxes. Assume a single subject.
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return w * h > 0.2 * (area_a + area_b - w * h)


def resolve(row, movement, probabilities):
    """Retain mobility even if a concurrent activity is selected for display."""
    mobility = row['action']
    row.update(mobility=mobility, mobility_score=row['score'], action_source='TSSTG',
               activity=None, activity_score=None)
    if probabilities is not None:
        row['activity_scores'] = {label: float(probabilities[i]) for i, label in ACTIVITIES.items()}
        row['activity_window_start_frame'] = row['frame_index'] - LENGTH + 1
    if movement and mobility != 'falling down':
        row.update(action=movement, action_source='3D rule', score=None)
    elif probabilities is not None:
        activity = select_activity(probabilities, mobility)
        if activity:
            score = row['activity_scores'][activity]
            row.update(action=activity, action_source='ST-GCN', score=score,
                       activity=activity, activity_score=score)


def suppress_post_fall_reclining(rows):
    # The same descent can remain in the 60-frame rule window after the
    # shorter TSSTG window has returned to lying down.
    since_fall = 60
    for row in rows:
        if row.get('mode') != 'temporal':
            since_fall = 60
            continue
        since_fall = 0 if row['mobility'] == 'falling down' else since_fall + 1
        if since_fall < 60 and row['action'] == 'reclining':
            row.update(action=row['mobility'], score=row['mobility_score'], action_source='TSSTG')


def classify(frames, projector, model, activities=None):
    history = deque(maxlen=LENGTH)
    previous = None
    pending = {True: [], False: []}
    rows = []

    def flush(static):
        items = pending[static]
        if not items:
            return
        windows = [item[1] for item in items]
        longer = [item[3] for item in items if item[3] is not None]
        predictions = iter(activities.predict(longer)) if longer else None
        for (row, _, movement, extra), prediction in zip(items, model.predict(windows, static)):
            row.update(prediction)
            resolve(row, movement, next(predictions) if extra is not None else None)
        items.clear()

    for index, time, people in frames:
        frame = dict(frame_index=index, timestamp_s=time)
        if len(people) != 1:
            history.clear()
            previous = None
        if not people:
            rows.append(dict(frame, status='no_mesh'))
        for person, mesh, box in people:
            if previous is not None:
                last_index, last_time, last_box = previous
                # Allow rounding at 15 and 60 FPS, but reject sparse sampling.
                dt = time - last_time
                if (last_index + 1 != index or not 1 / 60 - 1e-6 <= dt <= 1 / 15 + 1e-6
                        or not overlap(last_box, box)):
                    history.clear()
            pose = projector.read(mesh)
            if len(people) == 1:
                history.append(pose)
                previous = (index, time, box)
            static = len(history) < WINDOW
            row = dict(frame, person_index=person, mesh=mesh.name, status='ok',
                       window_start_frame=index if static else index - WINDOW + 1)
            rows.append(row)
            poses = list(history)
            primary = pose.xy if static else [p.xy for p in poses[-WINDOW:]]
            movement = None if static else transition([p.orientation for p in poses[-60:]])
            extra = None
            if activities is not None and len(poses) == LENGTH:
                extra = [p.coco for p in poses]
            pending[static].append((row, primary, movement, extra))
            if len(pending[static]) >= 8:
                flush(static)
    flush(True)
    flush(False)
    suppress_post_fall_reclining(rows)
    return rows


def summarize(rows):
    counts = Counter(r['frame_index'] for r in rows)
    summary = dict(frames=len(counts), frames_without_mesh=sum(r['status'] != 'ok' for r in rows))
    for mode in ('temporal', 'posture_only'):
        summary[mode] = dict(Counter(r['action'] for r in rows if r.get('mode') == mode))
    for key in ('mobility', 'activity', 'action_source'):
        summary[key] = dict(Counter(r[key] for r in rows if r.get(key)))
    # Consecutive single-subject predictions. Do not join across missing people.
    segments = []
    for r in rows:
        if r['status'] != 'ok' or counts[r['frame_index']] != 1:
            continue
        if (not segments or segments[-1]['end_frame'] + 1 != r['frame_index']
                or segments[-1]['action'] != r['action'] or segments[-1]['mode'] != r['mode']):
            segments.append(dict(action=r['action'], mode=r['mode'],
                                 start_frame=r['frame_index'], start_s=r['timestamp_s']))
        segments[-1].update(end_frame=r['frame_index'], end_s=r['timestamp_s'])
    return dict(summary, segments=segments)
