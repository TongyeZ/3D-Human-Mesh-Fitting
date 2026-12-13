"""Extract both skeleton inputs and torso orientation from the same ordered mesh."""
from typing import NamedTuple
from pathlib import Path

import numpy as np

# Left, right pairs in COCO order: shoulders, elbows, wrists, hips, knees, ankles.
BODY = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]
# COCO nose, left/right eyes and left/right ears from smplx.vertex_ids.
FACE = {6890: [332, 2800, 6260, 583, 4071], 10475: [9120, 9448, 9929, 6, 616]}
NOSE = {size: indices[0] for size, indices in FACE.items()}


class Pose(NamedTuple):
    xy: np.ndarray
    coco: np.ndarray
    orientation: np.ndarray


def body_features(joints):
    """Y up. Output tilt, leg extension, thigh slope, lateral and frontal tilt."""
    shoulders, hips, knees = [joints[i:i + 2].mean(0) for i in (5, 11, 13)]
    trunk = shoulders - hips
    side = joints[5] - joints[6]
    thigh = hips - knees
    length, width, leg = map(np.linalg.norm, (trunk, side, thigh))
    if min(length, width, leg) < 1e-6:
        raise ValueError('Degenerate 3D skeleton')
    axis = trunk / length
    lateral = side / width
    forward = np.cross(lateral, axis)
    orientation = np.array([axis[1], axis @ thigh / leg, thigh[1] / leg,
                            lateral[1], forward[1]])
    # Virtual 16:9 frame. Keep the 3D torso as the scale reference even when
    # an arm extends or the person turns. Camera translations cancel here.
    coco = np.empty((17, 3), dtype=np.float32)
    coco[:, :2] = (joints[:, :2] - hips[:2]) / length * [0.30 * 9 / 16, -0.30]
    coco[:, 1] += 0.15
    coco[:, 2] = 0.85  # fixed joint visibility proxy, not a measured confidence
    return coco, orientation


def obj_vertices(path):
    # Preserve vertex order, including duplicate vertices, for joint regression.
    with Path(path).open() as f:
        rows = [line.split()[1:4] for line in f if line.startswith(('v ', 'v\t'))]
    return np.asarray(rows, dtype=np.float64)


def normalize(xy):
    # Per-axis min/max cancels any constant focal length, offset and image size.
    span = np.ptp(xy, axis=0)
    if not np.isfinite(xy).all() or np.any(span <= 1e-8):
        raise ValueError('Degenerate projected skeleton')
    return (2 * (xy - xy.min(axis=0)) / span - 1).astype(np.float32)


class Projector:
    def __init__(self, body_model, backend):
        self.backend = backend
        with np.load(body_model, allow_pickle=False) as data:
            regressor = data['J_regressor']
        if (regressor.ndim != 2 or regressor.shape[0] <= max(BODY)
                or regressor.shape[1] not in NOSE or not np.isfinite(regressor).all()):
            raise ValueError('Expected numeric SMPL-H or SMPL-X J_regressor')
        self.weights = regressor[BODY].astype(np.float64)
        self.count = self.weights.shape[1]

        expected = {'mega': 6890, 'smplx': 10475}[backend]
        if self.count != expected:
            raise ValueError(f'{backend} requires a {expected}-vertex joint regressor')

    def features(self, vertices):
        if vertices.shape != (self.count, 3) or not np.isfinite(vertices).all():
            raise ValueError(f'Expected {self.count} finite XYZ vertices, got {vertices.shape}')
        joints = np.vstack((vertices[FACE[self.count]], self.weights @ vertices))
        coco, orientation = body_features(joints)
        reduced = np.vstack((joints[0], joints[5:]))
        reduced *= [1, -1, -1]
        if self.backend == 'mega':
            if np.any(reduced[:, 2] <= 1e-6):
                raise ValueError('Joints behind camera. Check mesh convention')
            reduced[:, :2] /= reduced[:, 2:]
        return Pose(normalize(reduced[:, :2]), coco, orientation)

    def project(self, vertices):
        return self.features(vertices).xy

    def read(self, path):
        return self.features(obj_vertices(path))
