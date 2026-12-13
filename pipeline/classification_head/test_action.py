"""Run with python -m unittest pipeline.classification_head.test_action -v."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

from .files import write_rows
from .geometry import BODY, NOSE, Pose, Projector, normalize
from .activities import ActivityHead, ACTIVITIES, NTU_WEIGHTS
from .mobility import transition
from .inputs import mega_frames, smplx_frames
from .model import ClassificationHead, LABELS, WEIGHTS
from .pipeline import classify, resolve, summarize, suppress_post_fall_reclining


class ProjectionTests(unittest.TestCase):
    def test_two_topologies_and_axis_conventions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'body.npz'
            for backend, size in [('smplx', 10475), ('mega', 6890)]:
                weights = np.zeros((22, size))
                weights[BODY, np.arange(12)] = 1
                np.savez(path, J_regressor=weights)
                projector = Projector(path, backend)
                vertices = np.zeros((size, 3))
                vertices[:12, 0] = np.arange(12)
                vertices[:12, 1] = np.arange(12)[::-1]
                vertices[NOSE[size], 1] = 14
                vertices[:, 2] = -3
                vertices[11, 2] = -6
                xy = projector.project(vertices)
                self.assertEqual(xy.shape, (13, 2))
                self.assertEqual(xy[0, 1], -1)
                self.assertEqual(xy[:, 0].argmax(), 11 if backend == 'mega' else 12)
                with self.assertRaises(ValueError):
                    projector.project(vertices[:-1])
                vertices[0, 1] = np.nan
                with self.assertRaises(ValueError):
                    projector.project(vertices)

    def test_zero_extent(self):
        with self.assertRaises(ValueError):
            normalize(np.ones((13, 2)))


class ManifestTests(unittest.TestCase):
    def test_missing_smplx_frame_and_people(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'meshes'
            folder.mkdir()
            for i in (0, 1):
                (folder / f'frame_00000030_person_{i:02d}.obj').touch()
            meta = dict(frame_stride=30, source_fps=30, frames_sampled=2, meshes_exported=2)
            first, last = smplx_frames(Path(tmp), meta)
            self.assertEqual(first, (0, 0., []))
            self.assertEqual(last[:2], (30, 1.))
            self.assertEqual(len(last[2]), 2)
            meta['meshes_exported'] = 3
            with self.assertRaises(ValueError):
                list(smplx_frames(Path(tmp), meta))

    def test_mega_disallows_escaping_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            write_rows(run / 'frames.jsonl', [dict(frame_index=0, timestamp_s=0, person_count=1,
                       mesh_paths=['../other.obj'], boxes_xyxy=[[0, 0, 5, 5]])])
            with self.assertRaisesRegex(ValueError, 'escapes'):
                list(mega_frames(run, {'frame_count': 1}))


class WindowTests(unittest.TestCase):
    def labels(self, frames):
        model = Mock()
        model.predict.side_effect = lambda items, static: [
            dict(action='standing', score=0.8, mode='posture_only' if static else 'temporal') for _ in items]
        projector = Mock()
        projector.read.return_value = Pose(np.zeros((13, 2)), np.zeros((17, 3)), np.zeros(5))
        return classify(frames, projector, model)

    def test_history_reset(self):
        person = (0, Path('one.obj'), [0, 0, 10, 10])
        other = (1, Path('two.obj'), [20, 20, 30, 30])
        frames = [(i, i / 30, [person]) for i in range(31)]
        for gap in ([], [person, other], [other]):
            rows = self.labels(frames + [(31, 31 / 30, gap), (32, 32 / 30, [person])])
            self.assertEqual(rows[28]['mode'], 'posture_only')
            self.assertEqual(rows[29]['mode'], 'temporal')
            self.assertEqual(rows[30]['window_start_frame'], 1)
            self.assertEqual(rows[-1]['mode'], 'posture_only')
            summary = summarize(rows)
            self.assertEqual(summary['temporal'], {'standing': 2})
            self.assertEqual(summary['frames_without_mesh'], int(not gap))

    def test_sparse_frames_cannot_trigger_motion(self):
        person = (0, Path('one.obj'), None)
        for step in (1, 30):
            rows = self.labels([(i * step, float(i), [person]) for i in range(40)])
            self.assertEqual(summarize(rows)['temporal'], {})


class ModelTests(unittest.TestCase):
    def test_reject_unknown_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'wrong.pth'
            file.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                ClassificationHead.load(file)

    @unittest.skipUnless(WEIGHTS.exists(), 'Run python -m pipeline.classification_head.download for inference tests')
    def test_pretrained_inference(self):
        torch.set_num_threads(2)
        head = ClassificationHead.load()
        rng = np.random.default_rng(123)
        window = rng.uniform(-1, 1, (30, 13, 2))
        row, = head.predict([window])
        self.assertEqual(tuple(row['scores']), LABELS)
        self.assertTrue(0 < row['score'] < 1)
        still, = head.predict([window[0]], static=True)
        self.assertEqual(list(still['scores']), ['standing', 'sitting', 'lying down'])
        with self.assertRaises(ValueError):
            list(head.predict([window[1:]]))


class HospitalTests(unittest.TestCase):
    def test_upstream_order(self):
        self.assertEqual(LABELS, ('standing', 'walking', 'sitting', 'lying down',
                                  'getting up', 'sitting down', 'falling down'))

    def test_three_d_movement(self):
        lying = [0, 1, 0, 0, 1]
        seated = [1, 0, 0, 0, 0]
        movement = np.linspace(lying, seated, 30)
        self.assertEqual(transition(movement), 'sitting up')
        self.assertEqual(transition(movement[::-1]), 'reclining')
        self.assertIsNone(transition(movement[:29]))
        roll = np.tile(np.array(lying, float), (30, 1))
        angles = np.linspace(0, np.pi / 2, len(roll))
        roll[:, 3], roll[:, 4] = np.sin(angles), np.cos(angles)
        self.assertEqual(transition(roll), 'rolling over')
        roll[:15] = roll[0]
        roll[15:] = roll[-1]
        self.assertIsNone(transition(roll))

    def test_no_forced_activity_or_fall_override(self):
        for label, movement, expected in [
                ('sitting', None, 'drinking'), ('falling down', 'reclining', 'falling down'),
                ('walking', None, 'walking'), ('lying down', 'sitting up', 'sitting up')]:
            row = dict(action=label, score=0.7, frame_index=99)
            resolve(row, movement, np.eye(60)[0])
            self.assertEqual(row['action'], expected)
            self.assertEqual(row['mobility'], label)
            if expected == 'sitting up':
                self.assertIsNone(row['score'])
        for probs in (np.eye(60)[29], np.full(60, 1 / 60)):
            row = dict(action='standing', score=0.7, frame_index=99)
            resolve(row, None, probs)
            self.assertIsNone(row['activity'])
            self.assertEqual(row['action'], 'standing')

    def test_no_reclining_from_same_descent_as_fall(self):
        rows = [dict(action='falling down', mobility='falling down', mode='temporal')]
        rows.extend(dict(action='reclining', mobility='lying down', mobility_score=0.8,
                         mode='temporal', score=None) for _ in range(60))
        suppress_post_fall_reclining(rows)
        self.assertEqual(rows[1]['action'], 'lying down')
        self.assertEqual(rows[59]['score'], 0.8)
        self.assertEqual(rows[60]['action'], 'reclining')

    def test_longer_history_reset(self):
        person = (0, Path('one.obj'), None)
        frames = [(i, i / 30, [person] if i != 100 else []) for i in range(201)]
        projector = Mock()
        projector.read.return_value = Pose(np.zeros((13, 2)), np.zeros((17, 3)), np.zeros(5))
        primary, secondary = Mock(), Mock()
        primary.predict.side_effect = lambda xs, static: [
            dict(action='sitting', score=0.8) for _ in xs]
        secondary.predict.side_effect = lambda xs: np.tile(np.eye(60)[1], (len(xs), 1))
        rows = classify(frames, projector, primary, secondary)
        self.assertEqual([r['frame_index'] for r in rows if r.get('activity')], [99, 200])
        self.assertEqual(rows[-1]['activity_window_start_frame'], 101)

    @unittest.skipUnless(NTU_WEIGHTS.exists(), 'Download the ST-GCN checkpoint first')
    def test_ntu_checkpoint(self):
        torch.set_num_threads(2)
        model = ActivityHead.load()
        poses = np.random.default_rng(55).random((2, 100, 17, 3))
        scores = model.predict(poses)
        self.assertEqual(scores.shape, (2, 60))
        np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(scores[1], model.predict(poses[1:])[0], atol=1e-5)
        self.assertEqual(ACTIVITIES[0], 'drinking')
        with self.assertRaises(ValueError):
            model.predict(poses[:, :-1])
