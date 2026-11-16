import copy
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import av
import numpy as np
from PIL import Image

from pilot.common import read_rows,write_rows,write_json,confined,sha256
from pilot.data import inspect,make_folds,validate_splits,split,extract,audit
from pilot.evaluation import keypoint_error,mask_iou,evaluate
from pilot.inference import choose_samples,prepare


def clips():
    return [{'clip_id':f's{i}_{label}','actor_id':f's{i}','label':label,
             'video_path':f'{i}/{label}.mp4','video_sha256':f'hash_{i}_{label}'}
            for i in range(1,5) for label in ['ADL','Fall']]


class SplitTests(unittest.TestCase):
    def test_four_folds_complete_and_disjoint(self):
        source=clips(); rows=make_folds(source)
        self.assertEqual(len(rows),32)
        self.assertTrue(validate_splits(source,rows))
        for fold in range(1,5):
            group=[r for r in rows if r['fold']==fold]
            self.assertEqual(sum(r['split']=='train' for r in group),4)
            self.assertEqual(sum(r['split']=='test' for r in group),2)

    def test_cross_actor_byte_duplicate_rejected(self):
        source=clips();source[2]['video_sha256']=source[0]['video_sha256']
        with self.assertRaisesRegex(ValueError,'Leakage'): make_folds(source)

    def test_missing_clip_and_wrong_ownership(self):
        source=clips();rows=make_folds(source)
        with self.assertRaises(ValueError): validate_splits(source,rows[:-1])
        rows[0]['split']='train'
        with self.assertRaises(ValueError): validate_splits(source,rows)

    def test_bad_actor_and_missing_fold(self):
        source=clips();rows=make_folds(source)
        rows[0]['actor_id']='s9'
        with self.assertRaises(ValueError): validate_splits(source,rows)
        with self.assertRaises(ValueError): validate_splits(source,[])

    def test_fail_closed_output_and_paths(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.json';write_json(p,{'a':1})
            with self.assertRaises(FileExistsError): write_json(p,{'a':2})
            with self.assertRaises(ValueError): confined(d,'../escape')


class MetricsTests(unittest.TestCase):
    def test_mesh_export_numeric_roundtrip_and_invalid_faces(self):
        from pilot.mesh import export_mesh
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);v=np.array([[[0.,0.,2.],[1.,0.,2.],[0.,1.,2.]]]);f=np.array([[0,1,2]]);K=np.eye(3)
            export_mesh(p/'valid',v,f,K)
            with np.load(p/'valid/mesh.npz',allow_pickle=False) as result:
                np.testing.assert_array_equal(result['vertices'],v)
            self.assertIn('f 1 2 3',(p/'valid/person_00.obj').read_text())
            with self.assertRaises(ValueError):export_mesh(p/'invalid',v,np.array([[0,1,3]]),K)
            with self.assertRaises(ValueError):export_mesh(p/'fractional',v,np.array([[0.,1.,2.]]),K)

    def test_keypoints_known_error_and_visibility(self):
        self.assertEqual(keypoint_error([[3,4],[999,999]],[[0,0,1],[0,0,0]]),5)
        self.assertIsNone(keypoint_error([[0,0]],[[0,0,0]]))
        with self.assertRaises(ValueError): keypoint_error([[float('nan'),0]],[[0,0,1]])

    def test_masks_known_overlap(self):
        self.assertAlmostEqual(mask_iou([[1,1],[0,0]],[[1,0],[1,0]]),1/3)
        self.assertIsNone(mask_iou([[0]],[[0]]))
        with self.assertRaises(ValueError): mask_iou([[1]],[[1,0]])

    def test_missing_results_count_as_not_run(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);p=d/'selected.jsonl'
            write_rows(p,[{'sample_id':'a','actor_id':'s1','clip_id':'c1','label':'ADL'}])
            report=evaluate(p,None,d/'eval')
            self.assertEqual(report['overall']['success'],0)
            self.assertEqual(report['overall']['failure_rate'],1)
            self.assertIsNone(report['overall']['keypoint_error_px_mean'])


class VideoIntegrationTests(unittest.TestCase):
    def test_real_codec_manifest_sampling_audit_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);root=d/'raw';root.mkdir()
            for actor in range(1,5):
                for label in ['ADL','Fall']:
                    directory=root/f'Subject {actor}'/label;directory.mkdir(parents=True)
                    with (directory.parent/f'{label}.csv').open('w') as f:
                        f.write('File Name,Length,Description\n01.mp4,2 sec,Test motion, extra comma\n')
                    with av.open(str(directory/'01.mp4'),'w') as c:
                        s=c.add_stream('mpeg4',rate=4);s.width=64;s.height=48;s.pix_fmt='yuv420p'
                        for i in range(8):
                            rng=np.random.default_rng(actor*100+(10 if label=='Fall' else 0)+i)
                            frame=av.VideoFrame.from_ndarray(rng.integers(0,255,(48,64,3),dtype=np.uint8),format='rgb24')
                            for packet in s.encode(frame): c.mux(packet)
                        for packet in s.encode(): c.mux(packet)
            inspect(root,d/'manifest')
            cp=d/'manifest/clips.jsonl';sp=d/'splits/splits.jsonl'
            split(cp,d/'splits')
            rows=extract(root,cp,sp,d/'frames',1)
            self.assertEqual(len(rows),16)
            self.assertEqual(rows[1]['frame_index'],4)
            self.assertAlmostEqual(rows[1]['timestamp_s'],1)
            report=audit(cp,sp,d/'frames/frames.jsonl',d/'audit')
            self.assertEqual(report['frames'],16)
            chosen=choose_samples(rows,read_rows(sp),1,'train',4)
            self.assertEqual({r['actor_id'] for r in chosen},{'s3','s4'})
            self.assertEqual({r['label'] for r in chosen},{'ADL','Fall'})
            repo=d/'repo';(repo/'annyfit/configs/demo').mkdir(parents=True)
            (repo/'annyfit/configs/demo/multihmr.yaml').write_text('logger:\n  save_dir: ignored\n  name: ignored\ndata: {}\nstages: []\n')
            from pilot.inference import FIT_COMMIT
            with patch('pilot.inference.revision',return_value=FIT_COMMIT):
                prepared=prepare(d/'frames/frames.jsonl',sp,repo,d/'run',1,'train',4)
                self.assertEqual(len(read_rows(prepared/'selected.jsonl')),4)
                self.assertEqual(len(list((prepared/'images').glob('*.png'))),4)
                with self.assertRaisesRegex(ValueError,'protocol'):
                    prepare(d/'frames/frames.jsonl',sp,repo,d/'test-run',1,'test',1)
                with self.assertRaises(FileExistsError):
                    prepare(d/'frames/frames.jsonl',sp,repo,d/'run',1,'train',4)
            with (d/'frames'/rows[0]['image_path']).open('ab') as f: f.write(b'tamper')
            with self.assertRaisesRegex(ValueError,'changed'): audit(cp,sp,d/'frames/frames.jsonl',d/'bad-audit')

    def test_explicit_csv_repairs_and_content_guards(self):
        from pilot.data import metadata,CSV_REPAIRS
        import csv
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            key=('Subject 2/Fall.csv','24.mp4')
            original,corrected=CSV_REPAIRS[key]
            p=root/key[0];p.parent.mkdir()
            with p.open('w',newline='') as f:
                writer=csv.writer(f);writer.writerow(['File Name','Length','Time of Recording','Attire','Description']);writer.writerow(original)
            records,warnings,_=metadata(root)
            self.assertEqual(records['Subject 2/Fall/24.mp4']['Attire'],'T-Shirt & Pants 2')
            self.assertEqual(len(warnings),1)
            p.write_text(p.read_text().replace('T-Shirt & Pants 2','changed'))
            with self.assertRaisesRegex(ValueError,'changed'):metadata(root)


if __name__=='__main__': unittest.main()
