"""Export verified numeric camera-space geometry without pickled objects."""
from pathlib import Path
import numpy as np


def export_mesh(destination,vertices,faces,K):
    vertices=np.asarray(vertices)
    faces=np.asarray(faces)
    K=np.asarray(K).reshape(3,3)
    if vertices.ndim!=3 or vertices.shape[-1]!=3 or not vertices.shape[0] or not vertices.shape[1]:
        raise ValueError('Expected nonempty person x vertex x 3 geometry')
    if faces.ndim!=2 or faces.shape[1]!=3 or not len(faces) or not np.issubdtype(faces.dtype,np.integer):
        raise ValueError('Expected integer triangular faces')
    if not np.isfinite(vertices).all() or not np.isfinite(K).all():
        raise ValueError('Non-finite fitted geometry/camera')
    if faces.min()<0 or faces.max()>=vertices.shape[1]:
        raise ValueError('Invalid mesh vertex indices')
    if K[0,0]<=0 or K[1,1]<=0 or not np.allclose(K[2],[0,0,1]):
        raise ValueError('Invalid perspective camera intrinsics')
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(destination/'mesh.npz',vertices=vertices,faces=faces,K=K)
    for person,v in enumerate(vertices):
        with (destination/f'person_{person:02d}.obj').open('x') as f:
            f.write('# Anny-Fit camera-space vertices; units follow upstream (meters)\n')
            for x,y,z in v: f.write(f'v {x:.9g} {y:.9g} {z:.9g}\n')
            for a,b,c in faces+1: f.write(f'f {a} {b} {c}\n')
