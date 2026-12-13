"""CPU inference for the public GajuuzZ two-stream ST-GCN state dict.

Reference architecture and class order:
https://github.com/GajuuzZ/Human-Falling-Detect-Tracks
"""
import numpy as np
import torch
from torch import nn

from .download import WEIGHTS, verify

LABELS = ('standing', 'walking', 'sitting', 'lying down', 'getting up', 'sitting down', 'falling down')
POSTURES = (0, 2, 3)
WINDOW = 30


class Block(nn.Module):
    def __init__(self, cin, cout, first):
        super().__init__()
        stride = 2 if cin != cout and not first else 1
        self.gcn = nn.ModuleDict({'conv': nn.Conv2d(cin, 3 * cout, 1)})
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(cout), nn.ReLU(),
            nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0)),
            nn.BatchNorm2d(cout),
        )
        self.residual = None if first else nn.Identity()
        if stride == 2:
            self.residual = nn.Sequential(
                nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))

    def forward(self, x, graph):
        spatial = self.gcn['conv'](x).unflatten(1, (3, -1))
        temporal = self.tcn(torch.einsum('bkctv,kvw->bctw', spatial, graph))
        if self.residual is not None:
            temporal = temporal + self.residual(x)
        return temporal.relu()


class Stream(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # The checkpoint supplies the three adjacency matrices and edge weights.
        self.register_buffer('A', torch.zeros(3, 14, 14))
        self.data_bn = nn.BatchNorm1d(14 * channels)
        widths = [channels] + [64] * 4 + [128] * 3 + [256] * 3
        self.st_gcn_networks = nn.ModuleList(
            Block(a, b, i == 0) for i, (a, b) in enumerate(zip(widths, widths[1:])))
        self.edge_importance = nn.ParameterList(
            [nn.Parameter(torch.ones_like(self.A)) for _ in self.st_gcn_networks])

    def forward(self, x):
        # Batch x time x joint x feature -> batch x feature x time x joint.
        features = x.flatten(2).transpose(1, 2)
        x = self.data_bn(features).unflatten(1, (14, -1)).permute(0, 2, 3, 1)
        for layer, edges in zip(self.st_gcn_networks, self.edge_importance):
            x = layer(x, self.A * edges)
        return x.mean(dim=(2, 3))


class ClassificationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.pts_stream = Stream(3)
        self.mot_stream = Stream(2)
        self.fcn = nn.Linear(512, len(LABELS))

    @classmethod
    def load(cls, path=WEIGHTS):
        verify(path)
        model = cls()
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        return model.eval()

    def forward(self, xy):
        # No AlphaPose confidence accompanies mesh joints. Impute the per-joint
        # training means so these channels have zero standardized activation.
        means = self.pts_stream.data_bn.running_mean.view(14, 3)[:13, 2:]
        pts = torch.cat((xy, means.expand(*xy.shape[:-1], 1)), dim=-1)
        neck = pts[:, :, 1:3].mean(dim=2, keepdim=True)
        pts = torch.cat((pts, neck), dim=2)
        motion = pts[..., :2].diff(dim=1)
        features = torch.cat((self.pts_stream(pts), self.mot_stream(motion)), dim=1)
        return self.fcn(features).sigmoid()

    @torch.inference_mode()
    def predict(self, windows, static=False):
        xy = torch.as_tensor(np.stack(windows), dtype=torch.float32)
        if static:
            # A zero-motion baseline. Only expose the three static posture scores.
            xy = xy[:, None].expand(-1, WINDOW, -1, -1)
        if xy.shape[1:] != (WINDOW, 13, 2) or not torch.isfinite(xy).all():
            raise ValueError('Expected finite 30 x 13 x 2 normalized pose windows')
        scores = self(xy).numpy()
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite classifier scores')
        indices = POSTURES if static else range(len(LABELS))
        for row in scores:
            best = max(indices, key=lambda i: row[i])
            yield dict(mode='posture_only' if static else 'temporal',
                       action=LABELS[best], score=float(row[best]),
                       scores={LABELS[i]: float(row[i]) for i in indices})
