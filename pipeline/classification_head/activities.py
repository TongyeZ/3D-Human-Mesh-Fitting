"""MMAction2 ST-GCN, NTU60 cross-subject joint-2D checkpoint.

Model spec: github.com/open-mmlab/mmaction2/tree/main/configs/skeleton/stgcn
The classifier always competes over all 60 classes before filtering.
"""
import numpy as np
import torch
from torch import nn

from .download import NTU_DIGEST, NTU_WEIGHTS, verify

# Zero-based IDs in tools/data/skeleton/label_map_ntu60.txt.
ACTIVITIES = {
    0: 'drinking', 1: 'eating', 2: 'brushing teeth', 3: 'brushing hair',
    5: 'picking something up', 10: 'reading', 11: 'writing', 22: 'waving',
    27: 'talking on the phone', 28: 'using a phone or tablet',
    33: 'rubbing hands', 36: 'wiping face',
}
LENGTH = 100
MIN_SCORE = 0.5


def temporal(cin, cout, kernel, stride):
    from collections import OrderedDict
    return nn.Sequential(OrderedDict([
        ('conv', nn.Conv2d(cin, cout, (kernel, 1), (stride, 1), (kernel // 2, 0))),
        ('bn', nn.BatchNorm2d(cout)),
    ]))


class GraphBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        stride = 2 if cin != 3 and cin != cout else 1
        self.gcn = nn.Module()
        self.gcn.register_buffer('A', torch.zeros(3, 17, 17))
        self.gcn.PA = nn.Parameter(torch.ones_like(self.gcn.A))
        self.gcn.conv = nn.Conv2d(cin, cout * 3, 1)
        self.gcn.bn = nn.BatchNorm2d(cout)
        self.tcn = temporal(cout, cout, 9, stride)
        self.residual = None if cin == 3 else nn.Identity()
        if stride == 2:
            self.residual = temporal(cin, cout, 1, stride)

    def forward(self, x):
        g = self.gcn
        features = g.conv(x).unflatten(1, (3, -1))
        spatial = torch.einsum('bkctv,kvw->bctw', features, g.A * g.PA)
        y = self.tcn(g.bn(spatial).relu())
        if self.residual is not None:
            y = y + self.residual(x)
        return y.relu()


class ActivityHead(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [3] + [64] * 4 + [128] * 3 + [256] * 3
        self.backbone = nn.Module()
        self.backbone.data_bn = nn.BatchNorm1d(51)
        self.backbone.gcn = nn.Sequential(
            *(GraphBlock(a, b) for a, b in zip(widths, widths[1:])))
        self.cls_head = nn.Module()
        self.cls_head.fc = nn.Linear(256, 60)

    @classmethod
    def load(cls, path=NTU_WEIGHTS):
        verify(path, NTU_DIGEST)
        state = torch.load(path, weights_only=True, map_location='cpu')['state_dict']
        model = cls()
        model.load_state_dict(state, strict=True)
        return model.eval()

    def forward(self, x):
        # MMAction2 FormatGCNInput pads an absent second person with zeros.
        batch = x.size(0)
        x = torch.cat((x, torch.zeros_like(x)))
        x = self.backbone.data_bn(x.flatten(2).transpose(1, 2))
        x = x.unflatten(1, (17, 3)).permute(0, 2, 3, 1)
        x = self.backbone.gcn(x).mean(dim=(2, 3))
        return self.cls_head.fc(x.view(2, batch, -1).mean(dim=0))

    @torch.inference_mode()
    def predict(self, windows):
        poses = torch.as_tensor(np.stack(windows), dtype=torch.float32)
        if poses.shape[1:] != (LENGTH, 17, 3) or not torch.isfinite(poses).all():
            raise ValueError('Expected finite 100 x 17 x 3 activity windows')
        probs = self(poses).softmax(dim=1).numpy()
        if not np.isfinite(probs).all():
            raise ValueError('Invalid activity scores')
        return probs


def select_activity(probs, mobility):
    """An unrelated top class, uncertain score or mobility event takes precedence."""
    top = int(np.argmax(probs))
    if mobility in ('sitting', 'standing') and probs[top] >= MIN_SCORE:
        return ACTIVITIES.get(top)
    return None
