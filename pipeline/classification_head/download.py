"""Download and verify both public skeleton checkpoints."""
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .files import sha256

WEIGHTS = Path(__file__).resolve().parents[2] / 'external/classification_head' / 'tsstg-model.pth'
DIGEST = '1cac9a6da99d5d67da8ab58ee7633c5e923d85fba668673f028792819750a149'
URL = 'https://huggingface.co/Luanneee/TSSTG/resolve/main/tsstg-model.pth'
NTU_WEIGHTS = WEIGHTS.with_name('stgcn-ntu60.pth')
NTU_DIGEST = '484a394a50246032fef9694396096902909784e8618ccc845d2859dc2b952fea'
NTU_URL = ('https://download.openmmlab.com/mmaction/v1.0/skeleton/stgcn/'
           'stgcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d/'
           'stgcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221129-484a394a.pth')


def verify(path, digest=DIGEST):
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run python -m pipeline.classification_head.download')
    if sha256(path) != digest:
        raise ValueError(f'Model checksum mismatch: {path}')


def download(path=WEIGHTS, url=URL, digest=DIGEST):
    if path.exists():
        verify(path, digest)
        return
    path.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        with urlopen(url, timeout=90) as response:
            shutil.copyfileobj(response, tmp)
        tmp.flush()
        verify(Path(tmp.name), digest)
        with path.open('xb') as target:
            tmp.seek(0)
            shutil.copyfileobj(tmp, target)


if __name__ == '__main__':
    for target in [(WEIGHTS, URL, DIGEST), (NTU_WEIGHTS, NTU_URL, NTU_DIGEST)]:
        download(*target)
        print(f'Verified {target[0]}')
