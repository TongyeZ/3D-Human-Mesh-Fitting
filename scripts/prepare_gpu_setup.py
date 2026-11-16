"""Generate a version-pinned variant of the inspected installer; do not execute it."""
import argparse
import subprocess
from pathlib import Path

FIT='b03ec1920e3ad16828a40940338b401387e9d631'
ANNY='ff262ebfb5c947f39c5f363282120c29aa4f7eed'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    commit=subprocess.check_output(['git','-C',str(a.repo),'rev-parse','HEAD'],text=True).strip()
    if commit!=FIT: raise ValueError('Unexpected upstream revision')
    text=(a.repo/'scripts/install.sh').read_text()
    replacements={
        'pip install "anny[warp,examples]@git+https://github.com/naver/anny.git"':
        f'pip install "anny[warp,examples]@git+https://github.com/naver/anny.git@{ANNY}"',
        'pip install "numpy<2"':'pip install "numpy==1.26.4"',
        'pip install "git+https://github.com/laubravo/UniDepth.git"':'pip install -e submodules/UniDepth',
    }
    for old,new in replacements.items():
        if text.count(old)!=1: raise ValueError('Installer changed; inspect before generating')
        text=text.replace(old,new)
    text+='\npip install hydra-core==1.3.2 omegaconf==2.3.0 PyYAML==6.0.3\n'
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f: f.write(text)
    print(f'Prepared {a.out}; not executed. Run from the official repository root.')

if __name__=='__main__': main()
