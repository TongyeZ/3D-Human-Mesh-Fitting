import argparse
import json
from pathlib import Path
from . import data, inference, evaluation
from .common import write_json


def main():
    parser=argparse.ArgumentParser(description='GMDCSA-24 single-RGB pilot (use fresh output directories)')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('inspect'); p.add_argument('--root',required=True); p.add_argument('--out',required=True)
    p=sub.add_parser('split'); p.add_argument('--clips',required=True); p.add_argument('--out',required=True)
    p=sub.add_parser('extract'); p.add_argument('--root',required=True); p.add_argument('--clips',required=True); p.add_argument('--splits',required=True); p.add_argument('--out',required=True); p.add_argument('--hz',type=float,default=1.0)
    p=sub.add_parser('validate'); p.add_argument('--clips',required=True); p.add_argument('--splits',required=True); p.add_argument('--frames',required=True); p.add_argument('--out',required=True)
    p=sub.add_parser('doctor'); p.add_argument('--repo'); p.add_argument('--out')
    p=sub.add_parser('prepare'); p.add_argument('--frames',required=True); p.add_argument('--splits',required=True); p.add_argument('--repo',required=True); p.add_argument('--out',required=True); p.add_argument('--fold',type=int,default=1); p.add_argument('--partition',choices=['train','val','test'],default='train'); p.add_argument('--limit',type=int,default=8); p.add_argument('--protocol')
    p=sub.add_parser('fit'); p.add_argument('--run',required=True); p.add_argument('--repo',required=True); p.add_argument('--accept-noncommercial',action='store_true')
    p=sub.add_parser('contact-sheet'); p.add_argument('--run',required=True); p.add_argument('--out',required=True)
    p=sub.add_parser('evaluate'); p.add_argument('--selected',required=True); p.add_argument('--results'); p.add_argument('--annotations'); p.add_argument('--predictions'); p.add_argument('--out',required=True)
    a=parser.parse_args()
    try:
        if a.command=='inspect': result={'clips':len(data.inspect(a.root,a.out))}
        elif a.command=='split': result={'assignments':len(data.split(a.clips,a.out))}
        elif a.command=='extract': result={'frames':len(data.extract(a.root,a.clips,a.splits,a.out,a.hz))}
        elif a.command=='validate': result=data.audit(a.clips,a.splits,a.frames,a.out)
        elif a.command=='doctor':
            result=inference.doctor(a.repo)
            if a.out: write_json(a.out,result)
        elif a.command=='prepare':
            if a.limit<0: raise ValueError('--limit must be nonnegative (0 means all)')
            result={'run':str(inference.prepare(a.frames,a.splits,a.repo,a.out,a.fold,a.partition,a.limit,a.protocol))}
        elif a.command=='fit':
            inference.execute(a.run,a.repo,a.accept_noncommercial); result={'status':'completed; inspect results.jsonl for per-image outcomes'}
        elif a.command=='contact-sheet':
            inference.contact_sheet(a.run,a.out); result={'input_contact_sheet':a.out}
        elif a.command=='evaluate': result=evaluation.evaluate(a.selected,a.results,a.out,a.annotations,a.predictions)['overall']
        print(json.dumps(result,indent=2))
    except (ValueError,FileExistsError,FileNotFoundError,RuntimeError) as e:
        parser.exit(2,f'{type(e).__name__}: {e}\n')


if __name__=='__main__':
    main()
