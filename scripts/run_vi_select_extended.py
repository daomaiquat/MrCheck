"""Fresh-process extended main, beam oracle and authored diagnostic experiments."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile
from vi.model_pool.contracts import now, write_json
from vi.model_pool_extra.runner import registry


def archive(out):
    target=out.with_suffix('.zip');partial=out.with_suffix('.partial.zip')
    with ZipFile(partial,'w',ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out).as_posix())
    partial.replace(target)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--models',nargs='+',default=list(registry()),choices=sorted(registry()))
    parser.add_argument('--device',default='cuda');parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    if args.limit<0 or len(set(args.models))!=len(args.models):parser.error('Use positive limit or zero and unique models')
    if not args.device.startswith('cuda') and not args.limit:parser.error('Full experiments require GPU')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    if out.with_suffix('.zip').exists():raise FileExistsError(out.with_suffix('.zip'))
    summary={'created_at':now(),'requested_n':args.limit or 1393,'runs':{}}
    try:
        for key in args.models:
            tasks=([('select','main')] if key in ['bmd_base','protonx_legal'] else [])
            tasks += [('select','beam4_top3'),('diagnostics','main')]
            for dataset,mode in tasks:
                name=f'{key}/{dataset}/{mode}';entry={'error':None,'report':None}
                summary['runs'][name]=entry
                try:
                    phases=[('smoke',min(args.limit or 6,6))]
                    if not args.limit:phases.append(('full',0))
                    for phase,limit in phases:
                        run=out/key/dataset/mode/phase
                        cmd=[sys.executable,'-u','-X','utf8','-m','vi.model_pool_extra.runner']
                        subprocess.run(cmd+['predict','--model',key,'--output',str(run),
                            '--dataset',dataset,'--mode',mode,'--limit',str(limit),'--device',args.device],check=True)
                        manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
                        # Gate only runtime/input/output integrity, never gold quality.
                        if phase=='smoke' and manifest['counts'].get('ok')!=limit:
                            raise RuntimeError('Smoke fallback event; review before full')
                        subprocess.run(cmd+['score','--run',str(run)],check=True)
                        entry['report']=json.loads((run/'report.json').read_text(encoding='utf-8'))
                except Exception as e:
                    entry['error']=f'{type(e).__name__}: {e}'
                    print(name,entry['error'],flush=True)
                write_json(out/'summary.json',summary)
            archive(out)
    finally:
        write_json(out/'summary.json',summary);archive(out)
    print('EXTENDED_COMPLETED',str(out.with_suffix('.zip')),flush=True)
    if any(e['error'] for e in summary['runs'].values()):raise SystemExit(1)


if __name__=='__main__':main()
