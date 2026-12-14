"""Create an independent Colab delivery without modifying the historical bundle."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from scripts.package_vi_select_bundle import build, notebook, MANIFEST
from vi.model_pool.contracts import ROOT, sha256
from vi.model_pool_extra.runner import registry


def package(output):
    output=Path(output)
    for p in [output,output.with_suffix('.ipynb')]:
        if p.exists():raise FileExistsError(p)
    base=output.with_name(output.stem+'_base.zip');build(base)
    with ZipFile(base) as z:
        files={n:z.read(n) for n in z.namelist() if n!=MANIFEST}
        manifest=json.loads(z.read(MANIFEST))
    paths=[*sorted((ROOT/'vi/model_pool_extra').glob('*.py')),
        *sorted((ROOT/'vi/model_pool_extra').glob('*.json')),
        *sorted((ROOT/'data_vi/fixtures/model_pool_diagnostics_v1').glob('*.jsonl')),
        ROOT/'scripts/run_vi_select_extended.py',ROOT/'scripts/package_vi_select_extended.py']
    for p in paths:files[p.relative_to(ROOT).as_posix()]=p.read_bytes()
    nb=notebook()
    for cell in nb['cells']:
        source=''.join(cell['source'])
        source=source.replace('/content/vi_select_workspace','/content/vi_select_extra_workspace')
        source=source.replace("'vi_select_env'","'vi_select_extra_env'")
        source=source.replace('vi_select_colab_bundle.zip',output.name)
        source=source.replace('scripts.run_vi_select_benchmark','scripts.run_vi_select_extended')
        source=source.replace("'--full', '--device'","'--device'")
        source=source.replace("'--dtype', 'float32', ","")
        source=source.replace("'vi_select_results'","'vi_select_extended_results'")
        if cell['cell_type']=='markdown':
            source='# Extended SELECT + authored diagnostic probes\nFive frozen models; two added main runs; beam4 top3/oracle; separate diagnostics. FINAL stays locked.\n'
        cell['source']=source.splitlines(keepends=True)
        cell['id']=hashlib.sha256(source.encode()).hexdigest()[:12]
    files['vi_select_benchmark.ipynb']=(json.dumps(nb,ensure_ascii=False,indent=2)+'\n').encode()
    manifest['kind']='vi-select-extended-v1'
    manifest['expected_external']=[{'model_id':s['model_id'],'revision':s['revision'],'files_sha256':s['files_sha256']} for s in registry().values()]
    manifest['files_sha256']={n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
    with ZipFile(output,'w',ZIP_DEFLATED) as z:
        for n,b in sorted(files.items()):z.writestr(n,b)
        z.writestr(MANIFEST,json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    output.with_suffix('.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('EXTENDED_BUNDLE',output,sha256(output))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    package(parser.parse_args().output)
