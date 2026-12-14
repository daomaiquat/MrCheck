"""Fetch only pinned public reference data; never execute downloaded code."""
import argparse
import json
from pathlib import Path
import urllib.request
from vi.model_pool.contracts import ROOT, sha256


def fetch(names=None):
    pins=json.loads((ROOT/'vi/data/select_overlap_sources_v1.json').read_text(encoding='utf-8'))
    for name in names or pins:
        spec=pins[name];dest=(ROOT/spec['path']).resolve()
        if not dest.is_relative_to(ROOT):raise ValueError('Unsafe reference destination')
        if dest.exists():
            if sha256(dest)!=spec['sha256']:raise ValueError(f'Existing reference checksum mismatch: {name}')
            print('ALREADY_VERIFIED',name,flush=True);continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        partial=dest.with_suffix(dest.suffix+'.partial')
        if partial.exists():raise FileExistsError(f'Review partial download before retry: {partial}')
        url=f'https://huggingface.co/datasets/{spec["repo_id"]}/resolve/{spec["revision"]}/{spec["file"]}'
        with urllib.request.urlopen(url,timeout=90) as response, partial.open('wb') as output:
            while chunk:=response.read(2**20):output.write(chunk)
        if sha256(partial)!=spec['sha256']:raise ValueError(f'Download checksum mismatch: {name}')
        partial.replace(dest);print('VERIFIED',name,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',nargs='+')
    fetch(parser.parse_args().sources)
