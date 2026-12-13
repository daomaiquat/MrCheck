"""Validate downloaded SELECT results without executing code from the archive."""
import argparse
import json
from pathlib import Path
import stat
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vi.model_pool.contracts import (DATA, SNAPSHOTS, code_hashes, index_rows,
    journal, models, read_rows, row_id, sha256, write_json)
from vi.model_pool.evaluate import score_rows


def verify(archive, output):
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError(out)
    with ZipFile(archive) as z:
        names = z.namelist()
        if len(set(names)) != len(names):
            raise ValueError('Duplicate archive names')
        for info in z.infolist():
            target = (out / info.filename).resolve()
            if not target.is_relative_to(out) or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('Unsafe archive path')
        z.extractall(out)
    inputs_path = ROOT / DATA / 'select.inputs.jsonl'
    gold_path = ROOT / DATA / 'select.gold.jsonl'
    assert sha256(inputs_path) == SNAPSHOTS['select']['inputs']
    assert sha256(gold_path) == SNAPSHOTS['select']['gold']
    gold = read_rows(gold_path)
    inputs = index_rows(read_rows(inputs_path))
    assert len(inputs) == len(gold) == 1393
    assert sum(len(g['noise_slots']) for g in gold) == 1667
    summary = {'source_archive': str(Path(archive).resolve()), 'archive_sha256': sha256(archive),
               'split': 'select', 'n': 1393, 'gold_slots': 1667, 'models': {}}
    for key, spec in models().items():
        run = out / key / 'main/seed7'
        manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
        assert manifest['status'] == 'scored'
        assert manifest['scope'] == 'full' and manifest['limit'] == 0 and manifest['n'] == 1393
        assert manifest['split'] == 'select' and manifest['model'] == spec
        assert manifest['seed'] == 7 and manifest['dtype'] == 'float32'
        assert manifest['device'].startswith('cuda') and manifest['batch_size'] == 1
        assert manifest['input_sha256'] == SNAPSHOTS['select']['inputs']
        assert manifest['gold_sha256'] == SNAPSHOTS['select']['gold']
        assert manifest['model_files_sha256'] == spec['files_sha256']
        assert manifest['environment']['code_sha256'] == code_hashes()
        for name, expected in manifest['outputs_sha256'].items():
            assert sha256(run/name) == expected, (key, name)
        predictions = read_rows(run/'select.predictions.jsonl')
        assert len(predictions) == 1393
        assert set(index_rows(predictions)) == set(inputs)
        for p in predictions:
            assert inputs[row_id(p)]['text'] == p['text']
            if p['status'] != 'ok':
                assert p['prediction'] == p['text'] and p['error']
        report = json.loads((run/'select.report.json').read_text(encoding='utf-8'))
        metrics, per_sentence = score_rows(gold, predictions)
        for name, value in metrics.items():
            actual = report['metrics'][name]
            assert abs(actual-value) < 1e-12 if isinstance(value,float) else actual == value, (key,name)
        saved = index_rows(read_rows(run/'select.per_sentence.jsonl'))
        for row in per_sentence:
            stored = saved[row_id(row)]
            for name in ['tp','fp','fn','exact_primary','exact_multiref','changed','changed_tokens']:
                assert stored[name] == row[name], (key,row_id(row),name)
        summary['models'][key] = {'metrics':metrics, 'timing':manifest['timing'],
            'counts':manifest['counts'], 'environment':manifest['environment'],
            'device_name':manifest['device_name'], 'run_path':str(run)}
        journal(f'Verified Colab full SELECT {key}: N=1393; TP/FP/FN={metrics["tp"]}/{metrics["fp"]}/{metrics["fn"]}; '
                f'P={metrics["precision"]:.6f}; R={metrics["recall"]:.6f}; F0.5={metrics["f0.5"]:.6f}; '
                f'F1={metrics["f1"]:.6f}. All source/model/output hashes checked; local score recomputation matches.')
        print(key, json.dumps(metrics, ensure_ascii=False), flush=True)
        write_json(out/'verification.json',summary)
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    verify(args.archive,args.output)
