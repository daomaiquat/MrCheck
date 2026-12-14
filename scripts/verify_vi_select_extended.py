"""Verify a full extended result ZIP and independently recompute every score."""
import argparse
from collections import Counter
import json
from pathlib import Path
import stat
from zipfile import ZipFile
from vi.model_pool.contracts import (DATA, SNAPSHOTS, code_hashes, index_rows,
    journal, read_rows, row_id, sha256, write_json)
from vi.model_pool.evaluate import score_rows
from vi.model_pool_extra.runner import (FIXTURE, HERE, checked_inputs, oracle_rows,
                                       registry, source_hashes)
from vi.data.gector_tags import tokenize


def require(condition,message):
    if not condition:raise ValueError(message)


def verify(archive,output,model_keys=None):
    out=Path(output).resolve()
    if out.exists():raise FileExistsError(out)
    with ZipFile(archive) as z:
        require(len(z.namelist())==len(set(z.namelist())),'Duplicate ZIP names')
        for info in z.infolist():
            require((out/info.filename).resolve().is_relative_to(out),'Unsafe ZIP path')
            require(not stat.S_ISLNK(info.external_attr>>16),'ZIP symlink')
        z.extractall(out)
    root_summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    require(root_summary['requested_n']==1393,'Not a full experiment')
    selected=registry() if model_keys is None else {k:registry()[k] for k in model_keys}
    require(not any(e['error'] for name,e in root_summary['runs'].items()
        if name.split('/')[0] in selected),'Some requested runs failed')
    lock=json.loads((HERE/'experiment_lock.json').read_text(encoding='utf-8'))
    require(sha256(DATA/'select.gold.jsonl')==SNAPSHOTS['select']['gold'],'Wrong SELECT gold')
    require(sha256(FIXTURE/'gold.jsonl')==lock['diagnostic_gold_sha256'],'Wrong diagnostic gold')
    golds={'select':index_rows(read_rows(DATA/'select.gold.jsonl')),
           'diagnostics':index_rows(read_rows(FIXTURE/'gold.jsonl'))}
    result={'archive_sha256':sha256(archive),'n_select':1393,'runs':{},
        'requested_models':list(selected),'scope':'all five models' if model_keys is None else 'explicit subset',
        'experiment_lock_sha256':sha256(HERE/'experiment_lock.json')}
    expected=set()
    for key,spec in selected.items():
        tasks=([('select','main')] if key in lock['new_models_main'] else [])
        tasks += [('select','beam4_top3'),('diagnostics','main')]
        for dataset,mode in tasks:
            name=f'{key}/{dataset}/{mode}';expected.add(name)
            run=out/name/'full'
            m=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
            require(m['status']=='scored' and m['limit']==0,'Run not fully scored')
            require(m['model']==spec and m['model_key']==key,'Wrong model spec')
            require(m['dataset']==dataset and m['mode']==mode,'Wrong experiment mode')
            require(m['seed']==7 and m['dtype']=='float32' and m['batch_size']==1,'Wrong seed/dtype/batch')
            require(m['device'].startswith('cuda') and m['quantization'] is None,'Wrong device/quantization')
            require(m['model_files_sha256']==spec['files_sha256'],'Wrong checkpoint hashes')
            require(m['environment']['code_sha256']==code_hashes(),'Original code hash mismatch')
            require(m['extra_code_sha256']==source_hashes(),'Extended code hash mismatch')
            require(m['experiment_lock_sha256']==result['experiment_lock_sha256'],'Lock mismatch')
            for filename,digest in m['outputs_sha256'].items():
                target=(run/filename).resolve()
                require(target.is_relative_to(run.resolve()),'Unsafe manifest output path')
                require(sha256(target)==digest,f'Output checksum mismatch: {name}/{filename}')
            require(sha256(run/'predictions.jsonl')==m['predictions_sha256'],'Prediction checksum mismatch')
            inputs,input_hash=checked_inputs(dataset,0);pi=index_rows(read_rows(run/'predictions.jsonl'))
            require(m['input_sha256']==input_hash and m['n']==len(inputs),'Input mismatch')
            require(set(pi)==set(index_rows(inputs)),'ID universe mismatch')
            aligned=[]
            for r in inputs:
                p=pi[row_id(r)];require(p['text']==r['text'],'Source text mismatch')
                require(p['prediction']==p['generations'][0]['prediction'],'Wrong top1/rank0')
                require([b['rank'] for b in p['generations']]==list(range(len(p['generations']))),'Wrong beam ranks')
                if p['status']=='ok':
                    require(len(p['generations'])==(3 if mode=='beam4_top3' else 1),'Wrong beam count')
                else:require(p['prediction']==p['text'],'Wrong fallback')
                if p['generation'] and mode=='beam4_top3':
                    require(p['generation']['num_beams']==4 and p['generation']['num_return_sequences']==3,'Wrong beam config')
                for b in p['generations']:
                    require(isinstance(b['prediction'],str) and bool(b['prediction'].strip()),'Empty saved beam')
                aligned.append(p)
            counts=Counter(p['status'] for p in aligned)
            counts['capped_sequences']=sum(bool(b['hit_output_cap']) for p in aligned for b in p['generations'])
            require(dict(counts)==m['counts'],'Recomputed status/cap counts mismatch')
            report=json.loads((run/'report.json').read_text(encoding='utf-8'))
            if dataset=='select':
                gold=[golds[dataset][row_id(r)] for r in inputs]
                metrics,rows=score_rows(gold,aligned);oracle,oracle_rows_out=oracle_rows(gold,aligned)
                require(metrics==report['metrics'] and oracle==report['beam_oracle'],'Recomputed SELECT/oracle mismatch')
                stored=index_rows(read_rows(run/'per_sentence.jsonl'))
                for r in rows:
                    for field in ['tp','fp','fn','exact_primary','exact_multiref','changed','matched_slot_bits']:
                        require(r[field]==stored[row_id(r)][field],'Per-sentence metric mismatch')
                require(oracle_rows_out==read_rows(run/'oracle.per_sentence.jsonl'),'Per-sentence oracle mismatch')
            else:
                rows=[]
                for p in aligned:
                    g=golds[dataset][row_id(p)];require(g['text']==p['text'],'Diagnostic gold source mismatch')
                    rows.append({'group':g['group'],'exact':p['prediction']==g['target'],
                        'token_exact':tokenize(p['prediction'],'keep')==tokenize(g['target'],'keep'),
                        'changed':p['prediction']!=p['text']})
                metrics={}
                for group in sorted({r['group'] for r in rows}):
                    gr=[r for r in rows if r['group']==group];n=len(gr)
                    metrics[group]={'n':n,'n_exact':sum(r['exact'] for r in gr),
                        'exact_rate':sum(r['exact'] for r in gr)/n,'n_token_exact':sum(r['token_exact'] for r in gr),
                        'n_changed':sum(r['changed'] for r in gr),'change_rate':sum(r['changed'] for r in gr)/n}
                require(metrics==report['metrics'],'Recomputed diagnostic metric mismatch')
                oracle=None
            result['runs'][name]={'metrics':metrics,'beam_oracle':oracle,'counts':m['counts'],'timing':m['timing']}
            write_json(out/'verification.json',result)
            journal(f'Verified extended Colab {name}; N={len(inputs)}; recomputed metrics={metrics}; oracle={oracle}')
            print('VERIFIED',name,json.dumps(result['runs'][name],ensure_ascii=False),flush=True)
    require(expected<=set(root_summary['runs']),'Missing experiment in summary')
    if model_keys is None:require(set(root_summary['runs'])==expected,'Extra experiment in summary')
    result['all_requested_runs_verified']=True
    result['all_five_models_verified']=set(selected)==set(registry())
    write_json(out/'verification.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('archive');parser.add_argument('--output',required=True)
    parser.add_argument('--models',nargs='+',choices=sorted(registry()))
    args=parser.parse_args();verify(args.archive,args.output,args.models)
