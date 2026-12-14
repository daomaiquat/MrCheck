"""Save top-1/top-3 without gold, then score in a separate command."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from vi.model_pool.contracts import (ROOT, DATA, SNAPSHOTS, environment, index_rows,
    journal, load_inputs, models, now, read_rows, row_id, sha256, write_json, write_rows)
from vi.model_pool.predict import (Seq2SeqRunner, generation_config, output_details,
                                   prepare_text, resolve_checkpoint)
from vi.model_pool.evaluate import exact_multiref, score_rows
from vi.data.gector_tags import tokenize
from vi.evaluation.slot_metrics import VsecScorer

HERE = Path(__file__).parent
FIXTURE = Path('data_vi/fixtures/model_pool_diagnostics_v1')


def registry():
    return models() | json.loads((HERE/'models.json').read_text(encoding='utf-8'))


def source_hashes():
    paths = [*HERE.glob('*.py'), HERE/'models.json', HERE/'experiment_lock.json']
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(paths)}


def checked_inputs(dataset, limit):
    if dataset == 'select':
        return load_inputs(DATA/'select.inputs.jsonl', 'select', limit), SNAPSHOTS['select']['inputs']
    lock = json.loads((HERE/'experiment_lock.json').read_text(encoding='utf-8'))
    path = FIXTURE/'inputs.jsonl'
    if sha256(path) != lock['diagnostic_inputs_sha256']:
        raise ValueError('Diagnostic input checksum mismatch')
    rows = read_rows(path)
    if len(rows) != lock['n_diagnostics'] or any(set(r) != {'para_id','sent_idx','text'} for r in rows):
        raise ValueError('Diagnostic inputs must contain only ID and text')
    index_rows(rows)
    return rows[:limit] if limit else rows, sha256(path)


class Runner(Seq2SeqRunner):
    def __init__(self, spec, path, device):
        import torch
        from transformers import AutoModelForSeq2SeqLM, BartphoTokenizer, PreTrainedTokenizerFast
        self.torch, self.device, self.spec = torch, device, spec
        loader = BartphoTokenizer if spec.get('tokenizer_loader') == 'bartpho' else PreTrainedTokenizerFast
        self.tokenizer = loader.from_pretrained(path, local_files_only=True,
            trust_remote_code=False, model_input_names=['input_ids','attention_mask'])
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True,
            trust_remote_code=False, dtype=torch.float32).to(device).eval()
        self.generation_defaults = self.model.generation_config.to_dict()
        self.last_latency = None

    def many(self, text, mode):
        prepared = prepare_text(text, self.spec)
        row = {'model_input':prepared, 'status':'ok', 'error':None,
               'input_tokens':None, 'generation':None, 'generations':[]}
        start = time.perf_counter()
        self.sync()
        try:
            encoded = self.tokenizer(prepared, return_tensors='pt', truncation=False)
            n = int(encoded['input_ids'].shape[1]); row['input_tokens'] = n
            if n > self.spec['max_input_tokens']:
                row.update(status='too_long', error='input_token_limit; original fallback')
            else:
                config = generation_config(self.spec, n)
                if mode == 'beam4_top3':
                    config.update(num_beams=4, num_return_sequences=3, early_stopping=True)
                row['generation'] = config
                with self.torch.inference_mode():
                    output = self.model.generate(**{k:v.to(self.device) for k,v in encoded.items()}, **config)
                for rank, sequence in enumerate(output):
                    raw = self.tokenizer.decode(sequence, skip_special_tokens=True)
                    gc = self.model.generation_config
                    detail = output_details(sequence.tolist(), decoder_start_token_id=gc.decoder_start_token_id,
                        eos_token_id=gc.eos_token_id, pad_token_id=gc.pad_token_id,
                        budget=config.get('max_new_tokens',config.get('max_length',0)-1))
                    row['generations'].append({'rank':rank,'raw_output':raw,
                        'prediction':raw if raw.strip() else text,
                        'status':'ok' if raw.strip() else 'empty', **detail})
                if not row['generations'][0]['raw_output'].strip():
                    row.update(status='empty', error='empty_decode; original fallback')
        except Exception as error:
            row.update(status='runtime_error', error=f'{type(error).__name__}: {error}')
            row['generations'] = []
            if self.device.startswith('cuda'):
                self.torch.cuda.empty_cache()
        finally:
            self.sync()
            row['latency_seconds'] = time.perf_counter()-start
        if not row['generations']:
            row['generations'] = [{'rank':0,'raw_output':None,'prediction':text,
                'status':row['status'],'output_tokens':0,'eos':False,'hit_output_cap':False}]
        row['prediction'] = row['generations'][0]['prediction']
        return row


def predict(key, output, dataset='select', mode='main', limit=0, device='cuda', local_model=None):
    import numpy as np
    import torch
    if device == 'cpu' and not limit:
        raise ValueError('CPU is only for limited integration smoke')
    rows, digest = checked_inputs(dataset, limit)
    spec = registry()[key]
    out = Path(output); out.mkdir(parents=True,exist_ok=False)
    manifest = {'status':'prepared_before_inference','created_at':now(),'model_key':key,
        'model':spec,'dataset':dataset,'mode':mode,'n':len(rows),'limit':limit,
        'input_sha256':digest,'seed':7,'dtype':'float32','batch_size':1,
        'device':device,'quantization':None,'environment':environment(),
        'extra_code_sha256':source_hashes(),'fallback':'original; included in denominator',
        'parser':'direct decoded text; rank0 top1; no gold selection',
        'experiment_lock_sha256':sha256(HERE/'experiment_lock.json')}
    write_json(out/'manifest.json',manifest)
    for name in manifest['environment']['code_sha256'] | manifest['extra_code_sha256']:
        p=out/'runner_source'/name; p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes((ROOT/name).read_bytes())
    try:
        torch.manual_seed(7); torch.set_num_threads(2)
        if device.startswith('cuda'): torch.cuda.manual_seed_all(7)
        start=time.perf_counter()
        path,hashes=resolve_checkpoint(spec,local_model)
        runner=Runner(spec,path,device)
        manifest['model_files_sha256']=hashes
        if (Path(path)/'spiece.model').exists():
            runner.verify_tokenizer(path,rows)
            manifest['tokenizer_parity']='first 6 vs original SentencePiece passed'
        else:
            manifest['tokenizer_parity']='not available; all published tokenizer files SHA-verified'
        manifest['load_seconds']=time.perf_counter()-start
        manifest['checkpoint_generation_defaults']=runner.generation_defaults
        manifest['device_name']=torch.cuda.get_device_name(device) if device.startswith('cuda') else 'CPU'
        start=time.perf_counter(); warm=runner.many(rows[0]['text'],mode)
        manifest['warmup_seconds']=time.perf_counter()-start
        if warm['status']=='runtime_error': raise RuntimeError(warm['error'])
        if device.startswith('cuda'): torch.cuda.reset_peak_memory_stats(device)
        latencies=[]; counts=Counter(); start=time.perf_counter()
        partial=out/'predictions.partial.jsonl'
        with partial.open('w',encoding='utf-8',newline='\n') as f:
            for i,row in enumerate(rows,1):
                result=runner.many(row['text'],mode)
                counts[result['status']]+=1
                counts['capped_sequences']+=sum(bool(g['hit_output_cap']) for g in result['generations'])
                latencies.append(result['latency_seconds'])
                f.write(json.dumps(row|result,ensure_ascii=False)+'\n');f.flush()
                if i%25==0 or i==len(rows):
                    print(f'{key}/{dataset}/{mode}: {i}/{len(rows)} [{time.perf_counter()-start:.1f}s]',flush=True)
        partial.replace(out/'predictions.jsonl')
        elapsed=time.perf_counter()-start
        manifest.update(status='predictions_saved',saved_at=now(),predictions_sha256=sha256(out/'predictions.jsonl'),
            counts=dict(counts),timing={'inference_seconds':elapsed,'sentences_per_second':len(rows)/elapsed,
            'latency_p50_seconds':float(np.percentile(latencies,50)),
            'latency_p95_seconds':float(np.percentile(latencies,95)),
            'scope':'tokenize+generate+decode, synchronized CUDA, excludes warmup/load',
            'peak_vram_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.startswith('cuda') else None})
    except Exception as error:
        manifest.update(status='failed',error=f'{type(error).__name__}: {error}')
        write_json(out/'manifest.json',manifest); raise
    write_json(out/'manifest.json',manifest)
    journal(f'Extended {key}/{dataset}/{mode}; N={len(rows)}; predictions saved before gold; {manifest["counts"]}')
    return manifest


def oracle_rows(gold, predictions):
    """Union correct slot bits across beams; never combine into a top-1 score."""
    mapping=index_rows(predictions)
    if set(mapping)!=set(index_rows(gold)): raise ValueError('Oracle ID mismatch')
    exact=slots=unique=total=0; details=[]
    for g in gold:
        p=mapping[row_id(g)]
        if g['text']!=p['text']: raise ValueError('Oracle source text mismatch')
        generations=p['generations']
        if [b['rank'] for b in generations]!=list(range(len(generations))):
            raise ValueError('Beam ranks must be consecutive in model order')
        scorer=VsecScorer([g],punct_mode='keep'); bits=0; any_exact=False
        for b in generations:
            toks=tuple(tokenize(b['prediction'],'keep'))
            scorer.score([toks]); bits |= scorer._matches[(0,toks)][3]
            any_exact |= exact_multiref(g,b['prediction'])
        exact+=any_exact; slots+=bits.bit_count()
        distinct=len({b['prediction'] for b in generations});unique+=distinct;total+=len(generations)
        details.append({'para_id':g['para_id'],'sent_idx':g['sent_idx'],'text':g['text'],
            'oracle_exact':any_exact,'union_matched_slot_bits':bits,'unique_beams':distinct})
    n=len(gold);den=sum(len(g['noise_slots']) for g in gold)
    return {'n':n,'n_exact_any_beam':exact,'exact_any_beam_rate':exact/n,
        'union_correct_slots':slots,'gold_slots':den,'union_slot_recall':slots/den if den else None,
        'total_sequences':total,'total_unique_sequences':unique,
        'note':'oracle upper bound; union slots can occur in different beams; not deployable top1'},details


def score(run):
    out=Path(run);m=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    if m['status']!='predictions_saved' or sha256(out/'predictions.jsonl')!=m['predictions_sha256']:
        raise ValueError('Only immutable completed predictions may be scored')
    inputs,digest=checked_inputs(m['dataset'],m['limit'])
    if digest!=m['input_sha256']: raise ValueError('Source input hash mismatch')
    predictions=read_rows(out/'predictions.jsonl');mapping=index_rows(predictions)
    if set(mapping)!=set(index_rows(inputs)): raise ValueError('Prediction ID mismatch')
    for r in inputs:
        p=mapping[row_id(r)]
        if p['text']!=r['text'] or p['prediction']!=p['generations'][0]['prediction']:
            raise ValueError('Source/rank0 mismatch')
        if p['status']!='ok' and p['prediction']!=p['text']:
            raise ValueError('Non-original fallback')
    if m['dataset']=='select':
        path=DATA/'select.gold.jsonl'
        if sha256(path)!=SNAPSHOTS['select']['gold']: raise ValueError('Gold hash mismatch')
        all_gold=read_rows(path);gi=index_rows(all_gold)
        gold=[gi[row_id(r)] for r in inputs]
        metrics,per_sentence=score_rows(gold,predictions)
        oracle,oracle_details=oracle_rows(gold,predictions)
        write_rows(out/'oracle.per_sentence.jsonl',oracle_details)
    else:
        lock=json.loads((HERE/'experiment_lock.json').read_text(encoding='utf-8'))
        path=FIXTURE/'gold.jsonl'
        if sha256(path)!=lock['diagnostic_gold_sha256']: raise ValueError('Diagnostic gold hash mismatch')
        gi=index_rows(read_rows(path));per_sentence=[]
        for r in inputs:
            p=mapping[row_id(r)];g=gi[row_id(r)]
            if g['text']!=p['text']: raise ValueError('Diagnostic gold source mismatch')
            per_sentence.append(p|{'target':g['target'],'group':g['group'],
                'exact':p['prediction']==g['target'],
                'token_exact':tokenize(p['prediction'],'keep')==tokenize(g['target'],'keep'),
                'changed':p['prediction']!=p['text']})
        metrics={}
        for group in sorted({r['group'] for r in per_sentence}):
            rows=[r for r in per_sentence if r['group']==group];n=len(rows)
            metrics[group]={'n':n,'n_exact':sum(r['exact'] for r in rows),
                'exact_rate':sum(r['exact'] for r in rows)/n,
                'n_token_exact':sum(r['token_exact'] for r in rows),
                'n_changed':sum(r['changed'] for r in rows),
                'change_rate':sum(r['changed'] for r in rows)/n}
        oracle=None
    write_rows(out/'per_sentence.jsonl',per_sentence)
    report={'dataset':m['dataset'],'mode':m['mode'],'n':m['n'],'metrics':metrics,
        'beam_oracle':oracle,'counts':m['counts'],'timing':m['timing'],
        'diagnostic_scope':'authored exploratory fixtures; not representative population quality'}
    write_json(out/'report.json',report)
    m.update(status='scored',gold_sha256=sha256(path),scored_at=now())
    m['outputs_sha256']={p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}
    write_json(out/'manifest.json',m)
    journal(f'Extended {m["model_key"]}/{m["dataset"]}/{m["mode"]}; N={m["n"]}; metrics={metrics}; oracle={oracle}')
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('predict');p.add_argument('--model',choices=sorted(registry()),required=True)
    p.add_argument('--output',required=True);p.add_argument('--dataset',choices=['select','diagnostics'],default='select')
    p.add_argument('--mode',choices=['main','beam4_top3'],default='main')
    p.add_argument('--limit',type=int,default=0);p.add_argument('--device',default='cuda');p.add_argument('--local-model')
    p=commands.add_parser('score');p.add_argument('--run',required=True)
    args=vars(parser.parse_args());command=args.pop('command')
    if command=='score':score(**args)
    else:args['key']=args.pop('model');predict(**args)
