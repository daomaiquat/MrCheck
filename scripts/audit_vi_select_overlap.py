"""Stream known reference corpora against SELECT inputs and primary targets."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from vi.model_pool.contracts import DATA, SNAPSHOTS, now, read_rows, sha256, write_json
from vi.data.ngram_overlap import _normalize_for_ngram

SOURCES = [
 ('public_bmd', 'data_vi/raw/bmd1905--error-correction-vi/vi_processed.csv', ['correct_text','error_text']),
 ('public_nrl_train', 'data_vi/raw/nrl-ai--vn-spell-correction-train/train.jsonl', ['input','target']),
 ('public_nrl_val', 'data_vi/raw/nrl-ai--vn-spell-correction-train/val.jsonl', ['input','target']),
 ('repo_spelling_train','data_vi/spelling_model/train.jsonl',['text','target']),
 ('repo_grammar_train','data_vi/grammar_model/train.jsonl',['text','target']),
 ('repo_wiki_spelling_train','data_vi/wiki_spelling_train.jsonl',['text','target']),
 ('repo_wiki_grammar_train','data_vi/wiki_grammar_train.jsonl',['text','target']),
 ('repo_wiki_grammar_finetune_train','data_vi/wiki_grammar_finetune_train.jsonl',['text','target']),
]


def grams(tokens,n=8):
    return (tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))


def audit(output):
    path=DATA/'select.gold.jsonl'
    if sha256(path)!=SNAPSHOTS['select']['gold']:raise ValueError('Wrong SELECT gold')
    gold=read_rows(path);exact=defaultdict(set);inverted=defaultdict(set)
    ids={f'{r["para_id"]}:{r["sent_idx"]}' for r in gold}
    for r in gold:
        rid=f'{r["para_id"]}:{r["sent_idx"]}'
        for field in ['text','target']:
            tokens=_normalize_for_ngram(r[field]);exact[' '.join(tokens)].add((rid,field))
            for gram in grams(tokens):inverted[gram].add((rid,field))
    report={'created_at':now(),'n':len(gold),'input_sha256':SNAPSHOTS['select']['inputs'],
        'gold_sha256':sha256(path),'ngram_size':8,
        'normalization':'NFC + lowercase + Unicode word regex; punctuation/whitespace ignored',
        'candidates':['input text','primary target'],'sources':{},
        'unchecked_training_sources':[
            'TungCan VLSP/VGEC exact training snapshot not published in pinned model card',
            'BARTpho base correction checkpoint has no model card identifying its fine-tuning corpus',
            'ProtonX complete 2.2M/800K private/continued-training mixtures are not available',
            'Base-model pretraining corpora and all alternative SELECT references not fully scanned'],
        'action':'audit only; do not rewrite snapshot or split locks'}
    all_exact=set();all_ngram=set()
    for name,filename,fields in SOURCES:
        p=Path(filename)
        if not p.exists():
            report['sources'][name]={'path':filename,'status':'missing'};continue
        digest=sha256(p);matched_exact=set();matched_gram=set();examples=[]
        count=texts=0
        with p.open(encoding='utf-8-sig',newline='') as f:
            rows=csv.DictReader(f) if p.suffix=='.csv' else (json.loads(l) for l in f if l.strip())
            for count,row in enumerate(rows,1):
                for field in fields:
                    text=row.get(field)
                    if not isinstance(text,str) or not text.strip():continue
                    texts+=1;tokens=_normalize_for_ngram(text)
                    e=set(exact.get(' '.join(tokens),()))
                    g=set()
                    for gram in grams(tokens):g.update(inverted.get(gram,()))
                    if (e or g) and len(examples)<10:
                        examples.append({'reference_row_1based':count,'reference_field':field,
                            'exact_select_fields':sorted(e),'ngram_select_fields':sorted(g)})
                    matched_exact.update(e);matched_gram.update(g)
                if count%100000==0:print(name,count,flush=True)
        if not texts:raise ValueError(f'No text fields found in {filename}')
        exact_ids={i for i,_ in matched_exact};ngram_ids={i for i,_ in matched_gram}
        all_exact.update(exact_ids);all_ngram.update(ngram_ids)
        report['sources'][name]={'path':filename,'sha256':digest,'status':'full local scan',
            'rows':count,'texts':texts,'fields':fields,'exact_sentence_count':len(exact_ids),
            'ngram_sentence_count':len(ngram_ids),'exact_ids':sorted(exact_ids),
            'ngram_ids':sorted(ngram_ids),'examples':examples,
            'role':'public corpus associated with model family; training membership/version needs source verification'
                if name.startswith('public_') else 'repository training corpus; not proof of public checkpoint training data'}
        write_json(Path(output)/'overlap.report.json',report)
        print(name,'rows=',count,'exact=',len(exact_ids),'8gram=',len(ngram_ids),flush=True)
    report['union']={'exact_sentence_count':len(all_exact),'ngram_sentence_count':len(all_ngram),
        'n':len(ids),'exact_ids':sorted(all_exact),'ngram_ids':sorted(all_ngram)}
    report['interpretation']='No match cannot prove no training contamination; ngram hits may be common phrases. No model memorization conclusion.'
    write_json(Path(output)/'overlap.report.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    audit(parser.parse_args().output)
