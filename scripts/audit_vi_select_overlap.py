"""Stream known reference corpora against SELECT inputs and primary targets."""
import argparse
from collections import defaultdict
import csv
import json
from html.parser import HTMLParser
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
 ('public_coung_train','artifacts/overlap_public/coung21--vi-spelling-correction/train.csv',['source','target']),
 ('public_greennode_corpus','artifacts/overlap_public/GreenNode--zalo-ai-legal-text-retrieval-vn/corpus.jsonl',['title','text']),
 ('public_legal_content','artifacts/overlap_public/th1nhng0--vietnamese-legal-documents/data/content.parquet',['content_html']),
 ('public_financial_text','artifacts/overlap_public/kiethuynhanh--vnpdf-financial-reports-dataset/data/train-00000-of-00001.parquet',['text']),
]

UPSTREAM={
 'public_bmd':('bmd1905/error-correction-vi','vi_processed.csv'),
 'public_nrl_train':('nrl-ai/vn-spell-correction-train','train.jsonl'),
 'public_nrl_val':('nrl-ai/vn-spell-correction-train','val.jsonl'),
 'public_coung_train':('coung21/vi-spelling-correction','train.csv'),
 'public_greennode_corpus':('GreenNode/zalo-ai-legal-text-retrieval-vn','corpus.jsonl'),
 'public_legal_content':('th1nhng0/vietnamese-legal-documents','data/content.parquet'),
 'public_financial_text':('kiethuynhanh/vnpdf-financial-reports-dataset','data/train-00000-of-00001.parquet'),
}


class VisibleHTML(HTMLParser):
    """Extract text without running HTML; omit style/script contents."""
    def __init__(self):
        super().__init__(convert_charrefs=True);self.parts=[];self.hidden=0
    def handle_starttag(self,tag,attrs):
        if tag in {'script','style'}:self.hidden+=1
        if not self.hidden and tag in {'p','div','br','tr','td','li','h1','h2','h3','table'}:self.parts.append('\n')
    def handle_endtag(self,tag):
        if tag in {'script','style'}:self.hidden=max(0,self.hidden-1)
        if not self.hidden and tag in {'p','div','tr','td','li','h1','h2','h3','table'}:self.parts.append('\n')
    def handle_data(self,data):
        if not self.hidden:self.parts.append(data)


def visible_html(text):
    parser=VisibleHTML();parser.feed(text);parser.close()
    return ''.join(parser.parts)


def reference_rows(path,fields):
    if path.suffix=='.parquet':
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128,columns=fields):
            yield from batch.to_pylist()
    else:
        with path.open(encoding='utf-8-sig',newline='') as f:
            yield from (csv.DictReader(f) if path.suffix=='.csv' else (json.loads(l) for l in f if l.strip()))


def contained_matches(tokens,anchors):
    """Match whole normalized candidate token sequences inside larger fields."""
    result=set();values=tuple(tokens)
    for length,mapping in anchors.items():
        for i in range(len(values)-length+1):
            for rid,field,candidate in mapping.get(values[i:i+length],()):
                if (rid,field) not in result and values[i:i+len(candidate)]==candidate:
                    result.add((rid,field))
    return result


def provenance(name,path,digest):
    if name not in UPSTREAM:return None
    repo,filename=UPSTREAM[name]
    pins_path=Path(__file__).resolve().parents[1]/'vi/data/select_overlap_sources_v1.json'
    if pins_path.exists():
        spec=json.loads(pins_path.read_text(encoding='utf-8'))[name]
        if digest!=spec['sha256']:raise ValueError('Reference differs from committed source pin')
        return {'repo_id':repo,'revision':spec['revision'],'file':filename,'blob_id':spec['blob_id'],
            'lfs_sha256':spec['lfs_sha256'],'local_bytes_match_pinned_upstream':True,
            'url':f'https://huggingface.co/datasets/{repo}/tree/{spec["revision"]}'}
    meta=Path('artifacts/select_extended_sources')/(repo.replace('/','--')+'--dataset.json')
    if not meta.exists():return {'status':'upstream metadata unavailable; local SHA only'}
    d=json.loads(meta.read_text(encoding='utf-8'))
    s=next(s for s in d['siblings'] if s['rfilename']==filename)
    expected=s.get('lfs',{}).get('sha256')
    if expected:matched=digest==expected
    else:
        import hashlib
        content=path.read_bytes()
        matched=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()==s['blobId']
    if not matched:raise ValueError('Reference bytes differ from pinned upstream metadata')
    return {'repo_id':repo,'revision':d['sha'],'file':filename,'blob_id':s['blobId'],
        'lfs_sha256':expected,'local_bytes_match_pinned_upstream':True,
        'url':f'https://huggingface.co/datasets/{repo}/tree/{d["sha"]}'}


def grams(tokens,n=8):
    return (tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))


def audit(output):
    Path(output).mkdir(parents=True,exist_ok=False)
    path=DATA/'select.gold.jsonl'
    if sha256(path)!=SNAPSHOTS['select']['gold']:raise ValueError('Wrong SELECT gold')
    gold=read_rows(path);exact=defaultdict(set);inverted=defaultdict(set);anchors={}
    ids={f'{r["para_id"]}:{r["sent_idx"]}' for r in gold}
    for r in gold:
        rid=f'{r["para_id"]}:{r["sent_idx"]}'
        for field in ['text','target']:
            tokens=_normalize_for_ngram(r[field]);exact[' '.join(tokens)].add((rid,field))
            for gram in grams(tokens):inverted[gram].add((rid,field))
            if len(tokens)>=6:
                length=min(8,len(tokens));mapping=anchors.setdefault(length,defaultdict(list))
                mapping[tuple(tokens[:length])].append((rid,field,tuple(tokens)))
    report={'created_at':now(),'n':len(gold),'input_sha256':SNAPSHOTS['select']['inputs'],
        'gold_sha256':sha256(path),'ngram_size':8,
        'normalization':'NFC + lowercase + Unicode word regex; punctuation/whitespace ignored',
        'candidates':['input text','primary target'],'sources':{},
        'contained_exact_method':'full normalized candidate >=6 tokens occurs contiguously within a reference field; distinct from whole-field exact',
        'html_preprocessing':'HTMLParser strips markup/style/script; block tags become whitespace; no script execution',
        'unchecked_training_sources':[
            'TungCan exact training snapshot not identified/published in pinned model card',
            'BARTpho base correction checkpoint has no model card identifying its fine-tuning corpus',
            'ProtonX complete 2.2M/800K private/continued-training mixtures are not available',
            'Base-model pretraining corpora and all alternative SELECT references not fully scanned'],
        'action':'audit only; do not rewrite snapshot or split locks'}
    all_exact=set();all_ngram=set();all_contained=set()
    for name,filename,fields in SOURCES:
        p=Path(filename)
        if not p.exists():
            report['sources'][name]={'path':filename,'status':'missing'};continue
        digest=sha256(p);matched_exact=set();matched_gram=set();matched_contained=set();examples=[];exact_examples=[]
        count=texts=0
        for count,row in enumerate(reference_rows(p,fields),1):
            for field in fields:
                text=row.get(field)
                if not isinstance(text,str) or not text.strip():continue
                if field.endswith('_html'):text=visible_html(text)
                texts+=1;tokens=_normalize_for_ngram(text)
                e=set(exact.get(' '.join(tokens),()))
                contained=contained_matches(tokens,anchors)
                g=set()
                for gram in grams(tokens):g.update(inverted.get(gram,()))
                if (e or g) and len(examples)<10:
                    examples.append({'reference_row_1based':count,'reference_field':field,
                        'exact_select_fields':sorted(e),'ngram_select_fields':sorted(g)})
                if (e or contained) and len(exact_examples)<20:
                    exact_examples.append({'reference_row_1based':count,'reference_field':field,
                        'whole_field_exact':sorted(e),'contained_exact':sorted(contained),
                        'reference_id':row.get('para_id',row.get('_id',row.get('id')))})
                matched_exact.update(e);matched_gram.update(g)
                matched_contained.update(contained)
            if count%100000==0:print(name,count,flush=True)
        if not texts:raise ValueError(f'No text fields found in {filename}')
        exact_ids={i for i,_ in matched_exact};ngram_ids={i for i,_ in matched_gram}
        contained_ids={i for i,_ in matched_contained}
        all_exact.update(exact_ids);all_ngram.update(ngram_ids)
        all_contained.update(contained_ids)
        report['sources'][name]={'path':filename,'sha256':digest,'status':'full local scan',
            'rows':count,'texts':texts,'fields':fields,'exact_sentence_count':len(exact_ids),
            'ngram_sentence_count':len(ngram_ids),'exact_ids':sorted(exact_ids),
            'ngram_ids':sorted(ngram_ids),'examples':examples,'exact_examples':exact_examples,
            'contained_exact_sentence_count':len(contained_ids),'contained_exact_ids':sorted(contained_ids),
            'upstream':provenance(name,p,digest),
            'role':'public corpus associated with model family; training membership/version needs source verification'
                if name.startswith('public_') else 'repository training corpus; not proof of public checkpoint training data'}
        write_json(Path(output)/'overlap.report.json',report)
        print(name,'rows=',count,'exact=',len(exact_ids),'contained=',len(contained_ids),'8gram=',len(ngram_ids),flush=True)
    report['union']={'exact_sentence_count':len(all_exact),'ngram_sentence_count':len(all_ngram),
        'n':len(ids),'exact_ids':sorted(all_exact),'ngram_ids':sorted(all_ngram),
        'contained_exact_sentence_count':len(all_contained),'contained_exact_ids':sorted(all_contained)}
    report['interpretation']='No match cannot prove no training contamination; ngram hits may be common phrases. No model memorization conclusion.'
    write_json(Path(output)/'overlap.report.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    audit(parser.parse_args().output)
