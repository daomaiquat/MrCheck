import json
from pathlib import Path
import pytest
from vi.model_pool_extra.runner import checked_inputs, oracle_rows
from vi.model_pool.contracts import ROOT


def gold(pid,text,target,slots):
    return {'para_id':pid,'sent_idx':0,'text':text,'target':target,'noise_slots':slots}


def test_oracle_unions_slots_without_claiming_exact():
    g=gold('a','bad worse','good better',[{'pos':[0,3],'gold':'good'},{'pos':[4,9],'gold':'better'}])
    p={'para_id':'a','sent_idx':0,'text':g['text'],'generations':[
        {'rank':0,'prediction':'good worse'},{'rank':1,'prediction':'bad better'},
        {'rank':2,'prediction':'bad worse'}]}
    result,rows=oracle_rows([g],[p])
    assert result['union_correct_slots']==2
    assert result['n_exact_any_beam']==0
    assert rows[0]['union_matched_slot_bits']==3
    assert result['total_unique_sequences']==3


def test_oracle_alternative_and_duplicate_beam():
    g=gold('a','bad word','good word',[{'pos':[0,3],'gold':'good','gold_alts':['great']}])
    p={'para_id':'a','sent_idx':0,'text':g['text'],'generations':[
        {'rank':0,'prediction':'bad word'},{'rank':1,'prediction':'great word'},
        {'rank':2,'prediction':'great word'}]}
    result,_=oracle_rows([g],[p])
    assert result['exact_any_beam_rate']==1
    assert result['total_sequences']==3 and result['total_unique_sequences']==2
    p['generations'][1]['rank']=9
    with pytest.raises(ValueError,match='ranks'):oracle_rows([g],[p])


def test_locked_diagnostics_have_no_gold_leakage():
    rows,digest=checked_inputs('diagnostics',0)
    lock=json.loads((ROOT/'vi/model_pool_extra/experiment_lock.json').read_text())
    assert len(rows)==48 and digest==lock['diagnostic_inputs_sha256']
    assert all(set(r)=={'para_id','sent_idx','text'} for r in rows)
    goldrows=[json.loads(l) for l in (ROOT/'data_vi/fixtures/model_pool_diagnostics_v1/gold.jsonl').read_text(encoding='utf-8').splitlines()]
    assert sum(r['group']=='clean' and r['text']==r['target'] for r in goldrows)==24
    assert sum(r['group']=='grammar_two_sentence' for r in goldrows)==8
    assert all(r['text']!=r['target'] for r in goldrows if r['group']!='clean')
