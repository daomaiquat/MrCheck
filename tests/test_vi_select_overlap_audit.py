from collections import defaultdict
from pathlib import Path
import pytest
from scripts.audit_vi_select_overlap import contained_matches, provenance, reference_rows, visible_html


def test_exact_candidate_inside_long_reference_preserves_word_boundaries():
    candidate=tuple('a b c d e f'.split())
    mapping=defaultdict(list);mapping[candidate].append(('p:0','target',candidate))
    anchors={6:mapping}
    assert contained_matches('prefix a b c d e f suffix'.split(),anchors)=={('p:0','target')}
    assert not contained_matches('prefix a b c d e ff suffix'.split(),anchors)


def test_html_data_is_not_executed_and_hidden_text_is_excluded():
    text=visible_html('<style>fake overlap</style><p>ti<b>ếng</b> Việt</p><script>fake source</script><p>dòng hai</p>')
    assert 'tiếng Việt' in text
    assert 'fake' not in text
    assert 'Việt\n' in text and 'dòng hai' in text


def test_parquet_projection_does_not_read_image_bytes(tmp_path):
    pa=pytest.importorskip('pyarrow')
    import pyarrow.parquet as pq
    path=tmp_path/'reference.parquet'
    pq.write_table(pa.table({'text':['văn bản'],'image':[b'not text']}),path)
    assert list(reference_rows(path,['text']))==[{'text':'văn bản'}]


def test_reference_cannot_claim_pinned_provenance_with_wrong_checksum():
    with pytest.raises(ValueError,match='source pin'):
        provenance('public_nrl_train',Path('not-opened'),'0'*64)
