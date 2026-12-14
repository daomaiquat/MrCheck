import json
from zipfile import ZipFile
import pytest
from scripts.export_vi_select_extended import export
from scripts.verify_vi_select_extended import verify


def test_export_cannot_present_subset_as_completed_five_model_run(tmp_path):
    run=tmp_path/'run';run.mkdir()
    (run/'verification.json').write_text(json.dumps({'all_requested_runs_verified':True,
        'all_five_models_verified':False}),encoding='utf-8')
    with pytest.raises(ValueError,match='complete five-model'):
        export(run,tmp_path/'none.zip',tmp_path/'report')
    assert not (tmp_path/'report').exists()


def test_downloaded_zip_is_checked_before_extracting_unsafe_path(tmp_path):
    archive=tmp_path/'unsafe.zip'
    with ZipFile(archive,'w') as z:z.writestr('../outside.txt','bad')
    with pytest.raises(ValueError,match='Unsafe ZIP'):
        verify(archive,tmp_path/'output')
    assert not (tmp_path/'outside.txt').exists()
