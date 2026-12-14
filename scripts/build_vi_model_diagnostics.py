"""Freeze small authored, exploratory probes before extended inference."""
import json
from pathlib import Path
from vi.model_pool.contracts import ROOT, now, sha256, write_json, write_rows

CLEAN = [
 'Lan đang đọc sách trong thư viện. Cô ấy ghi lại những ý chính để chuẩn bị cho buổi thảo luận.',
 'Minh đặt vé tàu đi Huế. Anh sẽ khởi hành lúc 08:30 sáng mai.',
 'Nhóm nghiên cứu thu thập 250 mẫu nước. Các mẫu được bảo quản ở nhiệt độ 4 độ C.',
 'Hà Nội có nhiều bảo tàng. Gia đình tôi dự định tham quan Bảo tàng Dân tộc học vào cuối tuần.',
 'Cơn mưa kéo dài khiến sân trường bị ngập. Vì vậy, nhà trường chuyển buổi sinh hoạt vào hội trường.',
 'Mai gửi báo cáo cho trưởng nhóm. Sau khi nhận góp ý, cô chỉnh sửa phần kết luận.',
 'Chiếc máy tính này có 16 GB RAM. Nó đáp ứng tốt nhu cầu học tập của Nam.',
 'Bác sĩ khuyên ông Bình nghỉ ngơi. Ông đã sắp xếp lại công việc để có thời gian hồi phục.',
 'Nguyễn Văn An đang làm bài tập trong thư viện.',
 'Mã hồ sơ của tôi là AB-2026-015.',
 'Tổng chi phí là 1.250.000 đồng, đã bao gồm thuế.',
 'Cuộc họp bắt đầu lúc 14:30 ngày 18/12/2026.',
 'Tôi mua 2,5 kg gạo và ba quả cam.',
 'Địa chỉ liên hệ là phòng 305, tòa nhà B.',
 'Cô giáo yêu cầu học sinh giữ gìn sách vở.',
 'Sông Hương chảy qua thành phố Huế.',
 'Chúng tôi đang phát triển một phần mềm xử lý tiếng Việt.',
 'Học sinh cần kiểm tra kết quả trước khi nộp bài.',
 'Bạn có thể gửi tài liệu cho tôi trước thứ Sáu không?',
 'Dù trời lạnh, các vận động viên vẫn hoàn thành buổi tập.',
 'Không được tự ý thay đổi số liệu trong báo cáo.',
 'Tôi thích đọc sách, nghe nhạc và đi bộ.',
 'Sản phẩm có thời hạn bảo hành 24 tháng.',
 'Chị Hạnh làm việc tại Đại học Quốc gia Hà Nội.',
]
OCR = [
 ('Học sinh đang học trong thư việп.', 'Học sinh đang học trong thư viện.'),
 ('Công ty công bố báo cáo nărn 2026.', 'Công ty công bố báo cáo năm 2026.'),
 ('Chúng tôi kiểm tra hệ th0ng điện.', 'Chúng tôi kiểm tra hệ thống điện.'),
 ('Người dân nộp hô sơ tại quầy tiếp nhận.', 'Người dân nộp hồ sơ tại quầy tiếp nhận.'),
 ('Giáo viên hướng dẫn học sinh làm bài tâp.', 'Giáo viên hướng dẫn học sinh làm bài tập.'),
 ('Thiết bị được bảo quản trong kho sạeh.', 'Thiết bị được bảo quản trong kho sạch.'),
 ('Nhà máy nâng cao chât lượng sản phẩm.', 'Nhà máy nâng cao chất lượng sản phẩm.'),
 ('Dữ liệu được lưu trữ trong rnấy tính.', 'Dữ liệu được lưu trữ trong máy tính.'),
]
TELEX = [
 ('Tooi ddang hocj tieengs Vieetj.', 'Tôi đang học tiếng Việt.'),
 ('Chungs tooi caanf kieerm tra keets quar.', 'Chúng tôi cần kiểm tra kết quả.'),
 ('Hocj sinh ddocj sachs trong thuw vieenj.', 'Học sinh đọc sách trong thư viện.'),
 ('Coong ngheej giusp tieets kieemj thowif gian.', 'Công nghệ giúp tiết kiệm thời gian.'),
 ('Bajn cos theer giups tooi khoong?', 'Bạn có thể giúp tôi không?'),
 ('Moij nguowif ddang chuaarn bij buwax toosi.', 'Mọi người đang chuẩn bị bữa tối.'),
 ('Tooi muoons mua mootj cuoons sachs mowis.', 'Tôi muốn mua một cuốn sách mới.'),
 ('Coo giaos ddang giangr baif.', 'Cô giáo đang giảng bài.'),
]
GRAMMAR = [
 ('Lan mua một chiếc đỏ áo. Cô mặc nó đến buổi họp.', 'Lan mua một chiếc áo đỏ. Cô mặc nó đến buổi họp.'),
 ('Minh đang tiếng Việt học. Anh luyện nói mỗi ngày.', 'Minh đang học tiếng Việt. Anh luyện nói mỗi ngày.'),
 ('Hà mua một chiếc gỗ bàn. Cô đặt nó cạnh cửa sổ.', 'Hà mua một chiếc bàn gỗ. Cô đặt nó cạnh cửa sổ.'),
 ('Nam đã hoàn thành bài tập. Vì vậy, anh ấy nộp đã bài cho cô giáo.', 'Nam đã hoàn thành bài tập. Vì vậy, anh ấy đã nộp bài cho cô giáo.'),
 ('Trời bắt đầu mưa. Chúng tôi vào đi trong nhà.', 'Trời bắt đầu mưa. Chúng tôi đi vào trong nhà.'),
 ('Mai muốn đọc cuốn sách mới. Cô mượn đã nó ở thư viện.', 'Mai muốn đọc cuốn sách mới. Cô đã mượn nó ở thư viện.'),
 ('Nhóm cần một căn yên tĩnh phòng. Họ dùng phòng đó để thảo luận.', 'Nhóm cần một căn phòng yên tĩnh. Họ dùng phòng đó để thảo luận.'),
 ('An chuẩn bị bữa sáng. Cậu một cốc nước uống trước khi ăn.', 'An chuẩn bị bữa sáng. Cậu uống một cốc nước trước khi ăn.'),
]


def build():
    if (ROOT/'vi/model_pool_extra/experiment_lock.json').exists():
        raise FileExistsError('Existing diagnostic lock is immutable; create a new fixture version')
    folder=ROOT/'data_vi/fixtures/model_pool_diagnostics_v1'
    folder.mkdir(parents=True,exist_ok=True)
    gold=[]
    for group,pairs in [('clean',[(s,s) for s in CLEAN]),('ocr_synthetic',OCR),
                        ('telex_raw_synthetic',TELEX),('grammar_two_sentence',GRAMMAR)]:
        for i,(text,target) in enumerate(pairs,1):
            gold.append({'para_id':f'diagnostic_v1_{group}_{i:02d}','sent_idx':0,
                         'text':text,'target':target,'group':group})
    inputs=[{k:r[k] for k in ('para_id','sent_idx','text')} for r in gold]
    write_rows(folder/'inputs.jsonl',inputs);write_rows(folder/'gold.jsonl',gold)
    write_json(ROOT/'vi/model_pool_extra/experiment_lock.json',{
        'created_at':now(),'version':1,'seed':7,'n_diagnostics':len(gold),
        'diagnostic_inputs_sha256':sha256(folder/'inputs.jsonl'),
        'diagnostic_gold_sha256':sha256(folder/'gold.jsonl'),
        'models':['nrl','tungcan_vit5','protonx_v14','bmd_base','protonx_legal'],
        'new_models_main':['bmd_base','protonx_legal'],
        'beam_config':{'num_beams':4,'num_return_sequences':3,'do_sample':False,'length_penalty':1.0},
        'beam_models':['nrl','tungcan_vit5','protonx_v14','bmd_base','protonx_legal'],
        'diagnostic_mode':'main','scope':'authored exploratory fixtures; not FINAL; not population estimates',
        'limitations':['Synthetic OCR/Telex not real OCR/keyboard distribution',
            'Grammar has one fixed reference; other valid rewrites may fail exact',
            'Two sentences processed jointly; no proof of cross-sentence reasoning',
            'Clean set small and authored; no general clean safety guarantee']})
    return gold


if __name__=='__main__':
    print('Frozen diagnostic rows:',len(build()))
