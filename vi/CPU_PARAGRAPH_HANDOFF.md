# Ghép pipeline đoạn Việt trên CPU — Run B

Giao việc mới ngày 12/12: đánh giá từng model trên SELECT và notebook Google
Colab nằm ở [SELECT_MODEL_BENCHMARK.md](SELECT_MODEL_BENCHMARK.md).

Branch: `feat/vi-cpu-paragraph-handoff`, nền `main@8673725`.
Triển khai phần bắt đầu ghép pipeline của tài liệu bàn giao: ứng viên top-1 từ
một checkpoint, đọc JSONL, lọc và ghép; chưa nối điểm/PLL của Run C.
Không sửa `common/`, schema, checkpoint hay manifest/khóa thí nghiệm cũ.

## Dùng pipeline

```python
from vi.pipeline import VietnamesePipeline, paragraph_from_text

results = VietnamesePipeline().process_files(
    "paragraphs.jsonl", "candidates.jsonl", source="gector_keep_0p5_e8"
)
selection = results[0].selection       # SelectionRecord
corrected = results[0].corrected_text

# Văn bản mới: NFC trước khi tính span; không chuẩn hóa lại văn bản đã có offset.
paragraph = paragraph_from_text("Lan mua 2 quyển sắch.\nLan giữ hóa đơn.")
```

`para_id` và `sent_id` phải tồn tại; `source_text` phải bằng chính xác lát cắt
span, kể cả khoảng trắng. Các lỗi này và beam rank thiếu làm lượt chạy thất bại,
không âm thầm bỏ dòng. File đoạn không được trùng ID hoặc có span lỗi thời.
Đầu ra sinh được chuẩn hóa theo quy tắc hiện có; câu gốc giữ nguyên.

Pool tự thêm câu gốc cho mọi vị trí. Loại ứng viên rỗng, nhiều câu hoặc làm thay
đổi ranh giới khi ghép vào toàn đoạn. `CandidateFeatures` lấy `ENTITY` và
`NUM_DATE` từ `multiset_signature`, giữ đúng số lần lặp. Chọn beam rank thấp
nhất còn hợp lệ **riêng từng nguồn**, thiếu ứng viên thì giữ gốc. Sau ghép chạy
`check_invariants`. Không gán điểm giả cho các trường chưa có.

NER hiện là regex/capitalization stub, không phải bộ nhận diện tên đầy đủ.
Pipeline bổ sung bảo vệ từ viết hoa đầu câu để tránh `Lan → Hoa`. Quy tắc này
cũng chặn sửa hợp lệ như `AAnh → Anh`; tham số `protect_initial_capital` được
ghi trong manifest. Thực thể nhận diện sẵn, ví dụ `TP.HCM`/`TPHCM`, dùng giá trị
chuẩn hóa của extractor. Chưa dùng ngoại lệ sửa tên theo ngữ cảnh hay guard nghĩa.
Run B vẫn có thể sửa sai nội dung, như ví dụ `nghien cuu → nghĩa của` của model.

## Đã chạy ngày 07/12/2026

Python 3.12, torch 2.12.1+cpu, transformers 5.14.1, pydantic 2.14.1;
CPU 2 threads, batch 8. Model: KEEP=0,5, epoch 8; detect=0,2/tag=0,1,
`non_keep`, tối đa 5 vòng, max input 128 subword; không thay ngưỡng.
Phiên bản Python patch và toàn bộ package thực tế nằm trong manifest/freeze.

| Phép chạy | Tập | Kết quả |
|---|---|---|
| A | Fixture repo: 2 đoạn / 12 câu | 2/2 identity, 2/2 invariants |
| Demo hợp đồng | 2 câu, ứng viên viết tay được ghi rõ | Sửa `sắch → sách`, giữ `Lan`, `2`, câu sau và newline |
| Nạp checkpoint thật | Fixture: 12 câu | 9 ứng viên; khớp 9/9 dòng bundle ngoài tên nguồn; không vượt token |
| B demo | 2 đoạn / 12 câu | 6 câu được sửa, TP=7/FP=2/FN=26; 0/3 câu không chú thích lỗi bị đổi |
| B Wikipedia TUNE smoke | 20 đoạn / 73 câu | TP=20/FP=5/FN=33; P=0,8000/R=0,3774/F1=0,5128 |

Danh sách 20 đoạn được cố định **trước suy luận**, SHA256(seed 42 + para_id),
bốn đoạn mỗi nguồn dữ liệu trong năm origin Wikipedia. Toàn bộ TUNE đủ điều
kiện có 2.642 đoạn / 9.735 câu; bảng trên **không phải đánh giá toàn bộ TUNE**.
Khóa danh sách và các ID nằm ở `runs/vi/cpu_handoff_tune_list/tune_list.json`.

Trên mẫu TUNE: 17 dòng ứng viên, duplicate rate=0; sửa được 20/53 slot trong pool
trước/sau lọc multiset, không câu nào quá giới hạn token. 0/4 đoạn hoàn toàn
sạch bị đổi; 1/39 câu không có slot bị đổi. Candidate position coverage=17/73
được báo riêng với gold-slot recall=20/53, không dùng lẫn hai mẫu số.
Thống kê độ phủ và trùng ứng viên theo nguồn được tính trước khi pool gộp bản
trùng; trường cross-source overlap dùng đúng bộ `(para_id, sent_id, text)`.
Gold coverage là hợp các slot có ứng viên sửa đúng, không phải Oracle chọn cả
đoạn. Chỉ số correction dùng `VsecScorer` hiện có và mọi gold reference của slot.
Các đếm `n_exact/n_changed` của scorer được ghi rõ đơn vị **đoạn**, không gọi là câu.

Bundle preview chọn 7 bản sửa; pipeline bảo thủ chọn 6 vì giữ `AAnh → Anh`.
Preview và pipeline đều không chọn ứng viên làm mất ranh giới ở câu dày lỗi.
Không chỉnh ngưỡng theo kết quả này. Chưa chạy C, Oracle, D/E/F hoặc FINAL.

## Chạy lại

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-vi-cpu.txt
Expand-Archive -LiteralPath D:\mrcheck_vi_keep_0p5_infer.zip -DestinationPath artifacts/vi_keep_0p5_infer
```

Chạy từ gốc repo. Dưới đây `python` là interpreter của `.venv`.
Mọi lệnh B/export đều từ chối ghi đè một thư mục kết quả không rỗng.

```powershell
python -X utf8 -m scripts.run_experiment --run A --input data_vi/fixtures/demo_paragraphs.jsonl --output runs/vi/replay_A

# Demo nhỏ không cần tải/nạp model (ứng viên viết tay, không dùng làm số đo model).
python -X utf8 -m vi.evaluation.paragraph_baseline --paragraphs data_vi/fixtures/cpu_paragraph_handoff/paragraphs.jsonl --candidates data_vi/fixtures/cpu_paragraph_handoff/candidates.jsonl --generation-manifest data_vi/fixtures/cpu_paragraph_handoff/manifest.json --output runs/vi/replay_contract

# Đọc ứng viên checkpoint thực đã có trong ZIP.
python -X utf8 -m vi.evaluation.paragraph_baseline --paragraphs artifacts/vi_keep_0p5_infer/demo/paragraphs.jsonl --candidates artifacts/vi_keep_0p5_infer/demo/candidates.jsonl --generation-manifest artifacts/vi_keep_0p5_infer/demo/manifest.json --output runs/vi/replay_bundle_B

# Sinh ứng viên thật và ghép trên đúng danh sách TUNE đã chọn trước.
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -X utf8 -m scripts.prepare_vi_paragraph_tune --output runs/vi/replay_tune_list
python -X utf8 -m vi.candidate_generators.gector_generator --paragraphs runs/vi/replay_tune_list/paragraphs.jsonl --checkpoint artifacts/vi_keep_0p5_infer/checkpoint/keep_0p5 --output runs/vi/replay_tune_candidates
python -X utf8 -m vi.evaluation.paragraph_baseline --paragraphs runs/vi/replay_tune_candidates/paragraphs.jsonl --candidates runs/vi/replay_tune_candidates/candidates.jsonl --generation-manifest runs/vi/replay_tune_candidates/manifest.json --output runs/vi/replay_B_tune
```

Để chạy toàn bộ Wiki TUNE sau này, dùng `--per-origin 0` ở bước chuẩn bị.
Thêm nguồn mới bằng cùng schema và `gen_source` riêng cho từng checkpoint/cấu
hình; danh sách đoạn vẫn chung. Không thay bảng smoke bằng bảng toàn tập khi
chưa chạy. Trường hợp nguồn giữ nguyên tất cả câu được phép có file ứng viên
rỗng, với tên nguồn trong generation manifest.

Các output B: `manifest.json` (viết trước khi chấm), `report.json`, `table.md`,
và mỗi `source_XX/` có selection, đoạn sửa, diagnostics và report. Manifest
ghi source/input hash, decoder/checkpoint/tokenizer, cấu hình và package.
File đầy đủ ở `runs/` được ignore; bằng chứng gọn ở
`reports/vi/cpu_paragraph_handoff/`. `progress.md` là nhật ký cục bộ được ignore.

## FINAL cũ: chưa đủ đầu vào để tái lập

Audit ZIP: 15/15 file mã nguồn khớp `source_manifest.json`, 5/5 file
checkpoint/tokenizer khớp decoder, 4/4 file demo khớp manifest. Nhưng đây là
**inference bundle**, không phải bundle thí nghiệm FINAL đầy đủ:

- Không có `selection_lock.json`; decoder chỉ chứa hash của lock đó.
- Chỉ có 5/8 đường dẫn code mà `gector_experiment final` kiểm tra. Thiếu
  `vi/data/spelling_dataset.py`, `vi/evaluation/gector_experiment.py` và
  `vi/candidate_generators/bmd1905_generator.py`.
- Không có snapshot train/dev/select/tag inventory và experiment config cũ
  trong ZIP để đối chiếu lock.

Không tạo lock thay thế, không bỏ kiểm SHA, không ghi đè manifest cũ; chưa chạy
FINAL. Khi có bundle thí nghiệm gốc đầy đủ, nạp nó và môi trường tương ứng vào
thư mục chạy riêng rồi dùng lệnh FINAL nguyên bản. Kết quả baseline TUNE mới
không cấp quyền chấm FINAL; bước FINAL của pipeline mới cần một khóa riêng.

```powershell
python -X utf8 -m vi.evaluation.bundle_audit --bundle artifacts/vi_keep_0p5_infer --output runs/vi/replay_bundle_audit/report.json
```

## Kiểm thử

```powershell
python -X utf8 -m pytest -q tests/test_english_pipeline.py tests/test_schema.py tests/test_jsonl.py tests/test_run_template.py
python -X utf8 -m pytest -q tests/test_vi_data.py tests/test_gector_tags.py tests/test_train_gector.py tests/test_gector_experiment.py tests/test_vietnamese_pipeline.py
```

Các test pipeline mới không tải model. Kiểm cả guard multiset lặp, sửa số,
tên đầu câu, `TP.HCM`/`TPHCM`, NFC, rank, ứng viên rỗng/nhiều câu, ranh giới bị
nuốt, nguyên byte whitespace, câu lặp, source bị sai, duplicate/provenance,
nguồn không sửa gì, hash checkpoint và từ chối FINAL.

Đã chạy các nhóm trên: **137 passed, 1 skipped**. Ca bỏ qua là kiểm tra có điều
kiện trong `test_vi_data.py`, cần bản tag keep đã xuất không có trong workspace.
