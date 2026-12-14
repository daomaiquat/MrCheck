# Đánh giá các model correction trên SELECT

Nhánh `feat/vi-select-model-benchmark`, bắt đầu từ `a988541` của nhánh bàn giao
CPU. Công việc mới chạy riêng từng model trên snapshot SELECT trong
`model_pool_select_handoff_20261212.zip`. Không thay pipeline Run B, code chung,
checkpoint GECToR, ngưỡng cũ hoặc khóa FINAL.

Đã chạy đủ ba model trên **Google Colab Tesla T4 ngày 13/12/2026** và tải
artifacts về, kiểm hash/ID rồi chấm lại local khớp toàn bộ kết quả. Báo cáo:
[`reports/vi/model_pool_select_full/`](../reports/vi/model_pool_select_full/README.md).
F0.5: NRL 75,95%, TungCan ViT5 5,88%, ProtonX v1.4 81,49%; mỗi lượt đủ
1.393 câu. FINAL chưa mở.

## Phạm vi và dữ liệu

Ba model ưu tiên được hỗ trợ: `nrl`, `tungcan_vit5`, `protonx_v14`. Danh sách
mở rộng và nhiều beam là tùy chọn trong bàn giao; chưa triển khai LoRA, Qwen,
TensorFlow hay oracle nhiều beam. Một cấu hình top-1 cố định cho mỗi model.

Gói bàn giao có 8 checksum đã xác minh. Dữ liệu giữ đúng byte tại
`runs/vi/spelling_e2e/step2_data/`; không commit bản sao vào Git.

| Tệp | SHA-256 |
|---|---|
| `select.inputs.jsonl` | `d4aa893219138b00d89290296ca6ef6d015f6261c599887888796d68a8c170a7` |
| `select.gold.jsonl` | `d24e9b8632b9fc17b9323d3643ce3b9f07cc0b261c79c379d0d74b8e916f9778` |

Toàn SELECT có 1.393 ID / 1.667 slot / 0 câu sạch. `--limit 6` lấy đúng 6 dòng
đầu, là smoke; `--limit 0` chạy full. Không dùng điểm smoke để xếp hạng model.
Runner cũng hỗ trợ snapshot dev đã khóa, với `--split dev` và đường dẫn dev
tương ứng; không có tùy chọn FINAL.

## Cấu hình đã khóa trước suy luận

Registry [`model_pool/models.json`](model_pool/models.json) chứa revision SHA,
checksum weights/tokenizer/config/card, prefix, tiền xử lý, generation và
license từng model. Mọi file model đều được kiểm SHA kể cả khi nạp thư mục local.

| Model | Revision | Tiền xử lý | Cấu hình chính |
|---|---|---|---|
| [NRL](https://huggingface.co/nrl-ai/vn-spell-correction-base/blob/ba1e57fc3bacdfb22bfa20b19db7182a6d1b0b6b/README.md) | `ba1e57fc3bacdfb22bfa20b19db7182a6d1b0b6b` | Input nguyên bản, không prefix | Greedy, input ≤256 token; `max_length=256` gồm decoder start |
| [TungCan ViT5](https://huggingface.co/TungCan/vit5-vi-correction-VLSP2026-UNETI/blob/65961a5b2c95300aa486cee074427c90e6fca58e/inference_config.json) | `65961a5b2c95300aa486cee074427c90e6fca58e` | NFC, gộp whitespace, strip | Beam 4, input ≤512; `max_new_tokens=int(n*1.3)+10` |
| [ProtonX v1.4](https://huggingface.co/protonx-models/protonx-tc-v1.4/blob/2c89b915969b29bd0bc63546f6787a07923e913c/README.md) | `2c89b915969b29bd0bc63546f6787a07923e913c` | Prefix `sửa câu: `, còn lại nguyên bản | Beam 4, input ≤256 gồm prefix/special token; output ≤128 token mới |

Mỗi lượt dùng seed 7, batch 1, `do_sample=False`, `eval()` và
`torch.inference_mode()`. Dtype chính là float32; nếu đổi dtype trên GPU,
manifest ghi cấu hình mới. Không quantization. Không dùng các phrase rules
tùy chọn của ProtonX hay bất kỳ guard/filter của Run B để sửa output trước chấm.
README ProtonX có ví dụ trỏ nhầm tên repo khác; runner ghim đúng `protonx-tc-v1.4`.
License NRL: Apache-2.0; TungCan: MIT; ProtonX: v1.4-NC riêng theo các nguồn.

Các checkpoint ViT5 này xuất tokenizer BPE nhưng khai báo lớp `T5Tokenizer`.
`AutoTokenizer` trên Transformers 5.14.1 gặp lỗi Unigram `dict → Sequence`.
Runner dùng `PreTrainedTokenizerFast` nạp đúng `tokenizer.json` đã công bố,
không tái tạo vocabulary. Kiểm token ID của 6 input đầu khớp SentencePiece gốc
trước mỗi lượt; mismatch thì dừng. Hai file tokenizer đều nằm trong checksum.
Lượt nạp AutoTokenizer lỗi được giữ riêng trong `nrl/smoke/seed7/manifest.json`,
không gán điểm 0 cho lượt chưa sinh được dự đoán.

## Chạy local smoke

Môi trường `.venv` của workspace đã chạy được. Cài mới với Python 3.12 và
`requirements-vi-select.txt`; cài CPU torch từ index CPU nếu chỉ dùng local.
Không sửa `requirements-vi-cpu.txt` của checkpoint cũ.

Chạy từ gốc repo bằng PowerShell; dùng output mới cho mỗi lần:

```powershell
cd D:\MrCheck

# Lần đầu có Internet: tải đúng revision vào Hugging Face cache.
.\.venv\Scripts\python.exe -X utf8 -m vi.model_pool predict --model nrl --limit 6 --output runs/vi/select_demo/nrl

# Chỉ sau khi dự đoán đã ghi xuống đĩa mới mở gold để chấm.
.\.venv\Scripts\python.exe -X utf8 -m vi.model_pool score --run runs/vi/select_demo/nrl
```

Đổi `nrl` thành `tungcan_vit5` hoặc `protonx_v14`, dùng thư mục output khác.
Nếu đã tải weights theo workspace này, thêm:

```powershell
--local-model artifacts/select_models/nrl-ai--vn-spell-correction-base
```

Chạy cả ba smoke, mỗi model là process riêng để giải phóng RAM:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_vi_select_benchmark --device cpu --output runs/vi/select_three_smoke --local-model-root artifacts/select_models
```

## Chạy đủ trên Google Colab GPU

Tốc độ smoke CPU cho TungCan cho ước lượng >1 giờ / 1.393 câu; ước lượng từ 6
mẫu không phải thời gian full đã đo. Theo bàn giao, local chỉ smoke giới hạn.
Workspace chưa có GPU CUDA. Theo lựa chọn của người dùng, dùng Google Colab
thay Kaggle cho lượt đầy đủ; cần phiên Colab có GPU để thực thi remote.

Tạo bundle:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.package_vi_select_bundle --platform colab --output artifacts/vi_select_colab_bundle.zip
```

1. Mở Google Colab, chọn **File → Upload notebook**, tải lên
   `artifacts/vi_select_colab_bundle.ipynb`.
2. Chọn **Runtime → Change runtime type → GPU** (ví dụ T4).
3. Chạy cell đầu, chọn file `artifacts/vi_select_colab_bundle.zip` khi được hỏi.
   Notebook kiểm checksum mọi file rồi giải nén vào `/content/vi_select_workspace`
   và cài dependencies đã ghim. Không cần upload weights 2 GB.
4. Cell sau chạy smoke 6 câu để kiểm runtime/format, rồi chạy đủ 1.393 câu từng
   model. Gate smoke chỉ xét runtime/length/empty/cap, không xét điểm gold.
5. Chạy cell cuối để tải `/content/vi_select_results.zip` về máy, kể cả khi một
   model thất bại. Giữ file này trước khi kết thúc runtime Colab.

Bundle có runner, scorer và các dependency source của repo, snapshot input/gold
và manifest. Weights không nằm trong ZIP; `expected_external` ghi model ID,
revision và checksum. Runner tải đúng checkpoint từ Hugging Face khi chạy.
Notebook tạo venv riêng, cài requirements vào đó rồi chạy các subprocess bằng
interpreter của venv. Việc này tránh xung đột giữa torch được ghim và
torchvision/torchaudio có sẵn của Colab; không cần gỡ thư viện có sẵn. Đã gặp
lỗi thật `operator torchvision::nms does not exist` khi thử cài trực tiếp vào
runtime Colab, trước khi sửa cách thiết lập môi trường. Log cài đặt và tiến độ
25 câu được stream trực tiếp, không để cell chờ im lặng.
Nếu vẫn muốn Kaggle, builder hỗ trợ `--platform kaggle`; notebook khi đó tìm
manifest dưới `/kaggle/input/`, kiểm hash và copy sang `/kaggle/working`.
Model lỗi nạp không có điểm; các model còn lại vẫn chạy và artifacts lỗi được giữ.
Không ghi đè output cũ. Full multi-model CLI từ chối `--device cpu`.

## Hợp đồng output và chấm điểm

Mỗi model/config có:

```text
manifest.json
requirements.freeze.txt
runner_source/                 # source thực đã dùng, không chỉ hash
select.predictions.jsonl       # ghi xong và đóng file trước khi đọc gold
select.per_sentence.jsonl      # có TP/FP/FN, target và refs sau chấm
select.report.json
analysis.md
```

Input chỉ được phép có `para_id`, `sent_idx`, `text`. Mọi ID phải duy nhất và
source text khớp từng byte. Gold không phải tham số của lệnh `predict`.
Lệnh `score` kiểm SHA predictions đã lưu, tập ID và source text trước khi mở
gold; gold phải đúng snapshot. Không bỏ câu lỗi: `too_long`, `runtime_error`,
`empty` giữ câu gốc và vẫn ở mẫu số; raw output và lý do fallback được lưu.
Không truncate input. Output chạm trần vẫn lưu text thực và có cờ, không tự sửa.

TP/FP/FN dùng `VsecScorer`, `punct_mode="keep"`. F0.5 tính micro từ tổng đếm.
Exact primary và exact đa tham chiếu được báo riêng; `n_changed` so chuỗi gốc,
`n_changed_tokens` so token. Repo này thiếu `vi.spelling_e2e.measure_pool` mà
bàn giao dẫn tới; exact đa ref được thực hiện bằng so token với mọi tổ hợp
`gold`/`gold_alts` tại các slot ký tự không chồng lấn, có test cho nhiều slot
trong cùng token và alternative bằng nguyên bản. Không thay scorer VSEC.

Không có câu sạch nên `clean_change_rate=null`. Đây không phải tỷ lệ sửa oan.
Latency p50/p95 là từng câu vì batch=1, gồm tokenize/generate/decode, đồng bộ
CUDA khi dùng GPU; warm-up/load đo riêng. VRAM CPU là null. Chưa chạy full thì
không điền điểm full bằng 0. Mỗi kết quả được ghi ngay vào `progress.md` local.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -X utf8 -m pytest -q tests/test_vi_model_pool.py tests/test_vietnamese_pipeline.py tests/test_gector_experiment.py
```

Bao gồm snapshot/hash/ID/source, tách input khỏi gold, đa tham chiếu, whitespace,
fallback không truncate, token/EOS/cap và artifacts. Không cần tải model khi test.
Điểm và bằng chứng smoke CPU thực nằm trong `reports/vi/model_pool_select/`.
Kết quả đầy đủ SELECT và phân tích từng model nằm trong
`reports/vi/model_pool_select_full/`. ZIP đầy đủ local:
`runs/vi/colab_select_full_20261213.zip`; chạy lại kiểm tra bằng:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.verify_vi_select_results runs/vi/colab_select_full_20261213.zip --output runs/vi/colab_select_reverify
```

Không có kết quả FINAL trong bàn giao này.
