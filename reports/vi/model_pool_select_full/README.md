# SELECT đầy đủ — Colab T4, 13/12/2026

Đã chạy **cả ba model, mỗi model đủ 1.393 câu / 1.667 slot**, trên branch
`feat/vi-select-model-benchmark`. Dự đoán được lưu trước khi chấm. ZIP đã tải
về máy, kiểm checksum và chấm lại độc lập bằng scorer local: mọi metric và
TP/FP/FN từng câu khớp với Colab.

[Notebook đã chạy](https://colab.research.google.com/drive/1nQCg2rEtOZeZGnDg4BYzXYBM1ExUN8WZ).
Mỗi model dùng một cấu hình top-1 đã khóa trước SELECT, seed 7, batch 1,
float32, không quantization. Xem cấu hình và nguồn checkpoint trong manifest
từng model; giữ nguyên output, dấu câu và khoảng trắng khi chấm.

| Model | TP / FP / FN | Precision | Recall | F0.5 | F1 | Exact chính / đa ref | Changed |
|---|---|---:|---:|---:|---:|---|---:|
| NRL | 1099 / 293 / 568 | 78.95% | 65.93% | 75.95% | 71.85% | 803 / 803 | 1081 |
| TungCan ViT5 | 82 / 1244 / 1585 | 6.18% | 4.92% | 5.88% | 5.48% | 38 / 38 | 308 |
| ProtonX v1.4 | 1245 / 248 / 422 | 83.39% | 74.69% | 81.49% | 78.80% | 930 / 930 | 1194 |

Mẫu số exact/changed là 1.393 câu. Changed tokens lần lượt 1081, 307, 1194.
`clean_change_rate=null` vì SELECT có **0 câu sạch**; change rate ở bảng
không phải tỷ lệ sửa oan trên câu sạch. Điểm đầy đủ trong [summary.json](summary.json).

| Model | Inference | Câu/s | p50 / p95 từng câu | Peak allocated VRAM | OK / runtime / quá dài / rỗng | Chạm trần |
|---|---:|---:|---|---:|---|---:|
| NRL | 877.023 s | 1.588 | 0.605 / 1.098 s | 884.61 MiB | 1393 / 0 / 0 / 0 | 0 |
| TungCan ViT5 | 1009.208 s | 1.380 | 0.683 / 1.249 s | 945.86 MiB | 1393 / 0 / 0 / 0 | 12 |
| ProtonX v1.4 | 597.446 s | 2.332 | 0.409 / 0.749 s | 268.08 MiB | 1393 / 0 / 0 / 0 | 0 |

Đo trên Tesla T4; gồm tokenize/generate/decode, đồng bộ CUDA, loại warm-up
và tải model. VRAM là bộ nhớ tensor allocated đỉnh theo PyTorch, không phải
tổng GPU memory. Tổng inference ba model khoảng 41 phút 24 giây, không gồm
setup/smoke/download. Python 3.13.18, torch 2.12.1, Transformers 5.14.1;
requirements.freeze.txt từng model giữ phiên bản các dependency chính.

## Phân tích từng model

- [NRL](nrl/analysis_vi.md): sửa được nhiều lỗi dấu/ký tự; còn 568 FN và 293 FP.
  Exact 77/217 câu nhiều slot, so với 726/1176 câu một slot.
- [TungCan ViT5](tungcan_vit5/analysis_vi.md): có 38 câu exact nhưng giữ nguyên
  1.085 câu lỗi; có ví dụ bỏ phần câu và số liệu. 12 output chạm trần được giữ
  để chấm. Đây là điểm sau inference thành công, không phải lỗi nạp gán điểm 0.
- [ProtonX v1.4](protonx_v14/analysis_vi.md): F0.5 cao nhất trong ba cấu hình
  đã chạy, throughput cao nhất và allocated VRAM thấp nhất trên cùng T4.
  Vẫn có 422 FN và 248 FP; chưa phải kết luận cho miền khác hoặc câu sạch.

Mỗi phân tích có quy tắc nhóm đầy đủ (một/nhiều slot; dưới/từ 40 phần tử
whitespace), số đếm và ví dụ có ID, input, prediction, gold, giải thích.
`analysis.md` giữ bản gốc từ Colab với 10 thành công và 10 thất bại; bản
`analysis_vi.md` bổ sung nhận xét bằng tiếng Việt. Không thay cấu hình sau
khi xem điểm SELECT. Chưa loại trừ overlap huấn luyện, chưa kiểm chứng riêng
OCR/Telex/ngữ pháp nhiều câu hoặc khả năng giữ câu sạch. FINAL chưa mở.

## Artifacts và tái kiểm

ZIP đầy đủ local: `runs/vi/colab_select_full_20261213.zip` (1.404.482 byte).
SHA-256: `bc153e53dc6597b89a9b6bd323dc6bbd8bafa29a88d3243e81216a9e63924118`.
Đã giải nén vào `runs/vi/colab_select_full_20261213/`. Mỗi
`<model>/main/seed7/` có 1.393 prediction, per-sentence metrics, manifest,
report, analysis, requirements và `runner_source/` thực đã dùng.
ZIP cũng giữ smoke GPU sáu câu trước mỗi lượt đầy đủ.

Git chỉ lưu báo cáo, manifest và bằng chứng kiểm tra có kích thước nhỏ tại
thư mục này; full predictions và weights nằm trong thư mục đã ignore.
Nguồn suy luận/scorer khớp commit `e5d93f6` theo SHA từng file; bundle Colab
không có `.git` nên manifest remote ghi git revision là null. Notebook dùng
venv riêng sau khi phát hiện xung đột torch/torchvision trong host Colab;
lỗi thiết lập trước đó được giữ riêng, không trộn vào ba lượt thành công.

Chạy từ gốc repo, chọn output chưa tồn tại:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.verify_vi_select_results runs/vi/colab_select_full_20261213.zip --output runs/vi/colab_select_reverify
```

Verifier kiểm đường dẫn an toàn trong ZIP, đủ/không trùng ID, text nguyên
bản, SHA input/gold/model/tokenizer/code/output, fallback và chấm lại tất cả
metrics/từng câu. [verification.json](verification.json) lưu kết quả đã xác
minh; [evidence_index.json](evidence_index.json) lưu hash các báo cáo gốc.
Verifier không thực thi source nhận trong ZIP.

Kiểm thử sau bàn giao: **27 passed** cho benchmark và đóng gói notebook.
Lượt regression rộng trước đó: **164 passed, 1 skipped**; ca skip cần bản tag
keep cũ không có trong workspace. `git diff --check` sạch.

Hướng dẫn tạo notebook sạch để chạy lại:
[SELECT_MODEL_BENCHMARK.md](../../../vi/SELECT_MODEL_BENCHMARK.md).
