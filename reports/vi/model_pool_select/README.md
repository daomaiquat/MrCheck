# SELECT model benchmark — smoke ngày 13/12/2026

Nhánh `feat/vi-select-model-benchmark`. Runner đã chạy thật cả ba checkpoint
trên đúng **6 input đầu SELECT**. Đây là kiểm tra tích hợp, **không phải điểm
đầy đủ 1.393 câu**. Full metrics trong `summary.json` để `null`.

Code suy luận/chấm: `e5d93f639676925ad8e4df9c4d2ee54b41f86269`, working tree
sạch trong cả ba lượt. Mọi checksum output đã được kiểm lại; source thực và
requirements có trong `runs/vi/select_colab_delivery_smoke.zip` local.
Tại thời điểm smoke CPU, GPU/Colab chưa thực thi. Sau đó đã chạy đầy đủ trên
Colab T4; xem [kết quả đầy đủ](../model_pool_select_full/README.md). Thư mục
smoke này vẫn giữ đúng phạm vi sáu câu và full metrics `null`.

| Model | N / slot | TP / FP / FN | P | R | F0.5 | F1 | Exact primary / multi-ref | Inference CPU |
|---|---:|---|---:|---:|---:|---:|---|---:|
| NRL | 6 / 6 | 5 / 0 / 1 | 1.0000 | 0.8333 | 0.9615 | 0.9091 | 5 / 5 | 14.462 s |
| TungCan ViT5 | 6 / 6 | 0 / 3 / 6 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 / 0 | 23.004 s |
| ProtonX v1.4 | 6 / 6 | 5 / 0 / 1 | 1.0000 | 0.8333 | 0.9615 | 0.9091 | 5 / 5 | 5.884 s |

CPU 2 threads, float32, batch 1, seed 7; thời gian loại warm-up/load và gồm
tokenize/generate/decode. Cả ba: 6 success, 0 runtime error, 0 quá dài, 0 rỗng,
0 chạm trần. Tất cả input smoke có lỗi nên `clean_change_rate=null`.
Không suy ra thứ hạng hoặc tốc độ trên toàn SELECT từ mẫu này.

## Quan sát có ID và giới hạn kết luận

**NRL.** Trên mẫu này, model sửa đúng `kế hoạc → kế hoạch` (`vsec_00016`),
`tuyền dụng → tuyển dụng` (`vsec_00017`), `vân → vẫn` (`vsec_00018`),
`dến → đến` (`vsec_00036`) và `lam → làm` (`vsec_00038`). Đây là 5 ca thành
công quan sát được, chưa đủ để kết luận theo từng loại lỗi. Model giữ nguyên
`như cầu` thay vì `nhu cầu` ở `vsec_00037`, bỏ sót 1 slot. Các nhận xét card
về dữ liệu Wiki/news và OCR không phải kết quả đo trên SELECT; overlap huấn
luyện chưa được loại trừ. Xem [analysis](nrl/analysis.md) với đầy đủ input,
prediction, primary gold và alternative.

**TungCan ViT5.** Chạy đúng preprocessing và beam 4 theo inference config
đã ghim, kiểm token ID với SentencePiece thành công. Model không sửa đúng
slot nào trong 6 câu này. Ở `vsec_00018`, output bỏ `Nhưng trong` và đổi
`nhiều → Nhiều`, trong khi vẫn giữ `vân`; scorer tính 3 FP và 1 FN. Năm câu
còn lại được giữ nguyên dù có slot lỗi. Đây là điểm đo thật sau inference
thành công, không phải điểm 0 thay cho lỗi nạp. Chưa đủ dữ liệu xác định nguyên
nhân hoặc khái quát chất lượng ngữ pháp; không thay config dựa trên smoke
SELECT. Xem [analysis](tungcan_vit5/analysis.md).

**ProtonX v1.4.** Trên cùng 6 câu, 5 ca đúng và 1 ca bỏ sót trùng với NRL,
kể cả lỗi `như cầu` ở `vsec_00037`. Chi phí CPU đo ở mẫu này thấp hơn, nhưng
không suy ra hiệu năng toàn tập/GPU. Chưa có mẫu OCR, Telex, dính/tách chữ hay
câu sạch đủ đại diện để kiểm các nhóm mà card hướng đến. Chỉ chạy model trực
tiếp với prefix đã khóa; không áp phrase rules tùy chọn.
Xem [analysis](protonx_v14/analysis.md).

Mỗi thư mục model chứa predictions gốc, per-sentence metrics, report,
manifest và requirements. `evidence_index.json` ghi source/run path và SHA
từng file, SHA gói Colab, audit snapshot 1.393 câu / 1.667 slot / 0 câu sạch.
Lượt AutoTokenizer đầu tiên bị lỗi tương thích BPE/Unigram được ghi riêng
trong index với metrics `null`; không trộn vào ba lượt thành công này.

## Chạy tiếp

Mở `artifacts/vi_select_colab_bundle.ipynb` trên Google Colab, bật GPU, chạy
cell đầu và upload `artifacts/vi_select_colab_bundle.zip`, rồi chạy cell suy
luận/chấm và cell download. Lấy `vi_select_results.zip` trước khi kết thúc
runtime. Hướng dẫn đầy đủ: [SELECT_MODEL_BENCHMARK.md](../../../vi/SELECT_MODEL_BENCHMARK.md).

Đã kiểm thử **164 passed, 1 skipped** trên các nhóm regression cũ và benchmark
mới. Sau chỉnh metadata cell ID của notebook, riêng bộ test đóng gói chạy lại
**4 passed**. Ca skip cần bản tag keep cũ không có trong workspace.
