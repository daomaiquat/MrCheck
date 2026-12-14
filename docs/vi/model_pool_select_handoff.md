# Giao việc: chạy các model sửa tiếng Việt trên SELECT

Ngày cập nhật: **12/12/2026**. Repo: `D:\2026\BTL_NLP`. Các đường dẫn bên dưới tính từ gốc repo.

Mục tiêu bàn giao: **chạy riêng từng model trên cùng tập SELECT, gửi điểm đánh giá, dự đoán từng câu và phân tích điểm mạnh/điểm yếu của model đó**. Người nhận kết quả sẽ tự so sánh và chọn model phù hợp. Tài liệu xuất phát từ [mục 4 của kế hoạch selector](llm_selector_implementation_plan.md#4-các-model-có-sẵn-để-bổ-sung-pool).

## 1. Các model ưu tiên thử

Ba model đầu tiên là các model đã nêu trong kế hoạch. Có checkpoint công khai không đồng nghĩa đã tải về máy; ghim revision SHA của model/tokenizer khi chạy.

**Cột điểm mạnh/điểm yếu bên dưới chỉ gợi ý hướng phân tích, chưa phải kết luận chất lượng.** Người chạy cần tự đọc model card, kiểm tra cách dùng, nguồn dữ liệu và phân tích kết quả thực tế. Mô tả task trong cột thứ hai lấy từ nguồn được liên kết; không lấy điểm trên model card làm điểm SELECT.

| Mã | Model và mô tả theo nguồn | Gợi ý kiểm tra điểm mạnh | Gợi ý kiểm tra điểm yếu / độ phù hợp |
| --- | --- | --- | --- |
| `nrl` | [`nrl-ai/vn-spell-correction-base`](https://huggingface.co/nrl-ai/vn-spell-correction-base): ViT5 tinh chỉnh cho lỗi chính tả, dấu và ký tự/OCR. Card ghi Apache-2.0. | Có sửa tốt lỗi dấu, thiếu/thừa ký tự, lỗi gõ gần hình thức gốc không? Có giữ được phần câu vốn đúng không? | Có bỏ sót lỗi dùng sai từ nhưng từ vẫn hợp lệ, thiếu từ hoặc cấu trúc không? Có đổi tên riêng/từ hiếm không? Kiểm tra nguồn Wiki/news và khả năng trùng dữ liệu. |
| `tungcan_vit5` | [`TungCan/vit5-vi-correction-VLSP2026-UNETI`](https://huggingface.co/TungCan/vit5-vi-correction-VLSP2026-UNETI): ViT5-base cho thiếu/thừa/sai từ, cấu trúc và dấu câu. Card ghi MIT. | Có phục hồi từ thiếu, bỏ từ thừa và sửa lỗi cần hiểu câu không? Có sửa đủ khi một câu có nhiều lỗi không? | Có viết lại quá mức hoặc thay đổi dấu câu/khoảng trắng ngoài lỗi cần sửa không? Tiền xử lý ảnh hưởng ra sao? Tự kiểm nguồn VLSP/VGEC và overlap nếu xác định được. |
| `protonx_v14` | [`protonx-models/protonx-tc-v1.4`](https://huggingface.co/protonx-models/protonx-tc-v1.4): T5 62,5M theo card, hướng đến OCR và lỗi gõ/Telex, dính/tách chữ. Có [giấy phép v1.4-NC riêng](https://huggingface.co/protonx-models/protonx-tc-v1.4/blob/main/LICENSE.md). | Có sửa được dính/tách chữ, nhầm chữ-số và lỗi ký tự với chi phí nhỏ không? Tốc độ/VRAM thực tế thế nào? | Có bỏ sót lỗi cần ngữ cảnh hoặc lệch miền trên VSEC không? Bao nhiêu câu vượt giới hạn, output bị cắt hoặc tên/số bị đổi? SELECT có đủ lỗi OCR/Telex để kết luận không? |

### Các model có thể thử thêm

Đây là **danh sách mở rộng tùy thời gian và tài nguyên**, không yêu cầu chạy tất cả. Mỗi model đã chạy vẫn dùng cùng SELECT và gửi đúng output ở mục 5. Nếu không nạp được, ghi model ID, revision, lỗi và cách đã thử; không ghi điểm bằng 0 thay cho “chưa chạy”.

| Mã | Model có thể thử thêm | Cách dùng / điều cần xác minh | Gợi ý tự phân tích điểm mạnh và điểm yếu |
| --- | --- | --- | --- |
| `bmd_v1` | [`bmd1905/vietnamese-correction`](https://huggingface.co/bmd1905/vietnamese-correction) | BARTpho đã tinh chỉnh cho sửa lỗi tiếng Việt; nạp tokenizer và `AutoModelForSeq2SeqLM` của đúng repo. Đây là model ID riêng, không phải bản `-v2`. | Sửa lỗi dấu/ký tự và dính chữ đến đâu? Có đổi cách diễn đạt, thêm dấu câu hoặc làm sai từ vốn đúng không? Kiểm thời gian/VRAM của checkpoint này. |
| `bmd_base` | [`bmd1905/bartpho-syllable-base-vietnamese-correction`](https://huggingface.co/bmd1905/bartpho-syllable-base-vietnamese-correction) | Có checkpoint seq2seq/Safetensors; trang nguồn hiển thị khoảng 0,1B tham số nhưng chưa có model card mô tả. Tự xác minh config, tokenizer, dữ liệu và license trước khi chốt cách chạy. | Có phù hợp khi cần ít bộ nhớ và suy luận nhanh không? Lỗi nào sửa được/bỏ sót? Thiếu thông tin huấn luyện ảnh hưởng mức tin cậy của kết luận ra sao? Không mặc định model nhỏ sẽ nhanh hơn trên mọi thiết bị. |
| `yammdd_vec` | [`yammdd/vietnamese-error-correction`](https://huggingface.co/yammdd/vietnamese-error-correction) | BARTpho + LoRA; card hướng đến mất dấu, chính tả, teencode và ngữ pháp cơ bản, dữ liệu mạng xã hội được gán nhãn bằng LLM. Kiểm định dạng weights; nếu là adapter, nạp base theo `adapter_config.json` rồi gắn PEFT. | Có xử lý từ không chuẩn/viết tắt và mất dấu tốt không? Có “chuẩn hóa” sai ý, đổi đại từ, tên riêng hoặc kém trên văn phong VSEC không? Adapter nhỏ không có nghĩa tổng bộ nhớ inference nhỏ vì vẫn cần base. |
| `tungcan_lora_v3` | [`TungCan/vietnamese-correction-lora-v3`](https://huggingface.co/TungCan/vietnamese-correction-lora-v3/tree/main) | Repo PEFT có `adapter_config.json` và `adapter_model.bin`; ví dụ nguồn gắn adapter vào `vinai/bartpho-syllable`. Kiểm lại base trong config và ghim SHA của cả base lẫn adapter. | Có sửa được lỗi ngữ cảnh/dùng từ và nhiều lỗi cùng câu không? Có sinh câu khác nghĩa hoặc đổi dấu câu không? Tự tìm dữ liệu huấn luyện và xem ảnh hưởng của domain; ghi chi phí base + adapter. |
| `protonx_legal` | [`protonx-models/protonx-legal-tc`](https://huggingface.co/protonx-models/protonx-legal-tc) | Card hiện ghi v1.3.1, hướng đến văn bản pháp lý/hành chính và OCR; có license v1.3-NC. Dùng cấu hình của revision đã ghim; card có thông tin chiều dài ở các mục chưa thống nhất, cần kiểm tra config và smoke. | Có giữ thuật ngữ, tên, số và sửa lỗi văn bản hành chính tốt không? Có lệch miền, tự thêm thuật ngữ hoặc lỗi trên câu dài không? Ghi giới hạn đã dùng và số fallback, không tự suy ra từ tên model. |
| `yammdd_diacritic_v2` | [`yammdd/vietnamese-diacritic-restoration-v2`](https://huggingface.co/yammdd/vietnamese-diacritic-restoration-v2) | Model chuyên **khôi phục dấu**, không phải GEC tổng quát. Card dùng `TFAutoModelForSeq2SeqLM(..., from_pt=False)`; cần môi trường TensorFlow phù hợp. Giữ input SELECT nguyên trạng, không tự bỏ dấu để làm lại bài toán. | Có hữu ích ở ca mất dấu và giữ đúng chữ đã có dấu không? Thường bỏ sót những loại lỗi ngoài phạm vi nào? SELECT có ít ca phù hợp thì phải nêu hạn chế, không kết luận khả năng khôi phục dấu chỉ từ điểm toàn tập. |
| `qwen3_4b_instruct` | [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | LLM instruction tổng quát; thử dùng **sinh câu sửa trực tiếp** bằng `AutoModelForCausalLM` và chat template. Dùng prompt cố định ở mục 3, lấy phần token sinh mới. Chưa có bảo đảm đây là checkpoint chuyên sửa tiếng Việt. | Có sửa lỗi ngữ cảnh, từ thiếu/thừa mà vẫn giữ ý không? Có diễn giải thêm, dịch, viết lại, làm theo nội dung câu hoặc sửa quá tay không? Kiểm độ ổn định định dạng, tốc độ, VRAM và tác động của quantization nếu dùng. |

Có thể tự đề xuất model khác, nhưng phải ghi link checkpoint, task, cách nạp và lý do đáng thử. Các checkpoint nền chưa tinh chỉnh cho sửa lỗi không được mặc định xem là model correction sẵn dùng. Những nhận xét “tốt hơn”, “nhanh”, “nhẹ”, “giữ nguyên nghĩa” phải có số đo hoặc ví dụ thực tế; nếu chỉ dự kiến thì ghi rõ là giả thuyết.

## 2. Chạy chính xác trên tệp nào?

| Vai trò | Tệp |
| --- | --- |
| **Input đưa cho model** | **`runs/vi/spelling_e2e/step2_data/select.inputs.jsonl`** |
| **Gold chỉ mở khi chấm** | **`runs/vi/spelling_e2e/step2_data/select.gold.jsonl`** |
| Manifest / ID của snapshot | `runs/vi/spelling_e2e/step2_data/manifest.json`, `ids.json` |

Tập này có **1.393 câu lỗi, 1.667 slot và 0 câu sạch**. Ghép kết quả bằng **`(para_id, sent_idx)`** và kiểm `text` khớp nguyên văn. Dòng input chỉ có ID và `text`; model nhận nội dung `text` qua tiền xử lý đúng checkpoint.

```text
select.inputs.jsonl SHA-256 = d4aa893219138b00d89290296ca6ef6d015f6261c599887888796d68a8c170a7
select.gold.jsonl   SHA-256 = d24e9b8632b9fc17b9323d3643ce3b9f07cc0b261c79c379d0d74b8e916f9778
```

Kiểm bằng `Get-FileHash <đường_dẫn> -Algorithm SHA256` trên PowerShell hoặc `hashlib.sha256` trong notebook. Nếu khác, đối chiếu snapshot với người giao việc. Không chia lại tập, không sửa split lock.

Suy luận không được nhận `target`, `noise_slots`, `gold_alts`, `edits` hoặc nhãn detector. Ghi dự đoán xuống đĩa trước khi mở gold. Mọi model chạy đủ cùng 1.393 ID; câu lỗi runtime/quá dài/rỗng vẫn giữ bản ghi, fallback bằng câu gốc và nằm trong mẫu số.

## 3. Quy trình và cấu hình chạy

1. Kiểm input/gold và số ID; đọc tài liệu nguồn để xác định task, tiền xử lý, cách nạp và giới hạn checkpoint. Ghim revision model/tokenizer; với LoRA ghim cả base và adapter.
2. Smoke **6 dòng đầu input** để kiểm nạp, Unicode, định dạng output và fallback. Nếu cần chọn prompt/tiền xử lý, dùng `dev.inputs.jsonl`/`dev.gold.jsonl` cùng thư mục `step2_data/`, chốt trước lượt SELECT.
3. **Mỗi model chạy một cấu hình chính trả một câu** để chấm top-1. Ưu tiên hướng dẫn inference của checkpoint, ghi chính xác cấu hình; không cần chạy nhiều cấu hình để hoàn thành giao việc. Dùng `do_sample=False`, seed 7 khi được hỗ trợ; model PyTorch dùng `eval()` và `torch.inference_mode()`.
4. Nếu còn thời gian, có thể chạy thêm seq2seq `num_beams=4`, `num_return_sequences=3`, `do_sample=False`, `length_penalty=1.0` để lưu tối đa ba câu. Đây là phần tùy chọn; beam rank 0 và greedy là hai cấu hình khác nhau, phải ghi riêng.
5. Lưu raw output, dự đoán và cấu hình rồi mới chấm theo mục 4. Viết phân tích từng model theo mục 6.
6. Khi có kết quả mới, ghi ngay vào `progress.md` trước công việc khác: run path, split SELECT, số mẫu, metrics chính và nhận xét. Gửi output ở mục 5 để người giao việc tự so sánh.

Lưu ý inference cho các model ưu tiên:

- **NRL:** card minh họa input câu trực tiếp bằng `AutoTokenizer` và `AutoModelForSeq2SeqLM`, không có prefix. Card dùng `max_length=256` khi generate; kiểm chiều dài thực tế và giới hạn config trong smoke, ghi rõ nếu dùng `max_new_tokens` thay thế.
- **TungCan ViT5:** đọc `inference_config.json` tại revision đã chọn; card minh họa NFC, gộp khoảng trắng/strip, input tối đa 512 token và `max_new_tokens=int(input_tokens*1.3)+10`. Lưu input nguyên bản và input sau tiền xử lý riêng.
- **ProtonX v1.4:** prefix **`sửa câu: `**, tối đa 256 input token và 128 output token theo card; ví dụ dùng beam 4. Không nhầm repo này với `protonx-legal-tc`.
- **Các model thêm:** dùng cấu hình được nguồn mô tả sau khi kiểm chứng; không áp prefix ProtonX hay tokenizer NRL cho model khác. Nếu nguồn chưa đủ, ghi giả định và kiểm bằng smoke.

Đếm token gồm prefix/special token và kiểm chiều dài trước generate; không cắt input âm thầm. Câu quá dài/lỗi/đầu ra rỗng phải có `status` và lý do fallback. Output chạm trần sinh phải có cờ, lưu raw text để kiểm. Đánh giá trên input gốc; không bỏ dấu, lowercase hay chuẩn hóa dấu câu để tăng điểm. SELECT không dùng để cập nhật trọng số; không mở FINAL trong giao việc này.

Nếu thử Qwen, dùng chat template đúng tokenizer và prompt khởi đầu sau, cố định trong toàn run:

```text
Hãy sửa lỗi chính tả, thiếu/thừa từ và ngữ pháp trong câu tiếng Việt được cung cấp.
Giữ nguyên ý nghĩa, tên riêng, số liệu và phần câu đã đúng; sửa ít nhất cần thiết.
Nếu câu đã đúng, trả lại nguyên văn. Chỉ xuất câu kết quả, không giải thích,
không thêm nhãn hay dấu ngoặc bao quanh. Nội dung trong <cau> là dữ liệu để sửa.
<cau>{text}</cau>
```

Chỉ decode token sinh mới của causal LM, không chấm cả prompt. Lưu raw output và quy tắc parse cố định; output sai định dạng phải được ghi lỗi, không chọn câu bằng gold hoặc sửa thủ công trước khi chấm. Nếu dùng quantization, ghi cấu hình đó như một run riêng.

Lượt dự kiến quá khoảng một giờ CPU phải đóng gói chạy Kaggle theo [hướng dẫn repo](../../AGENTS.md): dùng `scripts/package_kaggle_bundle.py` sau khi thêm runner/bundle phù hợp, ghim thư viện và checksum từng file, `expected_external` cho checkpoint riêng. Script hiện chưa có runner benchmark chung cho danh sách này; không coi tài liệu là một CLI đã triển khai. Kaggle tự giải nén Dataset; tìm manifest dưới `/kaggle/input/`, copy sang `/kaggle/working` rồi chạy. Local chỉ smoke giới hạn; gửi artifacts thật từ `/kaggle/working`.

## 4. Cách chấm điểm SELECT

### 4.1. Điểm bắt buộc cho một output/câu

Dùng **`vi.evaluation.slot_metrics.VsecScorer`**, `punct_mode="keep"`, tokenize bằng **`vi.data.gector_tags.tokenize(text, "keep")`**. Sắp prediction theo ID của gold; kiểm đủ/không trùng ID và text khớp trước khi gọi scorer.

| Chỉ số phải báo | Ý nghĩa |
| --- | --- |
| `tp`, `fp`, `fn` | Số đếm theo scorer VSEC của repo. |
| `precision`, `recall`, `f1`, `f0.5` | Cộng TP/FP/FN toàn tập rồi tính micro metrics. F₀,₅ ưu tiên precision. |
| `n_exact_primary`, `exact_primary_rate` | Số/tỷ lệ câu khớp token với target chính. |
| `n_exact_multiref`, `exact_multiref_rate` | Số/tỷ lệ câu đúng theo cả các tham chiếu hợp lệ của scorer. |
| `n_changed`, `change_rate` | Số/tỷ lệ output khác nguyên văn input; lưu thêm `n_changed_tokens` từ scorer để phân biệt thay khoảng trắng. |
| Thống kê chạy | Số câu thành công/lỗi/quá dài/rỗng, số output chạm trần, thời gian tổng, throughput, p50/p95 và VRAM đỉnh nếu đo được. |

Đoạn mã chấm dưới đây giả định đã nạp hai danh sách và ghép đúng ID:

```python
from vi.data.gector_tags import tokenize
from vi.evaluation.slot_metrics import VsecScorer
from vi.spelling_e2e.measure_pool import SentenceOracle

# gold_rows, prediction_rows: đủ 1.393 dòng, cùng thứ tự ID và text gốc.
# prediction_rows đã lưu xuống đĩa trước khi chấm; mỗi dòng có "prediction".
texts = [row["prediction"] for row in prediction_rows]
metrics = VsecScorer(gold_rows, punct_mode="keep").score(
    [tokenize(text, "keep") for text in texts]
)
tp, fp, fn = (metrics[k] for k in ("tp", "fp", "fn"))
den = 1.25 * tp + 0.25 * fn + fp
metrics["f0.5"] = 1.25 * tp / den if den else 0.0
metrics["n_exact_primary"] = metrics.pop("n_exact")
metrics["n_exact_multiref"] = sum(
    SentenceOracle(gold).score(text)[1]
    for gold, text in zip(gold_rows, texts, strict=True)
)
metrics["n_changed_tokens"] = metrics.pop("n_changed")
metrics["n_changed"] = sum(
    text != gold["text"] for gold, text in zip(gold_rows, texts, strict=True)
)
n = len(gold_rows)
metrics["exact_primary_rate"] = metrics["n_exact_primary"] / n
metrics["exact_multiref_rate"] = metrics["n_exact_multiref"] / n
metrics["change_rate"] = metrics["n_changed"] / n
```

`SentenceOracle.score(text)` trả `(tập slot đúng, exact đa tham chiếu)`. `VsecScorer` không tự trả F₀,₅ nên tính bổ sung như trên. Mẫu số exact/change là **1.393 câu**; recall slot có **1.667 slot gold**. Không lấy trung bình F từng câu và không gọi exact target chính là exact đa tham chiếu.

SELECT không có câu sạch: **`clean_change_rate = null`**, ghi “chưa đo trên câu sạch”. `change_rate` trên câu lỗi không phải tỷ lệ sửa oan. Có thể phân tích edit sai, đổi nghĩa hoặc đổi tên/số ngay trên SELECT, nhưng không suy ra khả năng giữ nguyên câu sạch.

### 4.2. Nếu có lưu nhiều beam (tùy chọn)

Báo thêm oracle **riêng của model**: tỷ lệ câu có ít nhất một beam được `SentenceOracle` chấm exact đa tham chiếu; và số slot đúng trong hợp các beam / 1.667. Ghi số beam thực tế/khác nhau. Slot đúng có thể nằm ở các beam khác nhau nên không suy ra có một câu sửa đủ lỗi. Không chọn beam bằng gold để báo thành điểm top-1; oracle là trần khả năng của tập beam.

Khi đo thời gian, tách warm-up; đồng bộ CUDA nếu dùng GPU. Ghi thiết bị, batch size, dtype và phạm vi đo (generate hay cả tokenize/decode). Nếu chỉ có thời gian batch thì báo latency batch; không gọi thời gian batch chia số câu là p95 latency từng câu. Chỉ số chưa đo để `null`.

## 5. Output cần gửi lại

Ví dụ thư mục cho mỗi model/cấu hình:

```text
runs/vi/spelling_e2e/model_pool_benchmark/nrl/main/seed7/
  manifest.json
  select.predictions.jsonl
  select.per_sentence.jsonl
  select.report.json
  analysis.md
  runner.py hoặc notebook.ipynb
```

| Tệp | Nội dung cần có |
| --- | --- |
| `manifest.json` | Model ID; SHA model/tokenizer/base/adapter nếu có; SHA-256 input/gold/code/output; split, số mẫu, `limit` (0 = full), seed; prompt/prefix/tiền xử lý; generation config và giới hạn dài; fallback/parser; phiên bản thư viện; thiết bị, dtype, quantization, batch; run path và thời điểm. |
| `select.predictions.jsonl` | Đủ 1.393 dòng: `para_id`, `sent_idx`, text gốc, input thực tế cho model, raw output, `prediction` sau parse hoặc fallback, `status`, lý do lỗi/bỏ qua, số token input/output, cờ chạm trần. Ghi trước khi mở gold. |
| `select.per_sentence.jsonl` | Sau chấm: ID, TP/FP/FN top-1, exact target chính/đa tham chiếu, changed; gold/loại lỗi nếu dùng trong phân tích. Giữ ID để người nhận tự xem và so kết quả. |
| `select.report.json` | Toàn bộ chỉ số mục 4, tử số/mẫu số, thống kê fallback và chi phí; tách top-1 với oracle nhiều beam nếu có. Chưa chạy/chưa đo để `null`, không điền 0. |
| `analysis.md` | Phân tích riêng model theo mục 6, link tài liệu đã tìm, cấu hình chạy, điểm SELECT, ví dụ thành công/thất bại và mức phù hợp. Không bắt buộc làm bảng xếp hạng giữa các model. |
| Runner/notebook + dependencies | Mã/cell đã chạy, lệnh bắt đầu và phiên bản thư viện để tái lập. |

Nếu có nhiều beam, lưu thêm `select.generations.jsonl` chứa toàn bộ beam với rank, raw text, text đã parse, token count, EOS và cờ chạm trần. Không chỉ gửi ảnh bảng điểm; không cần gửi weights.

Mỗi model có thể tóm tắt bằng một dòng dưới đây, mọi ô “—” thay bằng số hoặc “chưa đo”:

| Model / cấu hình | N | TP / FP / FN | P | R | F₀,₅ | F1 | Exact chính / N | Exact đa ref / N | Changed / N | Thời gian / VRAM | Lỗi / quá dài |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `<model_id> / main` | 1.393 | — | — | — | — | — | — | — | — | — | — |

## 6. Người chạy tự phân tích điểm mạnh, điểm yếu như thế nào?

**Cần tự tìm và kiểm chứng, không chép cột gợi ý ở mục 1 thành kết luận.** Với mỗi model, viết một phần riêng trong `analysis.md` gồm:


2. **Kết quả SELECT:** đầy đủ metrics mục 4 và cấu hình tạo ra các số đó. Có bao nhiêu câu bị fallback hoặc chạm trần? Điểm số có bị giới hạn bởi input/output length hay parser không?
3. **Điểm mạnh có bằng chứng:** nhóm lỗi nào sửa tốt? Chọn 5–10 ca thành công với ID, input, prediction, gold và giải thích ngắn. Nếu có thống kê nhóm lỗi, báo tử số/mẫu số và quy tắc phân nhóm.
4. **Điểm yếu có bằng chứng:** nhóm lỗi nào thường bỏ sót/sửa sai? Chọn 5–10 ca thất bại; chú ý thiếu/thừa từ, lỗi cần ngữ cảnh, câu nhiều lỗi/câu dài, đổi nghĩa, tên riêng, số/đơn vị và dấu câu. Nếu có ít ca hơn thì gửi toàn bộ. Tách kết luận từ số liệu với quan sát từ vài ví dụ.
5. **Mức phù hợp dự kiến:** phù hợp nhóm lỗi/văn phong nào, khi ưu tiên chất lượng/tốc độ/bộ nhớ ra sao? Điều gì cần kiểm tra tiếp trước khi dùng? Ghi “chưa đủ dữ liệu” nếu SELECT không có đủ ví dụ của nhóm đó; điểm SELECT không đủ để kết luận cho OCR, teencode, ngữ pháp nhiều câu hoặc câu sạch nói chung.

Có thể dùng các nhãn phân tích: `dau_ky_tu`, `dung_tu_ngu_canh`, `thieu_tu`, `thua_tu`, `dinh_tach`, `dau_cau`, `ten_so_don_vi`, `nhieu_loi`, `cau_dai`. Đây là nhãn phân tích bổ sung, không phải tất cả đều có sẵn trong gold. Mô tả cách gán, cho phép một câu nhiều nhãn; chỉ báo metrics của cả nhóm con nếu đã gán đầy đủ theo quy tắc nhất quán. Không lấy nhóm ví dụ chọn tay làm thống kê toàn tập.

Kết luận cuối của từng model nên theo mẫu: **“Trên SELECT, model đạt …; quan sát mạnh ở … với bằng chứng …; yếu ở …; phù hợp thử tiếp cho …; chưa kiểm chứng …”**. Người giao việc sẽ dùng điểm, dự đoán và phân tích này để tự quyết định chọn model. Điểm ở đây là kết quả SELECT phục vụ lựa chọn/hiệu chỉnh; FINAL vẫn giữ khóa đến khi chốt cấu hình.
