# Phần tiếng Anh: hệ thống, kết quả và cách chạy lại

Dữ liệu: W&I+LOCNESS v2.1 (BEA-2019), bộ dev có đáp án, chia theo bài luận thành TUNE (dò tham số) và FINAL (báo điểm).
Phần tiếng Anh gồm ba hướng, cùng dùng một bộ dữ liệu và một bộ chấm:

- **Sinh câu (seq2seq), tách câu + tầng chọn theo margin**: T5 sinh ứng viên cho từng câu, tầng chọn kết hợp log-prob T5, độ trôi chảy GPT-2 và số chỗ sửa, chỉ sửa khi hơn câu gốc ít nhất τ (run A/B/C).
- **Sinh câu (seq2seq), tầng chọn quy hoạch động (DP) có ràng buộc**: giữ số và thực thể, độ giống nghĩa (embedding), lọc τ trên GPT-2, tối ưu lựa chọn trên cả đoạn; kèm thí nghiệm fine-tune T5 bằng LoRA.
- **Gắn nhãn (tagging), GECToR**: mô hình `gotutiyan/gector-roberta-base-5k` có sẵn, gắn nhãn sửa cho từng từ; hai ngưỡng suy luận được dò trên TUNE.

## Phân công và liên kết

- **Khung chung:** `common/` (schema ứng viên, ràng buộc, invariants, manifest) do Hiếu xây dựng, dùng chung với phần tiếng Việt.
- **Dữ liệu chung:** dev được chia TUNE/FINAL theo bài (phân tầng A/B/C/N, seed 13, 175/175 bài) và xuất ra `data/processed/en/` (783 + 810 đoạn). Mọi hệ thống, kể cả LoRA và GECToR, đều dò tham số và chấm điểm trên đúng tập này.
- **Bộ chấm chung:** ERRANT ở mức đoạn, kèm bootstrap cặp đôi theo bài (`scripts/score_systems.py`), nên mọi con số so sánh trực tiếp được với nhau.
- **Quy trình chung:** mỗi hệ thống dò tham số trên TUNE, ghi vào file khóa (`en/run_c.locked.json`, `en/dp.locked.json`, `en/gector.locked.json`), sau đó mới chạy FINAL đúng một lần.
- **Kiểm chứng chéo:** run B được chạy lại độc lập trên máy khác (trong thí nghiệm LoRA và pipeline DP), trùng 793/810 đoạn.

## Kết quả (FINAL, mức đoạn, 810 đoạn / 175 bài, chấm bằng ERRANT)

| Hệ thống | Cách tiếp cận | Đầu vào | P | R | F0.5 | Đoạn sạch bị sửa |
|---|---|---|---|---|---|---|
| T5 gốc | seq2seq | cả đoạn | 0,423 | 0,192 | 0,3412 | 105/187 |
| T5 + LoRA | seq2seq | cả đoạn | 0,517 | 0,165 | 0,3629 | 65/187 |
| T5 + tầng chọn DP | seq2seq | từng câu | 0,433 | 0,280 | 0,3899 | 89/187 |
| T5 gốc, top-1 (run B) | seq2seq | từng câu | 0,528 | 0,249 | 0,4312 | 102/187 |
| T5 + LoRA, top-1 | seq2seq | từng câu | 0,571 | 0,224 | 0,4358 | 68/187 |
| T5 gốc + tầng chọn margin (run C) | seq2seq | từng câu | 0,531 | 0,280 | 0,4504 | 100/187 |
| **GECToR** (kc 0,4; me 0,7) | tagging | từng câu | **0,716** | **0,322** | **0,5751** | **9/187** |

Bootstrap 95% cặp đôi theo bài (1.000 lần lấy mẫu lại), hiệu F0.5:

| So sánh | Hiệu | Khoảng tin cậy 95% |
|---|---|---|
| GECToR − run B (tagging so với seq2seq) | **+0,144** | [0,118; 0,171] |
| GECToR − run C | **+0,125** | [0,100; 0,153] |
| GECToR − tầng chọn DP | **+0,185** | [0,161; 0,210] |
| Run B − T5 gốc đưa cả đoạn (tách câu, cùng mô hình) | **+0,090** | [0,072; 0,111] |
| Run C − run B (tầng chọn margin) | **+0,019** | [0,010; 0,029] |
| Tầng chọn DP − T5 top-1 cùng ứng viên | **−0,046** | [−0,066; −0,026] |
| Run C − tầng chọn DP | **+0,061** | [0,043; 0,078] |
| LoRA − T5 gốc, đưa cả đoạn | **+0,022** | [0,007; 0,036] |
| LoRA − T5 gốc, từng câu | −0,000 | [−0,012; 0,012] |
| Run C − LoRA từng câu | **+0,015** | [0,001; 0,028] |
| T5 top-1 chạy lại − run B (tái lập) | +0,005 | [0,000; 0,010] |

Nhận xét:
- **GECToR tốt nhất, chủ yếu nhờ độ chính xác.** Gắn nhãn sửa tại chỗ thay vì viết lại câu, nên rất ít sửa thừa: chỉ 9/187 đoạn sạch bị sửa nhầm, so với khoảng 100/187 của các hệ T5. Độ phủ cũng cao nhất.
- **Tách câu là bước quan trọng nhất với T5** (+0,090): đưa cả đoạn vào, T5 hay làm rơi câu.
- **Tầng chọn margin giúp T5** (+0,019) vì giữ trọng số lớn cho log-prob của T5. **Tầng chọn DP làm giảm F0.5** (−0,046): chọn theo độ trôi chảy GPT-2 ưu tiên các ứng viên viết lại nhiều hơn, R tăng nhẹ nhưng P giảm từ 0,527 xuống 0,433.
- **LoRA làm T5 thận trọng hơn** (P tăng, R giảm, ít sửa nhầm đoạn sạch hơn) nhưng không tăng F0.5 khi chạy theo câu.

Kết quả mức câu và các ablation của run C xem trong `en/RESULTS_FINAL.md`. Điểm và bootstrap của từng hệ thống: `outputs/evaluation/en_final/systems/`.

## Hạn chế cần lưu ý

- **GECToR:** checkpoint do tác giả chọn trên BEA-19 dev, bộ chứa cả TUNE và FINAL, nên điểm có thể hơi lạc quan. Hai ngưỡng suy luận do nhóm dò lại chỉ trên TUNE (24 cấu hình; lưới được mở rộng về phía ngưỡng cao trước khi chấm FINAL vì đỉnh lần đầu nằm ở biên). F0.5 trên TUNE (0,5792) và FINAL (0,5751) gần nhau. Mô hình được huấn luyện trên dữ liệu BEA-2019, cùng miền với W&I.
- **LoRA:** train trên các đoạn của TUNE, nên không dò được τ cho LoRA; điểm FINAL vẫn hợp lệ vì FINAL là các bài khác.
- **DP:** τ được dò bằng bộ chấm riêng trong `scripts/tune_threshold.py`; điểm FINAL trong bảng do bộ chấm chung tính.
- GECToR chỉ dùng mô hình có sẵn, không fine-tune.

## Hướng phát triển

- Thống nhất schema ứng viên để chạy cả hai tầng chọn (margin, DP) trên cùng một bộ ứng viên.
- Đưa câu của GECToR vào bộ ứng viên của tầng chọn margin (kết hợp tagging và seq2seq).
- Fine-tune T5 bằng LoRA trên `train.json` (nhiều dữ liệu hơn), dò τ trên TUNE.

## Cấu trúc

Khi ghép hai nhánh, các module của pipeline DP giữ đường dẫn gốc; các module của pipeline margin trùng tên được đặt tên mới:

| Tên cũ (feat/en-selection) | Tên mới |
|---|---|
| `common/candidate_pool.py` | `common/beam_pool.py` |
| `common/evaluation.py` | `common/bootstrap.py` |
| `common/paragraph_merger.py` | `common/span_merger.py` |
| `common/selection.py` | `common/margin_selection.py` |
| `common/sentence_splitter.py` | `common/span_splitter.py` |
| `en/candidate_generators/t5_generator.py` | `en/candidate_generators/t5_beam_generator.py` |
| `en/data/paragraph_builder.py` | `en/data/paragraph_refs.py` |
| `en/evaluation/errant_wrapper.py` | `en/evaluation/errant_eval.py` |
| `en/fluency_scorer.py` | `en/gpt2_fluency.py` |
| `en/pipeline.py` | `en/margin_pipeline.py` |

`en/data/m2_loader.py` chứa cả hàm chuẩn bị dữ liệu dev (`parse_m2`, `assign_splits`, `load_dev`, ...) và lớp `M2Loader` của pipeline DP.

| Phần | File chính |
|---|---|
| Dữ liệu, chia TUNE/FINAL | `en/data/m2_loader.py`, `en/data/paragraph_refs.py`, `scripts/export_paragraphs.py` → `data/processed/en/` |
| Tầng chọn margin (run A/B/C, Oracle) | `common/{span_splitter,span_merger,beam_pool,margin_selection,bootstrap}.py`, `en/{gpt2_fluency,margin_pipeline,paragraph_pipeline,run_final}.py`, `en/evaluation/{errant_eval,oracle,tune_selection}.py`, `en/run_c.locked.json`, `en/RESULTS_FINAL.md` |
| Tầng chọn DP | `common/{selection,scoring,constraints,schema,run_template}.py`, `en/pipeline.py`, `en/data/{m2_alignment,paragraph_builder}.py`, `scripts/{generate_candidates,run_selection,tune_threshold,evaluate}.py`, `notebooks/en_dp_colab.ipynb`, `en/dp.locked.json`, `outputs/evaluation/dp_en/` |
| Fine-tune LoRA | `scripts/{finetune_t5_lora,evaluate_t5_lora,generate_lora_sentences}.py`, `outputs/finetuned/t5-base-grammar-lora-v1/`, `outputs/evaluation/t5_lora_v1*/` |
| GECToR | `scripts/{gector_en,tune_gector}.py`, `notebooks/gector_en_colab.ipynb`, `en/gector.locked.json`, `outputs/evaluation/gector_en/` |
| Chấm chung, so sánh | `scripts/score_systems.py`, `outputs/evaluation/en_final/` |
| Demo | `scripts/demo_en.py` (tầng chọn margin + cấu hình đã khóa) |

## Chạy lại

```bash
python -m en.data.m2_loader                # đọc dev M2, chia TUNE/FINAL -> runs/en/data/
python -m en.data.paragraph_refs --refs    # dựng đoạn + đáp án mức đoạn
python scripts/export_paragraphs.py        # xuất data/processed/en/ cho các pipeline khác
python -m en.run_final                     # run B/C trên FINAL với cấu hình đã khóa
python -m scripts.demo_en                  # demo Gradio
python -m scripts.demo_compare_en          # demo so sánh GECToR và T5 + tầng chọn (cần data/verb-form-vocab.txt)

# GPU (Colab/Kaggle): notebooks/en_dp_colab.ipynb, notebooks/gector_en_colab.ipynb,
#                     scripts/generate_lora_sentences.py
python scripts/tune_gector.py              # chọn ngưỡng GECToR trên TUNE, ghi en/gector.locked.json

# Bảng so sánh trên FINAL (một lệnh cho tất cả hệ thống)
python scripts/score_systems.py \
  --corrected outputs/evaluation/dp_en/final.corrected.jsonl \
  --cands outputs/evaluation/dp_en/final.candidates.jsonl --label dp \
  --system gector=outputs/evaluation/gector_en/final.kc0.4_me0.7.jsonl \
  --system lora_base=outputs/evaluation/t5_lora_v1/base_predictions.jsonl \
  --system lora_tuned=outputs/evaluation/t5_lora_v1/tuned_predictions.jsonl \
  --system base_sent=outputs/evaluation/t5_lora_v1_sent/final.base_sent.jsonl \
  --system lora_sent=outputs/evaluation/t5_lora_v1_sent/final.lora_sent.jsonl \
  --pair lora_base:lora_tuned --pair base_sent:lora_sent --pair dp_C:gector
```
