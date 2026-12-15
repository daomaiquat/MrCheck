# Nhánh tiếng Anh: tổng hợp sau khi ghép

Nhánh này gộp hai phần làm song song trên W&I+LOCNESS v2.1:
- **Pipeline chính**: tách câu, T5 sinh ứng viên, tầng chọn theo margin τ, rồi ghép lại thành đoạn (run A/B/C, khóa cấu hình trước FINAL). Code nằm ở nhánh `feat/en-selection`.
- **Pipeline của Hiếu**: chọn ứng viên bằng DP có ràng buộc, lọc τ trên GPT-2, kèm thí nghiệm fine-tune T5 bằng LoRA. Code nằm ở nhánh `en`.

Hai bên cùng viết các file module rỗng ban đầu nhưng theo API khác nhau. Khi ghép, **code của Hiếu giữ nguyên đường dẫn**, còn code của pipeline chính được chuyển sang tên mới:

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

`en/data/m2_loader.py` chứa cả hàm chuẩn bị dữ liệu dev của pipeline chính (`parse_m2`, `assign_splits`, `load_dev`, ...) và lớp `M2Loader` của pipeline DP.

## Cấu trúc

| Phần | File chính |
|---|---|
| Dữ liệu, chia TUNE/FINAL theo bài (phân tầng A/B/C/N, seed 13, 175/175 bài) | `en/data/m2_loader.py`, `en/data/paragraph_refs.py`, `scripts/export_paragraphs.py` → `data/processed/en/` |
| Pipeline chính (run A/B/C, Oracle, bootstrap) | `common/{span_splitter,span_merger,beam_pool,margin_selection,bootstrap}.py`, `en/{gpt2_fluency,margin_pipeline,paragraph_pipeline,run_final}.py`, `en/evaluation/{errant_eval,oracle,tune_selection}.py`, `en/run_c.locked.json`, `en/RESULTS_FINAL.md` |
| Demo | `scripts/demo_en.py` (dùng `en/margin_pipeline.py` + cấu hình đã khóa), chạy bằng `python -m scripts.demo_en` |
| Pipeline của Hiếu (DP + ràng buộc) | `common/{selection,scoring,constraints,schema,run_template}.py`, `en/pipeline.py`, `en/data/{m2_loader,m2_alignment,paragraph_builder}.py`, `scripts/{generate_candidates,run_selection,tune_threshold,evaluate}.py`. Lần chạy cuối của pipeline này dùng dữ liệu cũ nên chưa có điểm FINAL trên tập chung |
| Fine-tune LoRA | `scripts/{finetune_t5_lora,evaluate_t5_lora,generate_lora_sentences}.py`, `outputs/finetuned/t5-base-grammar-lora-v1/`, `outputs/evaluation/t5_lora_v1*/` |
| Chấm chung mọi hệ thống bằng một bộ chấm | `scripts/score_systems.py` |
| Kết quả cuối (bản sao từ `runs/`, vì `runs/` không commit) | `outputs/evaluation/en_final/` |

## Dữ liệu

- Dữ liệu gốc W&I+LOCNESS đặt tại `data_en/wi+locness/` theo hướng dẫn trong `data_en/DATA_GUIDE.md`.
- `data/processed/en/` là bản đoạn TUNE/FINAL đã export (783 + 810 đoạn), dùng chung cho cả hai pipeline.
- Cả hai pipeline chỉ dùng bộ **dev** để dò tham số (TUNE) và báo điểm (FINAL). LoRA được train trên các đoạn của TUNE. FINAL là các bài khác hẳn nên điểm FINAL của LoRA vẫn hợp lệ, nhưng τ cho LoRA không dò được trên TUNE.

## Kết quả (FINAL, mức đoạn, 810 đoạn / 175 bài, chấm bằng ERRANT)

| Hệ thống | Đầu vào T5 | P | R | F0.5 |
|---|---|---|---|---|
| T5 gốc | cả đoạn | 0,423 | 0,192 | 0,3412 |
| T5 + LoRA | cả đoạn | 0,517 | 0,165 | 0,3629 |
| T5 gốc, top-1 (run B) | từng câu | 0,528 | 0,249 | 0,4312 |
| T5 + LoRA, top-1 | từng câu | 0,571 | 0,224 | 0,4358 |
| **T5 gốc + tầng chọn (run C)** | từng câu | 0,531 | 0,280 | **0,4504** |

Bootstrap 95% cặp đôi theo bài (1.000 lần lấy mẫu lại):
- Tách câu (B so với T5 gốc đưa cả đoạn, cùng một mô hình): **+0,090** [0,072; 0,111].
- Tầng chọn (C so với B): **+0,019** [0,010; 0,029].
- LoRA khi đưa cả đoạn: **+0,022** [0,007; 0,036]. LoRA khi chạy theo từng câu: **−0,000** [−0,012; 0,012]. LoRA làm P tăng và R giảm; số đoạn sạch bị sửa nhầm giảm từ 104 xuống 68 trên 187.
- C so với LoRA chạy theo câu: **+0,015** [0,001; 0,028].

Kết quả mức câu và các ablation xem trong `en/RESULTS_FINAL.md`. File đầu ra và điểm của từng hệ thống nằm trong `outputs/evaluation/en_final/`. Run B do Hiếu chạy lại trên GPU khác trùng 793/810 đoạn (F0.5 0,4359 so với 0,4312).

## Không thực hiện so với plan

- GECToR (E.2) và bảng so sánh hai paradigm T5/GECToR (E.1): không làm; hai file khung rỗng đã bỏ.
- Pipeline DP của Hiếu chưa chạy lại trên dữ liệu chung, nên không có dòng trong bảng kết quả.

## Chạy lại

```bash
python -m en.data.m2_loader           # đọc dev M2, chia TUNE/FINAL -> runs/en/data/
python -m en.data.paragraph_refs --refs   # dựng đoạn + đáp án mức đoạn
python -m en.run_final                    # FINAL với cấu hình đã khóa (không chạy lại nếu thiếu --force)
python -m scripts.demo_en                 # demo Gradio
python scripts/generate_lora_sentences.py # LoRA theo từng câu (cần GPU + peft)
python scripts/score_systems.py --system NAME=FILE ... # chấm một hệ thống bất kỳ trên FINAL
```
