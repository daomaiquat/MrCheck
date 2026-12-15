# STRUCTURE.md — Bản đồ cấu trúc code chung

Toàn bộ file `.py` hiện là **skeleton trống (0 byte)**: chỉ chốt tên và vị trí, chưa có code.
Mỗi file ánh xạ tới một mục trong [`plan_v2.md`](plan_v2.md). Ai code file nào thì mở plan ở mục tương ứng.

## Luồng dữ liệu tổng quan (plan I.2)

```
Đoạn văn đầu vào
   │
   ▼
api/main.py ──► api/language_detection.py        (nhận diện vi / en)
   │
   ▼
api/dispatcher.py ──► vi/pipeline.py  hoặc  en/pipeline.py
   │
   ▼
Giai đoạn 1 · Tách câu      common/sentence_splitter.py → câu + offset          (I.4.1)
Giai đoạn 2 · Sinh ứng viên vi|en/candidate_generators/ → candidates.jsonl      (I.5)
                             + vi|en/fluency_scorer.py (pll_tok)
                             + common/scoring.py (logp_tok, z-score)
Giai đoạn 3 · Chọn theo đoạn common/selection.py + constraints → selection.jsonl (I.6)
   │
   ▼
common/paragraph_merger.py → đoạn đã sửa + cờ lỗi liên câu (I.4.4)
```

Hai nhóm giao tiếp **duy nhất** qua JSONL theo schema I.3 (định nghĩa trong `common/schema.py`):
`paragraphs.jsonl`, `candidates.jsonl`, `selection.jsonl`, `manifest.json`.
Kết quả mỗi lần chạy lưu ở `runs/<lang>/` (thư mục dữ liệu, tạo lúc chạy, không commit file lớn).

## Phân công sở hữu (plan I.9)

| Thư mục | Sở hữu | Quy tắc |
|---|---|---|
| `common/` | Chung — Phần I | Mọi thay đổi phải được người của nhánh kia review chéo; mỗi PR một mục đích |
| `vi/` | Nhóm tiếng Việt — Phần II | Tự chịu trách nhiệm |
| `en/` | Nhóm tiếng Anh — Phần III | Tự chịu trách nhiệm |
| `api/`, `scripts/`, `tests/` | Chung | Ghép cả hai nhánh; `tests/` là hàng rào CI cho `common/` |
| `data_en/` | Tham khảo — dùng chung | Nhánh Anh dùng chính (E.3); dataset gốc bị gitignore, không commit |

Lưu ý: "hai nhánh" của dự án là **hai thư mục `vi/` và `en/` trong cùng repo**, không phải hai git branch — để phần dùng chung không trôi khỏi nhau.

## api/ — điểm vào: nhận diện đầu vào, chuyển hướng sang 2 nhánh

| File | Việc | Plan |
|---|---|---|
| `main.py` | App API (mặc định FastAPI), endpoint nhận đoạn văn, trả đoạn đã sửa + cờ lỗi | I.2 |
| `schemas.py` | Khung request / response (Pydantic) | I.2 |
| `language_detection.py` | Nhận diện đầu vào là tiếng Việt hay tiếng Anh | I.2 |
| `dispatcher.py` | Chuyển hướng sang `vi/pipeline.py` hoặc `en/pipeline.py` | I.2 |

## common/ — Phần I, sở hữu chung, review chéo bắt buộc

| File | Việc | Plan |
|---|---|---|
| `schema.py` | Định nghĩa + validate schema JSONL (paragraphs / candidates / selection) | I.3 |
| `manifest.py` | Đọc/ghi `manifest.json`: trọng số, ngưỡng, seed, revision, phiên bản thư viện | I.3 |
| `sentence_splitter.py` | Tách câu bằng regex, trả về offset | I.4.1 |
| `text_normalizer.py` | NFC khi nạp + chuẩn hóa đầu ra mô hình sinh | I.4.2–I.4.3 |
| `paragraph_merger.py` | Ghép đoạn theo span, giữ khoảng trắng/xuống dòng | I.4.4 |
| `invariants.py` | Bất biến kiểm tự động sau mỗi lần chạy | I.4.5 |
| `candidate_pool.py` | Hợp nhất pool ứng viên các nguồn, lọc trùng/rỗng/vỡ câu, thêm câu gốc | I.5.1–I.5.2 |
| `scoring.py` | `logp_tok` (kèm hiệu chỉnh offset theo nguồn), z-score trong pool từng câu | I.5.3, I.5.5 |
| `pool_diagnostics.py` | Chẩn đoán pool: top-1 từng nguồn, phủ top-K, đa dạng, vượt giới hạn token | I.5.6 |
| `constraints.py` | Ràng buộc cứng: multiset NER + ngân sách thay đổi trong DP | I.6 |
| `term_normalizer.py` | Chuẩn hóa thuật ngữ toàn đoạn, thêm ứng viên "dạng chuẩn" | I.6 |
| `selection.py` | Tầng chọn: hàm điểm, margin `τ`, guardrail, DP bậc một, gain câu kề | I.6 |
| `cross_sentence_flags.py` | Gắn cờ lỗi liên câu (không sửa) | I.6 |
| `run_template.py` | Thang chạy A–F + Oracle; mỗi nhánh lắp mô hình của mình | I.7 |
| `evaluation.py` | Chỉ số chung: P/R/F₁, bootstrap 95%, McNemar, approximate randomization | I.8 |

## vi/ — Phần II, nhóm tiếng Việt

| File | Việc | Plan |
|---|---|---|
| `pipeline.py` | Lắp mô hình Việt vào pipeline chung; đăng ký với `api/dispatcher.py` | V.1 |
| `candidate_generators/bmd1905_generator.py` | Ứng viên chính tả, dấu, teencode (checkpoint bmd1905 v2) | V.2 |
| `candidate_generators/bartpho_generator.py` | Ứng viên ngữ pháp, cấu trúc (BARTpho fine-tune) | V.2, V.4 |
| `fluency_scorer.py` | PhoBERT pseudo-perplexity theo token (`pll_tok`) | I.5.4 |
| `embedding_model.py` | `vietnamese-sbert` guardrail + FastText đối chứng | V.2 |
| `ner_extractor.py` | NER (underthesea/VnCoreNLP) + token viết hoa + regex số/ngày | V.2 |
| `data/vsec_loader.py` | Nạp VSEC, chia stratified TUNE/FINAL | V.3.1 |
| `data/vilexnorm_loader.py` | Nạp ViLexNorm theo split công bố | V.3.2 |
| `data/wiki_noise.py` | Đoạn Wikipedia + nhiễu chính tả 3 mức A/B/C + tập sạch | V.3.3 |
| `data/grammar_noise.py` | Nhiễu ngữ pháp khuôn G1–G5 qua `vgec-forge`, khuôn hold-out cho FINAL | V.3.3 |
| `data/ngram_overlap.py` | Kiểm trùng n-gram với dataset bmd1905 / nrl-ai | V.3.4 |
| `finetune/prepare_dataset.py` | Chuẩn bị dữ liệu CPU, xuất JSONL Kaggle Dataset | V.4.3 |
| `finetune/train_lora.py` | LoRA BARTpho trên Kaggle T4 (fp16) | V.4.2 |
| `finetune/train_full.py` | Full fine-tune dự phòng khi LoRA underfit | V.4.2 |
| `evaluation/slot_metrics.py` | Chấm slot nhiễu tổng hợp theo vị trí, P/R/F₁ theo mức/khuôn | I.8, V.3.3 |
| `evaluation/zero_shot_probe.py` | Probe zero-shot 20 câu khuôn G1–G5 qua bmd1905 | V.5 |
| `evaluation/gain_precheck.py` | Đo jitter embedding 500 cặp + AUC cosine trước khi mở `λ > 0` | I.6, V.5 |

## en/ — Phần III, nhóm tiếng Anh

> Cấu trúc thực tế của phần tiếng Anh sau khi ghép, kết quả và cách chạy lại: xem `en/README_EN.md`. GECToR (E.2) và bảng so sánh paradigm (E.1) không thực hiện.

| File | Việc | Plan |
|---|---|---|
| `pipeline.py` | Lắp mô hình Anh vào pipeline chung; đăng ký với `api/dispatcher.py` | E.1 |
| `candidate_generators/t5_generator.py` | Ứng viên chính: `vennify/t5-base-grammar-correction` | E.2 |
| `candidate_generators/gector_tagger.py` | Ứng viên paradigm tagger GECToR (timebox 1 ngày) | E.2 |
| `fluency_scorer.py` | GPT-2 perplexity theo token (`pll_tok`) | I.5.4 |
| `embedding_model.py` | `all-MiniLM-L6-v2` guardrail | E.2 |
| `ner_extractor.py` | spaCy `en_core_web_sm` + regex số/ngày/tháng | E.2 |
| `data/m2_loader.py` | Nạp `ABCN.dev.gold.bea19.m2` (350 bài, 4.384 câu) | E.3.1 |
| `data/paragraph_builder.py` | Dựng đoạn gold từ `json/*.dev.json`, áp edit từ cuối về đầu | E.3.2 |
| `data/m2_alignment.py` | Khớp splitter với đơn vị câu M2, đo tỷ lệ khớp tuyệt đối | E.3.4 |
| `evaluation/errant_wrapper.py` | ERRANT F₀.₅ + approximate randomization | E.3.1, E.3.5 |
| `evaluation/paradigm_comparison.py` | Bảng so sánh hai paradigm T5 vs GECToR trên cùng dev | E.1 |

## tests/ — hàng rào CI cho common/

| File | Việc | Plan |
|---|---|---|
| `test_splitter_edge_cases.py` | Dấu ba chấm, `TP.HCM`, số thập phân, ngoặc kép, xuống dòng, câu cuối thiếu dấu | I.4.1 |
| `test_merger_invariants.py` | Số câu/thứ tự, không mất ký tự ngoài span, câu lặp, vào rỗng ra rỗng | I.4.5 |
| `test_schema.py` | Validate dòng JSONL theo schema I.3 | I.3 |
| `test_selection.py` | DP, margin, lọc multiset, ngân sách thay đổi | I.6 |
| `test_scoring.py` | Z-score trong pool, fallback thứ hạng, hiệu chỉnh offset | I.5.3, I.5.5 |

## scripts/ — chạy từ terminal (chung, không phải package)

| File | Việc |
|---|---|
| `run_api.py` | Khởi động server API |
| `build_paragraphs.py` | Dựng `paragraphs.jsonl` từ nguồn dữ liệu của nhánh |
| `generate_candidates.py` | Giai đoạn 2: sinh `candidates.jsonl` |
| `run_selection.py` | Giai đoạn 3: chọn + ghép → `selection.jsonl` + đoạn đã sửa |
| `run_experiment.py` | Chạy thang A–F + Oracle theo I.7 |
| `evaluate.py` | Tính chỉ số theo I.8, xuất bảng |

## data_en/ — dữ liệu tiếng Anh tham khảo (audit + dataset gộp một chỗ)

Dataset gốc **không nằm trong git** (bị `.gitignore`); máy mới clone phải tự đặt lại theo hướng dẫn trong `DATA_GUIDE.md`.

| File / thư mục | Nội dung | Plan |
|---|---|---|
| `wi+locness/` | Dataset W&I+LOCNESS release 2.1 (21MB, bị gitignore) | E.3 |
| `DATA_GUIDE.md` | Hướng dẫn dùng + metadata bộ dữ liệu | E.3 |
| `audit_wi_locness.md` | Báo cáo rà soát tổng quan bộ dữ liệu | E.3 |
| `audit/audit_report.md` | Báo cáo audit chi tiết: kích thước, ca biên | E.3 |
| `audit/samples/` | Trích đoạn mẫu (câu dài, nhiều edit, noop, theo loại lỗi) — căn cứ cho ca biên splitter và dựng đoạn gold | E.3.2, I.5.6 |
| `audit/stats/` | Số liệu máy đọc được (CSV/JSON) cho phân tích lỗi tuần 5 | E.4 |
| `audit/scripts/audit_data.py` | Script sinh audit, chạy lại được | I.8 |

Plan E.3 viết "từ `wi+locness/` trong repo" — đường dẫn thực tế sau khi gom là `data_en/wi+locness/`. Dữ liệu tiếng Việt sau này đặt đối xứng tại `data_vi/`.

## Quy ước bắt buộc

1. Trọng số (`w₁, w₂, λ`), ngưỡng (`τ`, guardrail), seed chỉ nằm trong `manifest.json`, không hard-code trong `common/` (plan I.9).
2. Đổi schema JSONL phải sửa Phần I của `plan_v2.md` trước, rồi review chéo (plan I.3).
3. File skeleton để trống: mỗi người code đúng file được phân; không đụng file của nhánh khác nếu không có review chéo.
4. Kết quả chạy đặt ở `runs/<lang>/`; checkpoint và tệp dữ liệu lớn không commit, chỉ ghi đường dẫn vào manifest. Dữ liệu tham khảo tiếng Anh đã gom tại `data_en/`; dữ liệu tiếng Việt khi có đặt đối xứng ở `data_vi/`.
