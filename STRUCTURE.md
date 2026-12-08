# STRUCTURE.md — Bản đồ cấu trúc code chung

Các module dữ liệu Việt, tách–ghép/schema/manifest dùng chung, run A và probe/jitter tuần 1 đã được triển khai. Các file còn trống vẫn là skeleton cho tuần sau. Trạng thái và lệnh tái lập xem `docs/vi/week1.md`.
Mỗi file ánh xạ tới một mục trong [`plan_v2.md`](plan_v2.md). Ai code file nào thì mở plan ở mục tương ứng.
Dữ liệu tiếng Việt (nguồn, schema và luồng train/đánh giá) nằm trong [hướng dẫn xử lý dữ liệu](docs/vi/data_processing.md).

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

Hai nhóm dùng `common/schema.py` cho các bản ghi đoạn văn, ứng viên và kết quả chọn.
`common/manifest.py` phụ trách `manifest.json` và thông tin tái lập.
Lưu kết quả mỗi lần chạy ở `runs/<lang>/`, checkpoint đã tải hoặc chọn để tái dùng ở `checkpoints/<lang>/`, và gói demo ở `artifacts/<lang>/`. Notebook, ZIP tải lên và nguồn dữ liệu cá nhân nằm ở `local/`. Git bỏ qua bốn thư mục này. Báo cáo chia sẻ nằm ở `reports/<lang>/`.

## Phân công sở hữu (plan I.9)

| Thư mục | Sở hữu | Quy tắc |
|---|---|---|
| `common/` | Chung — Phần I | Mọi thay đổi phải được người của nhánh kia review chéo; mỗi PR một mục đích |
| `vi/` | Nhóm tiếng Việt — Phần II | Tự chịu trách nhiệm |
| `en/` | Nhóm tiếng Anh — Phần III | Tự chịu trách nhiệm |
| `api/`, `scripts/`, `tests/` | Chung | Ghép cả hai nhánh; `tests/` là hàng rào CI cho `common/` |
| `data/vi/`, `reports/vi/` | Nhóm tiếng Việt | Nguồn, tập chấm và split lock, tập huấn luyện, báo cáo |
| `data/en/`, `reports/en/` | Nhóm tiếng Anh | W&I+LOCNESS, dữ liệu TUNE/FINAL, audit và kết quả TUNE |

Lưu ý: "hai nhánh" của dự án là **hai thư mục `vi/` và `en/` trong cùng repo**, không phải hai git branch — để phần dùng chung không trôi khỏi nhau.

## api/ — điểm vào: nhận diện đầu vào, chuyển hướng sang 2 nhánh

Các tệp trong `api/` hiện là khung triển khai.
Pipeline Anh đã có trong `en/pipeline.py`. Phần xử lý tiếng Việt hiện chạy qua các module dữ liệu, sinh ứng viên, huấn luyện và đánh giá riêng.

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
| `jsonl.py` | Đọc và ghi JSONL theo model Pydantic của hợp đồng trao đổi | I.3 |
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
| `candidate_generators/gector_generator.py` (dự kiến) | Nạp checkpoint GECToR-PhoBERT, sửa tối đa 5 vòng, xuất ứng viên và cờ detect | V.4.6 |
| `fluency_scorer.py` | PhoBERT pseudo-perplexity theo token (`pll_tok`) | I.5.4 |
| `embedding_model.py` | `vietnamese-sbert` guardrail + FastText đối chứng | V.2 |
| `ner_extractor.py` | NER (underthesea/VnCoreNLP) + token viết hoa + regex số/ngày | V.2 |
| `data/vsec_loader.py` | Nạp VSEC, canh vị trí theo âm tiết sau NFC, slot xóa (alt rỗng) + `gold_alts` đa tham chiếu, chia stratified TUNE/FINAL | V.3.1 |
| `data/vilexnorm_loader.py` | Nạp ViLexNorm theo split công bố | V.3.2 |
| `data/vgec_loader.py` | Nạp VGEC 2026 (457 câu thật), xuất probe ngoài lai + chấm mức câu best-of-đa-tham-chiếu | V.3.5 |
| `data/wiki_noise.py` | Đoạn Wikipedia + nhiễu chính tả 3 mức A/B/C + tập sạch | V.3.3 |
| `data/grammar_noise.py` | Nhiễu ngữ pháp khuôn G1–G6 rule-based (G6 = thừa từ theo phân bố VGEC), hold-out G4/G5 chỉ FINAL, sinh biến thể deterministic ≥400 đoạn/split, cặp fine-tune + `build_finetune_corpus` (train khóa + mở rộng tag `_x` + cặp chính tả theo `sent_spans`), không chạy vgec-forge dùng LLM | V.3.3, V.4 |
| `data/ngram_overlap.py` | Kiểm trùng n-gram với dataset bmd1905 / nrl-ai | V.3.4 |
| `data/spelling_dataset.py` | Gom cặp câu gốc cho spelling và tách train/dev/select | V.4.6 |
| `data/gector_tags.py` | Xuất mỗi vòng một mẫu, vocab và báo cáo độ phủ vào `data/vi/generated/spelling_tags/` | V.4.6 |
| `data/schema.py` | Model đoạn train nội bộ dựa trên các trường chung, kiểm tra NFC và độ phủ span | I.3, V.3 |
| `finetune/prepare_dataset.py` | Sao chép các split chính tả, ghép cặp train bổ sung nếu có, xuất nhãn và manifest checksum | V.4.6 |
| `finetune/train_lora.py` | Khung trainer LoRA BARTpho trên GPU CUDA | V.4.2 |
| `finetune/train_full.py` | Full fine-tune dự phòng khi LoRA underfit | V.4.2 |
| `finetune/train_gector.py` | Đọc tag theo vòng, căn subword, train hai đầu PhoBERT và lưu checkpoint | V.4.6 |
| `evaluation/slot_metrics.py` | Chấm phát hiện và sửa theo vị trí, hỗ trợ gold đa tham chiếu và gold rỗng của VSEC | I.8, V.4.6 |
| `evaluation/zero_shot_probe.py` | Probe zero-shot 20 câu khuôn G1–G5 qua bmd1905 | V.5 |
| `evaluation/gain_precheck.py` | Đo jitter embedding 500 cặp + AUC cosine trước khi mở `λ > 0` | I.6, V.5 |

### Chạy GECToR qua CLI

Các module trong `vi.finetune` và `vi.evaluation` nhận đường dẫn dữ liệu, checkpoint và thiết bị qua CLI. Xem quy trình chuẩn bị dữ liệu, huấn luyện và hiệu chỉnh SELECT trong [tài liệu GECToR](docs/vi/spelling_model_architecture.md#chạy-gector-qua-cli).

## en/ — Phần III, nhóm tiếng Anh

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

## scripts/ — lệnh chạy từ terminal

| File | Việc |
|---|---|
| `run_api.py` | Khung lệnh khởi động server API |
| `build_paragraphs.py` | Dựng `paragraphs.jsonl` từ nguồn dữ liệu của nhánh |
| `generate_candidates.py` | Giai đoạn 2: sinh `candidates.jsonl` |
| `run_selection.py` | Giai đoạn 3: chọn + ghép → `selection.jsonl` + đoạn đã sửa |
| `run_experiment.py` | Run A kiểm tra giữ nguyên câu gốc, vị trí và thứ tự câu | I.7 |
| `evaluate.py` | Tính chỉ số theo I.8, xuất bảng |
| `vi/` | Dựng và xác minh dữ liệu Việt, tải tài nguyên, chạy audit và xuất báo cáo tuần 1 |
| `en/` | Audit BEA-2019, phân tích điểm và thử ngưỡng tiếng Anh |

## Dữ liệu, checkpoint và báo cáo

### Đường dẫn đã chuyển

| Đường dẫn cũ | Đường dẫn hiện tại |
|---|---|
| `data_vi/*.jsonl`, `data_vi/split_lock.json` | `data/vi/benchmarks/` |
| `data_vi/spelling_model/`, `data_vi/grammar_model/` | `data/vi/training/` |
| `data_vi/spelling_tags*/`, `data_vi/generated/` | `data/vi/generated/` |
| `data_vi/raw/`, `data_vi/fixtures/`, `data_vi/snapshots/` | Các thư mục tương ứng dưới `data/vi/`. Khóa và danh sách nguồn tuần 1 nằm trong `snapshots/`. |
| `data_english_tham khảo/wi+locness/` | `data/en/raw/wi+locness/` |
| `data_english_tham khảo/audit/` | `reports/en/bea19_audit/`. Mã audit chạy bằng `python -m scripts.en.audit_bea19`. |
| `data/processed/en/` | `data/en/processed/` cho dữ liệu và đáp án. `reports/en/baseline/` cho đầu ra TUNE lưu trước đây. |
| `local/kaggle/exports/results/runs/vi/gector_*/`, `runs/en/checkpoints/`, `artifacts/models/` | `checkpoints/vi/` và `checkpoints/en/`. Các ZIP Kaggle gốc vẫn ở `local/kaggle/`. |
| `runs/vi/demo_handoff/`, `vi/WEEK1.md` | `artifacts/vi/demo_handoff/`, `docs/vi/week1.md` |

Những lệnh phụ đã chuyển dùng tên module như `scripts.vi.verify_week1_data`, `scripts.vi.download_week1_assets` và `scripts.en.tune_threshold`. Các điểm vào chính chạy qua `scripts.build_paragraphs`, `scripts.run_experiment` và `vi.finetune.train_gector`.

Manifest và ZIP lịch sử giữ đường dẫn tại thời điểm chạy. Khi tái lập GECToR theo khóa cũ, dùng source snapshot đi kèm lượt Kaggle và truyền đường dẫn mới qua CLI. Giữ `selection_lock.json`, tokenizer và các thư mục `keep_*` cùng nhau trong `checkpoints/vi/gector_followup/`.


## Quy ước bắt buộc

1. Trọng số (`w₁, w₂, λ`), ngưỡng (`τ`, guardrail), seed chỉ nằm trong `manifest.json`, không hard-code trong `common/` (plan I.9).
2. Đổi schema JSONL phải sửa Phần I của `plan_v2.md` trước, rồi review chéo (plan I.3).
3. File skeleton để trống: mỗi người code đúng file được phân; không đụng file của nhánh khác nếu không có review chéo.
4. Kết quả chạy đặt ở `runs/<lang>/`; checkpoint và tệp dữ liệu lớn không commit, chỉ ghi đường dẫn vào manifest.
