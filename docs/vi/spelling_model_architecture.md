# spelling_model_architecture.md — Kiến trúc model chính tả GECToR-PhoBERT

Chốt hợp đồng cho trainer ngày 2026-12-02, sau khi kiểm tra converter và các file đã xuất. Đối chiếu các mục V.2, V.4.6, I.5 và I.8 của [kế hoạch chung](../../plan_v2.md). Cặp câu gốc và checksum được mô tả trong [README của tập chính tả](../../data/vi/training/spelling_model/README.md).

## Chạy GECToR qua CLI

Chạy các lệnh từ gốc repo. Bước chuẩn bị chỉ cần môi trường CPU trong `requirements-week1.txt`. Bước huấn luyện và đánh giá dùng `requirements-week1-ml.txt` và cần trọng số PhoBERT. Dùng `--model` để trỏ tới bản model đã tải trên máy.

```sh
python -X utf8 -m vi.finetune.prepare_dataset --out-dir runs/vi/gector_data
python -X utf8 -m vi.finetune.train_gector --tags-dir runs/vi/gector_data/spelling_tags --spelling-dir runs/vi/gector_data/spelling_model --out-dir runs/vi/gector_smoke --device cpu --max-steps 10 --micro-batch 2 --grad-accum 1 --dev-limit 24
```

`prepare_dataset` xuất ba split, nhãn theo vòng, vocab, báo cáo độ phủ và `dataset_manifest.json` có SHA-256. Mỗi lần chuẩn bị dùng một thư mục đích mới. Khi thử tách dấu câu, thêm `--punct-mode split` và dùng bộ tag cùng vocab của lần xuất đó.

Để chạy đối chứng trọng số KEEP và hiệu chỉnh trên SELECT, dùng pipeline thí nghiệm với thiết bị CUDA.

```sh
python -X utf8 -m vi.evaluation.gector_experiment tune --tags-dir runs/vi/gector_data/spelling_tags --spelling-dir runs/vi/gector_data/spelling_model --experiment-dir runs/vi/gector_tune --device cuda
```

Khi đánh giá checkpoint đã có, dùng `vi.evaluation.calibrate_gector` với các đường dẫn dataset tương ứng. Bản đã chọn `keep_0p5` nằm trong `checkpoints/vi/gector_followup/` cùng tokenizer và `selection_lock.json`. Tham số được liệt kê qua `--help` của mỗi module. Theo dõi checkpoint trên dev, dùng SELECT để chọn ngưỡng và giữ FINAL cho cấu hình đã khóa.

### Chuẩn bị dữ liệu đối chứng nhiễu VSEC

```sh
python -X utf8 -m vi.data.vsec_style_noise --output runs/vi/vsecstyle_noise/extra_train.jsonl
python -X utf8 -m vi.finetune.prepare_dataset --extra-train runs/vi/vsecstyle_noise/extra_train.jsonl --out-dir runs/vi/gector_vsecstyle_data
```

`--extra-train` ghép các cặp bổ sung vào bản sao train rồi xuất lại nhãn và vocab. Dev và SELECT được sao chép nguyên byte. Truyền tag và cặp câu của hai bản chuẩn bị, cùng `bmd1905_select.json` từ lượt `tune`, vào `vi.evaluation.gector_seed_experiment` để chạy đối chứng cùng seed.

---

## 0. Số liệu bản xuất đã kiểm tra

| Đại lượng | Giá trị | Hệ quả |
|---|---|---|
| Train / dev / select | 15.905 / 1.040 / 1.393 cặp câu gốc | Chỉ train cập nhật trọng số. Dev theo dõi checkpoint. Select dành cho hiệu chỉnh và go/no-go |
| Số mẫu theo vòng, `keep` | **18.020 / 1.128 / 1.404** | Train dùng **18.015 mẫu** sau khi loại 5 vòng của một câu `converged=false` |
| Tag train đã xuất, `keep` | **24.192 REPLACE / 162 DELETE / 2.427 APPEND** | Đếm tag qua tất cả các vòng. KEEP chiếm khoảng 92,8% vị trí |
| Vocab `keep` / `split` | 2.893 / 2.262 token đích, tương ứng **5.788 / 4.526 nhãn** | Kích thước đầu tag lấy từ file vocab của lượt chạy |
| Độ phủ token phải sinh, `keep` | **93,10% dev / 90,83% select** | Đếm REPLACE và APPEND qua mọi vòng. Đây là độ phủ vocab, tách khỏi edit-F₁ |
| Độ phủ token phải sinh, `split` | **95,04% dev / 92,72% select** | Số liệu converter, dùng để cân nhắc thử nghiệm dấu câu |
| Giới hạn encoder ban đầu | **128 subword**, kể cả special token | Đo tỷ lệ bị cắt với tokenizer PhoBERT trong smoke test |

Converter ghi `coverage_report.md` cùng bộ tag của mỗi chế độ dấu câu.

---

## 1. Vị trí trong hệ thống (plan I.2/I.5)

```
đoạn gốc ──► [1] tách câu ──► từng câu
                                   │
              ┌────────────────────┼─────────────────────┐
              ▼                    ▼                     ▼
       bmd1905 zero-shot     LoRA ngữ pháp        ★ GECToR-PhoBERT ★
       (bề mặt, gen_src 1)   (gen_src 2)          (chính tả, gen_src 3)
              └────────────────────┼─────────────────────┘
                                   ▼
                    [2] pool candidates.jsonl (kèm logp_tok, pll_tok)
                                   ▼
                    [3] tầng chọn DP cấp đoạn (w₁·z(logp) + w₂·z(pll))
                                   ▼
                              đoạn đã sửa
```

GECToR là **nguồn độc lập thật sự** (khác nền với bmd/LoRA — hai nguồn đó cùng BARTpho-syllable); giá trị pool của nó đo theo I.5.2 trên select.

## 2. Luồng chuẩn bị dữ liệu (local CPU — việc #1)

```
data/vi/training/spelling_model/{train,dev,select}.jsonl
        │
        ▼
vi/data/gector_tags.py  (converter)
  1. tách câu thành âm tiết: text.split() / target.split()
  2. word-diff (difflib.SequenceMatcher, autojunk=False)
  3. gán một tag mỗi vị trí, áp tag rồi diff tiếp (tối đa 5 vòng)
  4. đánh dấu converged khi chuỗi vòng dựng lại đúng token của target
        │
        ├──► data/vi/generated/spelling_tags/{train,dev,select}.jsonl
        ├──► data/vi/generated/spelling_tags/tag_vocab.json
        └──► data/vi/generated/spelling_tags/coverage_report.md
```

Từ gốc repo chạy `python -X utf8 -m vi.data.gector_tags`. Khi thử `--punct-mode split`, dùng `--out-dir data/vi/generated/spelling_tags_split` để ghép đúng dữ liệu với vocab của chế độ đó.

Trainer nhận `spelling_tags/{train,dev}.jsonl`, `spelling_tags/tag_vocab.json` và `spelling_model/{train,dev}.jsonl` qua tham số đường dẫn. Dùng `python -X utf8 -m vi.finetune.prepare_dataset --out-dir runs/vi/gector_data` để chuẩn bị thư mục dữ liệu và manifest. Cặp gốc train dùng để lọc trùng câu đích Wiki, cặp gốc dev dùng để chấm theo câu.

- Mỗi dòng là một vòng với `sample_id`, `para_id`, `sent_idx`, `source`, `template`, `round` (từ 0), `n_rounds`, `tokens`, `labels`, `n_ops`, `converged`, `is_final`. Khóa câu là `(para_id, sent_idx)`. Sau mỗi vòng, áp nhãn lên `tokens` sẽ ra `tokens` của vòng kế tiếp. `is_final` đánh dấu vòng gold cuối của câu hội tụ.
- Dataset train dùng tất cả vòng của các câu `converged=true`. Bản xuất giữ các vòng của `vilexnorm_train_07737#0` để chẩn đoán. Bỏ toàn bộ 5 mẫu của câu lệch nội dung này khỏi batch train. ID nhãn theo đúng thứ tự mảng `labels` trong `tag_vocab.json` (`KEEP=0`, `DELETE=1`). Vocab của bản xuất được xây từ train trước khi Dataset lọc cặp này.
- `dev.jsonl` dạng tag dùng cho loss theo vòng. Để chấm đầu ra của model, lấy cặp câu gốc và `noise_slots` từ `spelling_model/dev.jsonl`, chạy từ câu gốc một lần trên mỗi khóa câu. Chỉ dùng `select` trong quy trình hiệu chỉnh và go/no-go sau khi chốt checkpoint.
- Wiki dev có **136/155 cặp nhiễu** và **6/49 câu sạch** trùng câu đích với Wiki train khi chuẩn hóa bằng `" ".join(target.split())`. Dùng cùng bộ lọc này cho loss dev và đánh giá mức câu. Dev còn **898 câu** gồm 465 VSEC, 371 ViLexNorm, 19 Wiki nhiễu và 43 Wiki sạch. Khi dựng lại split, nhóm các biến thể theo câu sạch trước khi chia.
- Converter đối chiếu vị trí nguồn của word-diff với span `noise_slots` VSEC. Bản `keep` có 10/2.813 câu căn chỉnh mơ hồ vì token lặp. Phép kiểm hỗ trợ chẩn đoán cách căn, còn scorer dùng span gold gốc. Train theo gold chính và chấp nhận `gold_alts` khi chấm.

## 3. Thiết kế nhãn (label space)

| Nhãn | Nghĩa | Số lượng | Ghi chú |
|---|---|---|---|
| `KEEP` | giữ nguyên âm tiết | 1 | áp khi giữ |
| `DELETE` | xóa token tại vị trí này | 1 | gồm các slot `syllable_delete` của VSEC |
| `REPLACE_{s}` | thay bằng token `s` | 2.893 (`keep`) | Tag chính |
| `APPEND_{s}` | chèn `s` vào **sau** token này | 2.893 (`keep`) | Dùng cho cả ca tách token dính và mở rộng teencode |

Quy ước gán:
- Với **thay nhiều token** `X → [a, b]`, vòng đầu dùng `REPLACE_a` và vòng sau dùng `APPEND_b` trên trạng thái đã có `a`.
- Với **chuỗi chèn nhiều token**, mỗi vòng chèn một token trên mỗi vị trí rồi diff tiếp để xác định vị trí neo mới.
- Tagset v1 gồm bốn loại trong bảng. Converter báo lỗi cho câu nguồn rỗng hoặc phép chèn thuần ở đầu câu. Inference giữ nguyên câu rỗng và bỏ qua bước gọi encoder cho ca đó.

## 4. Kiến trúc model — 2 đầu như GECToR gốc (Omelianchuk 2020)

```
 tokens (âm tiết)            max_len = 128 subword
      │
      ▼
 PhoBERT tokenizer (vinai/phobert-base)  ── subword → ids
      │
      ▼
 ┌─────────────────────────────────────────────┐
 │ PhoBERT-base (full fine-tune, fp16 trên T4)   │
 │ 12 layers · hidden 768 — encoder dùng chung  │
 └─────────────────────────────────────────────┘
      │  lấy hidden state tại SUBWORD ĐẦU của mỗi âm tiết
      │  (qua dropout p = 0.1–0.3, chọn trên dev)
      ├───────────────────────────────┐
      ▼                               ▼
 ┌── ĐẦU 1 · PHÁT HIỆN ───┐    ┌── ĐẦU 2 · SỬA ──────┐
 │ Linear 768 → 2         │    │ Linear 768 → |tags| │
 │ "âm tiết có lỗi?" (nhị │    │ KEEP / DELETE /     │
 │  phân, binary detect)  │    │ REPLACE_x / APPEND_x│
 └───────────┬────────────┘    └──────────┬──────────┘
             ▼                            ▼
   CE có class weight           CE có class weight
   loss = CE_detect + CE_label — chỉ tính tại subword đầu âm tiết
```

- **Đầu 1 (detect)** — nhị phân, mỗi âm tiết: có lỗi hay không. Cho ra (a) **cờ phát hiện đúng chỗ** — đúng nghĩa "rà soát" của đề bài (plan I.1.2: phát hiện và sửa báo cáo riêng); (b) xác suất làm **cổng tin cậy** khi suy luận (mục 7).
- **Đầu 2 (labeling)** — chọn tag sửa; KEEP cũng là một lớp (model tự học "không có gì để sửa" nhờ 1.943 cặp clean identity).
- **Căn subword** bằng cách giữ một chỉ số subword đầu cho mỗi token nhãn. Dành chỗ cho `<s>` và `</s>` trong 128 subword, cắt ở biên token và đếm mọi câu bị cắt. Khi suy luận, giữ nguyên phần đuôi ngoài vùng encoder trong vòng đó.
- **Chỉ tính hai loss ở subword đầu**. Special token, subword tiếp theo và padding nhận `ignore_index=-100`. Nhãn detect là 1 khi gold tag khác `KEEP`. Dev có tag ngoài vocab thì bỏ vị trí đó khỏi loss đầu tag, giữ gold detect và vẫn chấm lỗi trên đầu ra mức câu. Bỏ qua loss của đầu không có vị trí hợp lệ trong batch.
- **Cấu hình class weight riêng** cho lớp lỗi của detect và `KEEP` của đầu tag. Dùng trọng số 1 trong smoke test. Chọn trọng số theo edit-F₁ và tỷ lệ sửa oan trên dev.
- **Phiên bản đầu full fine-tune PhoBERT**. LoRA dùng ở track ngữ pháp. T4 16GB cần xác nhận batch thực tế trong smoke test.

## 5. Token hóa cho lượt đầu và thử nghiệm segmentation

**Lượt đầu dùng âm tiết thô với `punct_mode=keep`**. Giữ đúng token xuất từ converter và khóa cấu hình vào manifest. `punct_mode=split` là thử nghiệm tách dấu câu riêng, cần kiểm lại khả năng dựng văn bản và offset khi suy luận.

PhoBERT pretrain trên văn bản **đã tách từ** bằng VnCoreNLP. Dữ liệu hiện dùng nhãn theo âm tiết.

| Đường | Converter | Rủi ro |
|---|---|---|
| **A. âm tiết thô** (không segment) | token = âm tiết | lệch distribution pretrain một chút, nhưng pipeline suy luận đơn giản (không phụ thuộc VnCoreNLP lúc demo) |
| **B. có VnCoreNLP** | Encoder nhận từ đã ghép như `thủ_đô`, nhãn giữ theo âm tiết | Khớp pretrain hơn, cần chiếu về âm tiết và thêm phụ thuộc runtime |

Sau khi lượt A chạy được, có thể thử B khi đã kiểm thử phép chiếu từ đơn vị encoder về từng vị trí nhãn. So edit-F₁ trên cùng nhóm dev, cùng lịch train và cùng số bước mở encoder. Chỉ đổi mặc định nếu B tăng ít nhất 2 điểm edit-F₁.

## 6. Train GECToR trên GPU CUDA

| Tham số | Giá trị khởi tạo | Chọn ở đâu |
|---|---|---|
| batch hiệu dụng × seq | 32 × 128, fp16 trên T4 | giảm microbatch, tích lũy gradient nếu cần |
| cold steps | 5 bước trong smoke test, 1 epoch ở lượt train đầy đủ, `cold_lr=1e-3` | bắt buộc smoke test đi qua bước mở encoder |
| LR encoder / head (sau cold step) | 2e-5 / 1e-4 (họ dùng 1e-5 / cold_lr 1e-3) | dev |
| warmup + decay | 100–500 step, linear | dev |
| epoch | 3–5, early stop theo dev edit-F₁ + sửa oan clean | dev |
| class weight | 1 cho smoke test, tinh chỉnh khi có dev | dev |

Ghi chú từ gector gốc (docs/training_parameters.md): *"train càng lâu recall càng cao nhưng trả bằng precision"* — early stop của ta phải nhìn **cả hai** (edit-F₁ + sửa oan clean), không chỉ F₁.

**Smoke test trên T4** chạy 50–100 bước với PhoBERT-base đã pin revision. Kiểm tra căn token/subword, loss hữu hạn ở cả hai đầu, encoder chỉ cập nhật sau khi mở, lưu và nạp lại checkpoint, rồi chạy dự đoán trên một nhóm câu dev. Ghi microbatch, tỷ lệ cắt, peak VRAM và cấu hình vào log. Checkpoint lưu kèm vocab, tokenizer, revision, seed và cấu hình cần để nạp lại.

**Theo dõi mỗi epoch trên dev đã lọc** và tách theo nguồn. Báo cáo P/R/F₁ phát hiện theo vị trí, edit P/R/F₁ của đầu ra được áp tag (đúng span và nội dung sửa), exact match mức câu và tỷ lệ câu sạch bị sửa trên 43 câu Wiki sạch. Chọn checkpoint theo micro edit-F₁ trên 465 câu VSEC dev. Khi bằng điểm, ưu tiên checkpoint sửa ít câu sạch hơn. Giữ cấu hình suy luận dev cố định trong quá trình chọn checkpoint.

## 7. Suy luận — iterative refinement

Mỗi vòng lấy tag có xác suất cao nhất tại mỗi token, áp các tag đủ điều kiện rồi chạy lại encoder trên trạng thái mới. Dừng khi hết tag đủ ngưỡng, câu lặp lại hoặc đã chạy 5 vòng. Nếu phép sửa đưa câu về trạng thái đã gặp, trả trạng thái trước phép sửa đó. Với câu không đổi, trả nguyên câu gốc. Với câu đã sửa ở chế độ `keep`, ghép token rồi chuẩn hóa theo I.4.3.

- **Áp tag khác `KEEP`** khi `p_detect ≥ τ_d` và `p_tag ≥ τ_t`. Có thể đặt ngưỡng tag cao hơn cho `DELETE`. Chọn ngưỡng trên `select` sau khi khóa checkpoint. Dev dùng cấu hình cố định ở mục 6.
- **Cờ phát hiện** lấy xác suất từ vòng đầu và ánh xạ về offset ký tự của câu gốc. Thực hiện đo phát hiện riêng với chấm sửa đúng theo slot.

## 8. Đánh giá — 3 tầng, mỗi tầng một dữ liệu

| Tầng | Dữ liệu | Khi nào | Chỉ số |
|---|---|---|---|
| Trong train | dev đã lọc (898 câu) | mỗi epoch | edit P/R/F₁ theo nguồn, phát hiện và tỷ lệ câu sạch bị sửa |
| Hiệu chỉnh và go/no-go | select (1.393 câu VSEC) | sau khi khóa checkpoint | Chọn ngưỡng rồi so edit-F₁ với bmd1905 zero-shot bằng cùng scorer. Ghi rõ đây là điểm TUNE sau hiệu chỉnh |
| FINAL | `vsec_final.jsonl` (4.670, đã khóa) | **đúng 1 lần**, chung bảng 3 nguồn | slot-level I.8 + nhãn in-domain (GECToR) vs zero-shot (bmd/nrl) + tách seen/unseen theo train thật |

Đo ở mức câu bắt đầu từ câu gốc (`round=0`) và lấy dự đoán cuối của model cho mỗi khóa `(para_id, sent_idx)`. Scorer VSEC đếm đúng khi khớp vị trí và nội dung của một gold hợp lệ, kể cả gold rỗng. Thay đổi ngoài chú thích là false positive theo I.8. ViLexNorm FINAL chấm riêng theo word-level P/R/F₁ và ghi in-domain supervised.

## 9. Tích hợp pool tầng chọn

Wrapper `vi/candidate_generators/gector_generator.py` xuất `candidates.jsonl` theo schema I.3:
- `gen_source = "gector_phobert_v1"`; GECToR sinh **1 ứng viên/câu** (greedy theo vòng) → `beam_rank = 0`;
- `logp_tok` của tagger sẽ được chốt cùng wrapper và bộ hiệu chỉnh nguồn theo I.5.5. Mỗi câu chỉ có một ứng viên GECToR nên dùng fallback thứ hạng hoặc thang hiệu chỉnh theo nguồn. Ghi công thức tính vào manifest của run pool.
- `pll_tok` do PhoBERT-MLM chấm — cùng nền với GECToR → cảnh báo tín hiệu đếm hai lần; ablation đổi LM PLL đã nằm ở plan V.5 tuần 3.
- **Cờ phát hiện**: xác suất đầu detect theo từng âm tiết xuất kèm ứng viên → tầng chọn/cờ liên câu gắn `{type, span, evidence}` theo schema I.3 (đề bài tách phát hiện — sửa; plan I.1.2).

## 10. Repo layout — file sẽ code (thứ tự)

| Thứ tự | File (hiện trạng) | Việc |
|---|---|---|
| 1 | `vi/data/gector_tags.py`, `tests/test_vi_data.py`, `tests/test_gector_tags.py` | Đã có converter và test. Hai bản xuất dùng cùng cấu trúc mỗi vòng một mẫu |
| 2 | `vi/finetune/train_gector.py` | **Bắt đầu tại đây**. Dataset và collator theo mục 2, model hai đầu theo mục 4, smoke test T4 theo mục 6 |
| 3 | `vi/evaluation/slot_metrics.py`, `vi/candidate_generators/bmd1905_generator.py` | Chấm VSEC từ câu gốc và tạo baseline, dùng chung scorer trước go/no-go |
| 4 | `vi/candidate_generators/gector_generator.py` | Nạp checkpoint, chạy iterative refinement và xuất candidates.jsonl |
| 5 | `vi/finetune/run_segmentation_check.py` | Thử A/B khi model v1 đã chạy ổn và có phép chiếu nhãn cho B |

Không dùng repo `grammarly/gector` gốc: allennlp cũ khó cài, English-centric (ERRANT, MERGE, CASE); task này đơn giản hơn (97% REPLACE, 0MERGE) — compact ~300 dòng, đúng timebox 1 ngày.

## 11. Go/no-go & timebox (plan V.4.5/V.4.6)

- **Timebox setup 1 ngày** theo plan V.4.6. Nếu quá thời hạn thì bỏ track và ghi ngoại lệ I.5.2.
- **Go** khi train hội tụ, edit-F₁ trên `select` đạt ít nhất baseline bmd1905 và GECToR sửa oan không nhiều câu hơn baseline trên cùng 43 câu Wiki sạch dev. Ghi cả tử số và mẫu số vì tập sạch nhỏ. Smoke test cung cấp số bước/giây và peak VRAM để ước tính lượt train đầy đủ.

## 12. Bảng quyết định

| Quyết định | Trạng thái |
|---|---|
| Paradigm tagger (KEEP/REPLACE/DELETE/APPEND), iterative refinement ≤ 5 vòng | **chốt** |
| Vocab theo đúng thứ tự file `tag_vocab.json` | **chốt** (v1 `keep` có 5.788 lớp) |
| Dùng các vòng có `converged=true` và lọc Wiki dev trùng câu đích | **chốt** |
| APPEND của mọi vòng có trong dữ liệu train | **chốt** |
| **2 đầu như GECToR gốc: detect (nhị phân) + labeling (tag)** | **chốt** |
| Bỏ tag tiếng Anh (MERGE/CASE/SPLIT/HYPHEN) | **chốt** |
| max_len 128, batch hiệu dụng 32, fp16 trên T4, 3–5 epoch | **chốt** khởi tạo, microbatch kiểm bằng smoke test |
| Cold step với `lr=1e-3` | **chốt** 5 bước khi smoke, 1 epoch ở lượt đầy đủ |
| Token hóa A (âm tiết thô) + `punct_mode=keep` | **chốt** cho v1. VnCoreNLP và tách dấu câu là thử nghiệm sau |
| LR joint 2e-5/1e-4, dropout, class weight | **mở** — núm đo trên dev |
| τ_d, τ_t + bias theo tag (DELETE cao hơn) | **mở** — chọn trên select SAU khi có checkpoint |
| Ensemble 2 seed | chỉ P2, dư quota thì làm |

## 13. Tham chiếu `grammarly/gector` — giữ / điều chỉnh / bỏ (2026-12-01, đọc từ repo gốc)

**Giữ nguyên** (chuyển thẳng vào bản compact):
| Thứ gốc | Vì giữ |
|---|---|
| 2 đầu: token classification + error detection (`BertTokenClassificationModel`) | đã chốt ở mục 4 |
| `cold_steps_count` (train head trước, encoder đóng băng, `cold_lr` 1e-3) | ổn định hội tụ khi head mới khởi tạo |
| Iterative refinement, `iteration_count` 5 | như mục 7 |
| Điều chỉnh độ tin cậy khi suy luận | Bản PhoBERT dùng hai ngưỡng theo token và hỗ trợ ngưỡng DELETE riêng |
| Output vocab đóng, `tag_strategy: keep_one` và label smoothing 0 | Bản PhoBERT xuất từng trạng thái gold theo vòng và đo độ phủ token phải sinh |
| Early stop + nhận định *"train lâu → recall tăng, precision giảm"* | quy tắc dừng của ta (mục 6) |

**Điều chỉnh cho tiếng Việt / dữ liệu mình**:
| Thứ gốc | Thành gì |
|---|---|
| `utils/preprocess_data.py` (aligner tiếng Anh, ERRANT) | converter word-diff theo **âm tiết** (mục 2) — slot VSEC là âm tiết |
| Label vocab `data/output_vocabulary` | KEEP/DELETE/REPLACE_s/APPEND_s, lấy thứ tự từ `tag_vocab.json` |
| Word-level + spacy detokenizer | **âm tiết** whitespace + join space đơn + I.4.3 |
| `max_len` 50 (từ tiếng Anh) | 128 subword, đo tỷ lệ câu bị cắt bằng tokenizer thật |
| Bổ sung câu sạch ở stage cuối | Bản PhoBERT trộn 1.943 câu sạch ngay trong train và theo dõi sửa oan trên Wiki dev đã lọc |
| Train 3 stage (PIE 9m → Lang-8/NUCLE/FCE/W&I → W&I+LOCNESS) | Bản PhoBERT fine-tune một lượt với pha đóng băng rồi mở encoder |
| lr 1e-5 / cold_lr 1e-3, batch 64, 98/2 train/dev | 2e-5 / 1e-4 sau cold step, batch 32, 60/10/30 (select là kỷ luật riêng của ta) |

**Bỏ hẳn**: AllenNLP + Python 3.7 + `requirements.txt` cũ (lý do viết compact transformers thuần); `special_tokens_fix` (bug RoBERTa token kép — PhoBERT không dính, test alignment bù); ERRANT/M² scorer (ta chấm slot-level I.8); `is_ensemble`; các tag tiếng Anh.

## 14. Đối chứng trọng số KEEP

Hai lượt bắt đầu từ cùng PhoBERT-base, seed 42, tối đa 10 epoch với microbatch 16 và tích lũy 2. Lượt đối chứng dùng KEEP 1,0, lượt thử dùng KEEP 0,5. Khi đã mở encoder, dừng sau 3 epoch liên tiếp mà micro edit-F₁ VSEC dev và tiêu chí phụ Wiki sạch không cải thiện. Mỗi lượt giữ checkpoint tốt nhất theo cùng quy tắc ở mục 6.

```powershell
python -X utf8 -m vi.evaluation.gector_experiment tune --experiment-dir runs/vi/gector_followup --device cuda
```

`tune` chạy hai lượt, đo trước và sau mask các tag chưa có mẫu train, rồi đo bmd1905 zero-shot trên cùng 1.393 câu SELECT bằng `VsecScorer`. Hai model dùng token hóa `keep` khi chấm. Thay đổi viết hoa và dấu câu được tính theo cùng quy tắc edit của scorer. Cấu hình `non_keep` với detect 0,2 và tag 0,05 luôn được thử tối đa 5 vòng, cả khi bật và tắt mask. Các báo cáo calibration ghi rõ top-5 thô và top-5 sau mask.

Chọn checkpoint bằng dev trước. Điều kiện khóa là top-5 non-KEEP **thô** đạt ít nhất 60% trên các slot một token hoặc xóa có tag vàng trong vocab, F₁ SELECT của decoder đạt ít nhất bmd1905, và số câu Wiki sạch bị sửa trên cùng 43 câu dev không vượt baseline. `experiment_report.json` ghi quyết định và kết quả hai lượt. Khi đạt, `selection_lock.json` lưu checkpoint, decoder, điểm TUNE, revision baseline và checksum.

Chỉ chạy FINAL khi đã có `selection_lock.json`, bằng đúng mã nguồn, dữ liệu và môi trường của lượt TUNE. Lệnh dưới đây dùng vị trí của bản `gector_followup` đã bàn giao. Với một lượt TUNE mới, trỏ `--experiment-dir` vào thư mục của lượt đó. Nếu chạy từ thư mục nguồn phục hồi của Kaggle, dùng đường dẫn tuyệt đối đến checkpoint, dữ liệu và kết quả trong workspace. [Đối chiếu mã nguồn khóa cũ](../next_step.md#3-ghép-pipeline-đoạn-và-đánh-giá)

```powershell
python -X utf8 -m vi.evaluation.gector_experiment final --experiment-dir checkpoints/vi/gector_followup --tags-dir data/vi/generated/spelling_tags --spelling-dir data/vi/training/spelling_model --final-data data/vi/benchmarks/vsec_final.jsonl --final-output runs/vi/vsec_final_metrics.json --device cuda
```

Lệnh này chấm GECToR và bmd1905 trong cùng lượt FINAL, gồm recall theo cặp sai→đúng đã gặp hoặc chưa gặp trong dữ liệu train thực tế. Giữ cùng đường dẫn kết quả và file `vsec_final_metrics.started.json` qua các lần chạy hoặc chuyển notebook. Dấu bắt đầu độc quyền bảo vệ lượt FINAL trên đường dẫn đó. Bảng ba nguồn của dự án cần thêm checkpoint LoRA trước khi chạy đánh giá chính thức chung.
