# Quyết định Go / No-Go cho LoRA Ngữ pháp (Tuần 2 — Nhánh Tiếng Việt)

> **KẾT LUẬN CUỐI CÙNG: DỪNG (NO-GO).**  
> Không giữ adapter LoRA ngữ pháp này và **không** tích hợp vào pool ứng viên (`vi/candidate_generators/bartpho_generator.py` chưa được tạo).  
> Dù LoRA học rất mạnh trên phân phối tổng hợp `wiki_grammar_tune` (`exact_gold` `0/966 → 797/966 = 82,51%`, `edit_F1` `0,0014 → 0,8853`), kết quả trên lỗi thật `vgec_probe_decision` **trượt toàn bộ 3 cổng định lượng** đã khóa trước: mức tăng sửa đúng quá thấp (`+3/128` câu / `+2` edit TP), Precision trên lỗi thật chỉ đạt **`0,2778`** (sàn yêu cầu `≥ 0,50`), và tỷ lệ sửa oan câu sạch `VGEC label 0` tăng từ `3/100` lên **`6/100` (`6,00%`)** (vượt trần `≤ 5,0%` và `Δ ≤ +2,0 điểm %`), kèm các ca xóa từ mang nghĩa thực trên câu đúng khi audit thủ công.

---

## 1. Đối chiếu trực tiếp với bộ tiêu chí Go / No-Go đã khóa trước

*(Bộ tiêu chí kỹ thuật đề xuất trước khi chạy đánh giá; giữ nguyên ngưỡng gốc để đối chiếu khách quan).*

| Tiêu chí | Tập đo | Ngưỡng yêu cầu để **GO** | Kết quả Kaggle T4 (`Zero-shot` → `Zero-shot + LoRA`) | Đạt / Trượt |
|---|---|---|---|---|
| **1. Tín hiệu chính — Sửa đúng lỗi thật (VGEC)** | `data_vi/vgec_probe_decision.jsonl` (`128` câu lỗi: nhãn `1, 2, 3, 4`) | Tăng so với zero-shot ít nhất **+4 câu** khớp reference (`Δ recall ≥ +3,1 điểm %`) **VÀ** không tụt rõ rệt trên nhãn có `n ≥ 15`. | `exact_gold`: **`0/128 → 3/128`** (`+3 câu = +2,34 điểm %`)<br>`edit_recall`: **`3/244 (1,23%) → 5/244 (2,05%)`** (`+0,82 điểm %`)<br>Nhãn 4 (`punctuation`, `n=18`): `edit_R` giảm `4,08% → 0,0%` (`tp: 2 → 0`). | **TRƯỢT** |
| **2. Sàn Precision tuyệt đối của LoRA** | `vgec_probe_decision` (`128` lỗi) & `wiki_grammar_tune` (Non-overlap) | Edit-level Precision **≥ 0,50** trên 128 lỗi VGEC **VÀ** **≥ 0,70** trên TUNE đã loại trùng. | VGEC (`128` lỗi): **`0,2778`** (`tp=5, fp=13`)<br>TUNE Non-overlap (`966` lỗi): **`0,8484`** (`tp=1007, fp=180`). | **TRƯỢT** *(học vẹt TUNE, trượt trên VGEC)* |
| **3. Sửa oan trên câu sạch (False Positive)** | `VGEC label 0` (`100` câu) & `wiki_clean` (`478` đoạn) | `Δ FP ≤ +2,0 điểm %` trên **cả hai** tập sạch **VÀ** FP tuyệt đối trên `VGEC label 0` **≤ 5,0%** (`≤ 5/100`). | `VGEC label 0`: **`3/100 (3,00%) → 6/100 (6,00%)`** (`Δ = +3,00 điểm %`, vượt cả hai ngưỡng)<br>`wiki_clean`: đoạn `217/478 (45,40%) → 160/478 (33,47%)` (`Δ = -11,93 điểm %`); câu `313/1726 (18,13%) → 219/1726 (12,69%)`. | **TRƯỢT** *(trượt trên `VGEC label 0`)* |
| **4. Kích thước mẫu & Wilson 95% CI** | `128` câu lỗi & `100` câu sạch VGEC | Báo cáo bắt buộc **số câu tuyệt đối** (`k/n`) và **Wilson 95% CI**. | Đã báo cáo đầy đủ ở Mục 5.2. | Đã tuân thủ |
| **5. Kiểm tra thủ công ca đổi** | Mẫu phân tầng `≥ 30` ca có thay đổi (`manual_audit_samples.jsonl`) | Không có lỗi phá nghĩa / phá cấu trúc hệ thống khi kiểm tra thủ công. | Xuất `57` mẫu (`30` FP câu sạch + `27` ca lỗi). Audit sơ bộ ghi nhận lỗi **xóa từ/số liệu làm hỏng nghĩa** trên câu đúng (`180°`, `Hồ thủy điện → Hồ điện`, `Bộ Thủy sản → Bộ sản`, `thỏa đáng → đáng`). | **KHÔNG AN TOÀN** |
| **6. Hold-out `G4 / G5`** | `wiki_grammar_holdout` (chỉ có trong `FINAL`) | **KHÔNG đánh giá ở bước này** (chỉ giữ nguyên cho tuần sau / `FINAL`). | Không chạm `FINAL` hay `vgec_probe_locked.jsonl`. | Đã tuân thủ |

---

## 2. Môi trường thực thi & Kiến trúc model nền

### 2.1. So sánh môi trường Kaggle T4 (train & eval chính thức) vs Local CPU (code, tests, audit)

| Thành phần | Kaggle T4 (Run `kaggle_r16` & `eval_full`) | Máy Local (CPU-only, chạy unit test & audit) |
|---|---|---|
| **Phần cứng / Precision** | CUDA GPU (`fp16=true` khi train, `fp32` beam=4 khi eval) | CPU (`cuda_available: False`, `fp32`) |
| **Python** | `3.13.16` | `3.13.12` |
| **`torch`** | `2.11.0+cu130` | `2.14.0+cpu` |
| **`transformers`** | `5.20.2` | `5.17.0` |
| **`peft`** | `0.21.2` | `0.22.0` |
| **`accelerate`** | `1.15.0` | `1.16.0` |
| **Ghi chú tương thích** | Phải `pip uninstall -y torchao` (gỡ `torchao 0.10.0`) do xung đột với `peft 0.21.2`; chi tiết lưu trong `manifest.json` / `eval_manifest.json`. | Chạy `smoke_train`, `smoke_eval` và bộ `pytest` ổn định không cần gỡ gói. |

### 2.2. Kiến trúc model nền & Cấu hình LoRA (`kaggle_r16`)
- **Model nền:** `bmd1905/vietnamese-correction-v2`, revision `a3d342348d39d87622aa58aabd07de38ade8c17b`
- **Kiến trúc:** `model_type="mbart"` (`MBartForConditionalGeneration`, `d_model=1024`, tokenizer `BartphoTokenizer`, `pad_token_id=1`)
- **Các leaf `nn.Linear`:** `['fc1', 'fc2', 'k_proj', 'lm_head', 'out_proj', 'q_proj', 'v_proj']`
- **Cấu hình LoRA Kaggle (`runs/vi/week2_lora/kaggle_r16/train_summary.json`):**
  - `target_modules`: `["q_proj", "v_proj"]`
  - `r=16`, `alpha=32`, `dropout=0.05`, `lr=2e-4`, `epochs=3`, `batch_size=16`, `grad_accum=1`, `max_source_len=160`, `max_target_len=160`, `seed=42`, `fp16=true`
  - **Tham số train:** `2.359.296 / 398.174.208` (`0,5925%`)

---

## 3. Audit trùng lặp 8-gram trên TUNE (`runs/vi/week2_lora/`)

Quét bằng `scripts/audit_week1_overlap.audit(..., ngram_size=8)` đọc trực tiếp từ `D:\hf_cache\hub` (`unchecked_sources = []`):
- Nguồn đối chiếu: `bmd1905/error-correction-vi/vi_processed.csv` (`359.993` dòng), `nrl-ai/vn-spell-correction-train/train.jsonl` (`459.478` dòng) và `val.jsonl` (`5.000` dòng).
- `data_vi/wiki_grammar_tune.jsonl` (**730** đoạn): gắn cờ **1/730** đoạn (`0,14%`, ID: `wiki_80_tune_0112_gram_seen`) → **729** đoạn đã loại trùng (`runs/vi/week2_lora/overlap_wiki_grammar_tune.json`).
- `wiki_clean` trong `data_vi/paragraphs_tune.jsonl` (**478** đoạn): gắn cờ **0/478** đoạn (`0,0%`) → **478** đoạn đã loại trùng (`runs/vi/week2_lora/overlap_wiki_clean_tune.json`).
- **Ghi chú chênh lệch với Tuần 1 (`260/589`):** Snapshot `data_vi/wiki_grammar_tune.jsonl` và `data_vi/paragraphs_tune.jsonl` trong `split_lock.json` đã được lọc sẵn ở bước build Tuần 1 (loại `974/2.422` đoạn), còn con số `260/589` (`89` khớp nguyên văn) ở `WEEK1.md` thuộc snapshot `week1_release` chưa lọc trước.

---

## 4. Tóm tắt quá trình Train LoRA Full trên Kaggle T4 (`kaggle_r16`)

Chạy trên `data_vi/wiki_grammar_finetune_train.jsonl` (**19.426** cặp, SHA-256 ghi trong `runs/vi/week2_lora/kaggle_r16/manifest.json`):
- **Số optimizer steps:** `3.645` (`3 epochs`, `batch_size=16`)
- **Loss huấn luyện:** bước 1 = `0,399007` → bước 3.645 = `0,000343` (trung bình `0,022232`) — hội tụ rất sâu về gần 0 trên tập khuôn tổng hợp.
- **Độ dài chuỗi & Cắt ngắn:** `max_observed_input_tokens=302`, `max_observed_target_tokens=301`; `truncated_inputs=65/19.426` (`0,33%`), `truncated_targets=63/19.426` (`0,32%`) với giới hạn train `160`.
- **Thời gian train:** `984,82s` (~16,4 phút trên T4).
- **Smoke-test CPU trước đó:** `6` steps trên `32` mẫu (`81,71s`, loss `0,539348 → 0,362389`) lưu tại `runs/vi/week2_lora/smoke_train/`.

---

## 5. Kết quả Đánh giá Full (`runs/vi/week2_lora/eval_full/comparison_report.json`)

Cấu hình suy luận đồng nhất cho cả `zero_shot` và `zero_shot_plus_lora`: `num_beams=4`, `max_new_tokens=128`, `batch_size=16`, `device=cuda`, chuẩn hóa `I.4.3`, `seed=42`. Tổng thời gian eval `866,70s`. Ghi nhận **0 fallback** quá dài (`too_long_fallback=0`) và **0 fallback** chuỗi rỗng (`empty_fallback=0`) trên tất cả 4 tập dữ liệu.

### 5.1. Bảng tổng hợp toàn cục (hiển thị cả All và Non-overlap)

| Tập dữ liệu | Mô hình | Toàn bộ (All) | Đã loại trùng 8-gram (Non-overlap) | Ghi chú |
|---|---|---|---|---|
| **`grammar_probe_20`** (`20` câu: `G1–G5`) | Zero-shot | `exact=0/20` (`0,0%`, CI `[0,0; 0,1611]`), `changed=0/20`, `edit_R=0/29 (0,0%)` | — | Chỉ chẩn đoán |
| **`grammar_probe_20`** (`20` câu: `G1–G5`) | Zero-shot + LoRA | `exact=3/20` (`15,0%`, CI `[0,0524; 0,3604]`), `changed=6/20`, `edit_P=6/9 (0,6667)`, `edit_R=6/29 (0,2069)`, `edit_F1=0,3158` | — | Chỉ trúng ở `G1` (`3/4`) |
| **`wiki_grammar_tune`** (câu lỗi) | Zero-shot | `n=967`, `exact=0/967` (`0,0%`, CI `[0,0; 0,0040]`), `changed=253/967`, `tp=1, fp=361, fn=1088`, `edit_P=0,0028`, `edit_R=0,0009`, `edit_F1=0,0014` | `n=966`, `exact=0/966` (`0,0%`, CI `[0,0; 0,0040]`), `tp=1, fp=360, fn=1087`, `edit_P=0,0028`, `edit_R=0,0009`, `edit_F1=0,0014` | `725/730` ghép lượt đầu, `5` fallback giữ nguyên câu sai |
| **`wiki_grammar_tune`** (câu lỗi) | Zero-shot + LoRA | `n=967`, `exact=798/967` (`82,52%`, CI `[0,8000; 0,8479]`), `changed=956/967`, `tp=1008, fp=180, fn=81`, `edit_P=0,8485`, `edit_R=0,9256`, `edit_F1=0,8854`, `repaired=918/967 (94,93%)` | `n=966`, `exact=797/966` (`82,51%`, CI `[0,7998; 0,8477]`), `tp=1007, fp=180, fn=81`, `edit_P=0,8484`, `edit_R=0,9256`, `edit_F1=0,8853`, `repaired=917/966 (94,93%)` | `729/730` ghép lượt đầu, `1` fallback mức đoạn |
| **`wiki_grammar_tune`** (câu sạch trong TUNE) | Zero-shot | `broken=314/1870` (`16,79%`, CI `[0,1517; 0,1855]`) | `broken=314/1863` (`16,85%`, CI `[0,1522; 0,1862]`) | Zero-shot sửa oan cao trên câu sạch |
| **`wiki_grammar_tune`** (câu sạch trong TUNE) | Zero-shot + LoRA | `broken=205/1870` (`10,96%`, CI `[0,0963; 0,1246]`) | `broken=205/1863` (`11,00%`, CI `[0,0966; 0,1251]`) | Giảm so với zero-shot nhưng vẫn >10% |
| **`vgec_probe_decision`** (`128` lỗi thật) | Zero-shot | `exact=0/128` (`0,0%`, CI `[0,0; 0,0291]`), `changed=15/128`, `tp=3, fp=18, fn=241`, `edit_P=0,1429`, `edit_R=0,0123`, `edit_F1=0,0226`, `repaired=2/128 (1,56%)` | — | Nguồn VGEC thật (không overlap corpus) |
| **`vgec_probe_decision`** (`128` lỗi thật) | Zero-shot + LoRA | `exact=3/128` (`2,34%`, CI `[0,0080; 0,0666]`), `changed=18/128`, `tp=5, fp=13, fn=239`, `edit_P=0,2778`, `edit_R=0,0205`, `edit_F1=0,0382`, `repaired=5/128 (3,91%)` | — | **TRƯỢT tiêu chí 1 & 2** |
| **`vgec_probe_decision`** (`label 0`, `100` câu sạch) | Zero-shot | `FP=3/100` (`3,00%`, CI `[0,0103; 0,0845]`) | — | Đạt trần ≤ 5% |
| **`vgec_probe_decision`** (`label 0`, `100` câu sạch) | Zero-shot + LoRA | `FP=6/100` (`6,00%`, CI `[0,0278; 0,1248]`) | — | **TRƯỢT tiêu chí 3** (`Δ=+3,00%`, `6,0% > 5,0%`) |
| **`wiki_clean`** (`478` đoạn / `1.726` câu) | Zero-shot | Đoạn: `217/478` (`45,40%`, CI `[0,4099; 0,4988]`)<br>Câu: `313/1726` (`18,13%`, CI `[0,1639; 0,2002]`) | Đoạn: `217/478` (`45,40%`)<br>Câu: `313/1726` (`18,13%`) | `0/478` đoạn bị cờ overlap |
| **`wiki_clean`** (`478` đoạn / `1.726` câu) | Zero-shot + LoRA | Đoạn: `160/478` (`33,47%`, CI `[0,2939; 0,3782]`)<br>Câu: `219/1726` (`12,69%`, CI `[0,1120; 0,1434]`) | Đoạn: `160/478` (`33,47%`)<br>Câu: `219/1726` (`12,69%`) | Giảm FP đoạn (`-11,93%`), nhưng vẫn sửa oan 1/3 số đoạn |
| **`G4 / G5` hold-out** (`wiki_grammar_holdout`) | — | **KHÔNG đánh giá ở Tuần 2 (chỉ có trong `FINAL`)** | **KHÔNG đánh giá ở Tuần 2 (chỉ có trong `FINAL`)** | Dành cho **FINAL (Tuần sau)** |

### 5.2. Chi tiết trên `vgec_probe_decision.jsonl` (228 câu — Tín hiệu quyết định GO/NO-GO)

| Nhãn VGEC | `n` | Mô hình | Changed | Exact Gold (`k/n`, rate, 95% Wilson CI) | TP / FP / FN | Edit P / R / F1 | Repaired Span |
|---|---|---|---|---|---|---|---|
| **`0` — clean** | `100` | Zero-shot | `3/100` (`3,00%`) | *(câu sạch, CI `[0,0103; 0,0845]`)* | — | — | — |
| **`0` — clean** | `100` | Zero-shot + LoRA | `6/100` (`6,00%`) | *(câu sạch, CI `[0,0278; 0,1248]`)* | — | — | — |
| **`1` — redundant_function_word** | `77` | Zero-shot | `6/77` | `0/77` (`0,0%`, `[0,0; 0,0475]`) | `1 / 5 / 132` | `0,1667 / 0,0075 / 0,0144` | `1/77` (`1,30%`) |
| **`1` — redundant_function_word** | `77` | Zero-shot + LoRA | `12/77` | `3/77` (`3,90%`, `[0,0133; 0,1084]`) | `4 / 8 / 129` | `0,3333 / 0,0301 / 0,0552` | `4/77` (`5,19%`) |
| **`2` — sentence_structure** | `17` | Zero-shot | `3/17` | `0/17` (`0,0%`, `[0,0; 0,1843]`) | `0 / 4 / 41` | `0,0 / 0,0 / N/A` | `0/17` (`0,0%`) |
| **`2` — sentence_structure** | `17` | Zero-shot + LoRA | `3/17` | `0/17` (`0,0%`, `[0,0; 0,1843]`) | `1 / 2 / 40` | `0,3333 / 0,0244 / 0,0455` | `1/17` (`5,88%`) |
| **`3` — dangling_subject** | `16` | Zero-shot | `2/16` | `0/16` (`0,0%`, `[0,0; 0,1936]`) | `0 / 2 / 21` | `0,0 / 0,0 / N/A` | `0/16` (`0,0%`) |
| **`3` — dangling_subject** | `16` | Zero-shot + LoRA | `0/16` | `0/16` (`0,0%`, `[0,0; 0,1936]`) | `0 / 0 / 21` | `N/A / 0,0 / N/A` | `0/16` (`0,0%`) |
| **`4` — punctuation** | `18` | Zero-shot | `4/18` | `0/18` (`0,0%`, `[0,0; 0,1759]`) | `2 / 7 / 47` | `0,2222 / 0,0408 / 0,0690` | `1/18` (`5,56%`) |
| **`4` — punctuation** | `18` | Zero-shot + LoRA | `3/18` | `0/18` (`0,0%`, `[0,0; 0,1759]`) | `0 / 3 / 49` | `0,0 / 0,0 / N/A` | `0/18` (`0,0%`) |
| **Tổng lỗi VGEC (`1–4`)** | **`128`** | **Zero-shot** | `15/128` | **`0/128` (`0,0%`, `[0,0; 0,0291]`)** | `3 / 18 / 241` | `0,1429 / 0,0123 / 0,0226` | `2/128` (`1,56%`) |
| **Tổng lỗi VGEC (`1–4`)** | **`128`** | **Zero-shot + LoRA** | `18/128` | **`3/128` (`2,34%`, `[0,0080; 0,0666]`)** | `5 / 13 / 239` | **`0,2778` / `0,0205` / `0,0382`** | `5/128` (`3,91%`) |

### 5.3. Chi tiết theo khuôn trên `wiki_grammar_tune` (All vs Non-overlap) và `grammar_probe_20`

| Khuôn | Tập | Mô hình | `n` (All / Non-ov) | Exact Gold (All) | Exact Gold (Non-ov) | Edit P / R / F1 (Non-ov) | Repaired (Non-ov) |
|---|---|---|---|---|---|---|---|
| **`G1`** | TUNE | Zero-shot | `44 / 44` | `0/44` (`0,0%`) | `0/44` (`0,0%`, `[0,0; 0,0803]`) | `0,0 / 0,0 / N/A` | `0/44` (`0,0%`) |
| **`G1`** | TUNE | + LoRA | `44 / 44` | `24/44` (`54,55%`) | `24/44` (`54,55%`, `[0,4007; 0,6829]`) | `0,8462 / 0,6947 / 0,7630` | `36/44` (`81,82%`) |
| **`G2`** | TUNE | Zero-shot | `56 / 56` | `0/56` (`0,0%`) | `0/56` (`0,0%`, `[0,0; 0,0642]`) | `0,0625 / 0,0141 / 0,0230` | `1/56` (`1,79%`) |
| **`G2`** | TUNE | + LoRA | `56 / 56` | `30/56` (`53,57%`) | `30/56` (`53,57%`, `[0,4070; 0,6598]`) | `0,6712 / 0,6901 / 0,6806` | `42/56` (`75,00%`) |
| **`G3`** | TUNE | Zero-shot | `170 / 170` | `0/170` (`0,0%`) | `0/170` (`0,0%`, `[0,0; 0,0221]`) | `0,0 / 0,0 / N/A` | `0/170` (`0,0%`) |
| **`G3`** | TUNE | + LoRA | `170 / 170` | `141/170` (`82,94%`) | `141/170` (`82,94%`, `[0,7657; 0,8785]`) | `0,8898 / 0,9561 / 0,9218` | `166/170` (`97,65%`) |
| **`G6a`** | TUNE | Zero-shot | `174 / 174` | `0/174` (`0,0%`) | `0/174` (`0,0%`, `[0,0; 0,0216]`) | `0,0 / 0,0 / N/A` | `0/174` (`0,0%`) |
| **`G6a`** | TUNE | + LoRA | `174 / 174` | `148/174` (`85,06%`) | `148/174` (`85,06%`, `[0,7901; 0,8959]`) | `0,8719 / 0,9365 / 0,9031` | `164/174` (`94,25%`) |
| **`G6b`** | TUNE | Zero-shot | `591 / 590` | `0/591` (`0,0%`) | `0/590` (`0,0%`, `[0,0; 0,0065]`) | `0,0044 / 0,0016 / 0,0023` | `1/590` (`0,17%`) |
| **`G6b`** | TUNE | + LoRA | `591 / 590` | `498/591` (`84,26%`) | `497/590` (`84,24%`, `[0,8108; 0,8695]`) | `0,8436 / 0,9452 / 0,8915` | `566/590` (`95,93%`) |
| **`G4 / G5`** | **FINAL only** | — | — | **Chưa đánh giá (FINAL)** | **Chưa đánh giá (FINAL)** | — | — |

Trên `grammar_probe_20` (`n=4` mỗi khuôn): Zero-shot `0/20` ở cả `G1–G5`; Zero-shot + LoRA đạt **`3/4`** trên `G1` (`tp=6, fp=0, fn=2`), `0/4` trên `G2` (`changed=3`, `fp=3, fn=5`), và `0/4` trên cả `G3, G4, G5` (`unchanged=4/4`).

---

## 6. Kiểm tra thủ công ca thay đổi (`manual_audit_samples.jsonl`)

File mẫu kiểm tra phân tầng đã lưu tại `runs/vi/week2_lora/eval_full/manual_audit_samples.jsonl`:
- **Tổng số mẫu xuất:** **57** ca (cột `manual_verdict` và `manual_note` để trống `""` cho nhóm đọc kiểm tra), chọn lọc từ **225** ca FP câu sạch (`219` từ `wiki_clean` + `6` từ `VGEC label 0`):
  - `wiki_clean` (`clean_fp`): **29** mẫu
  - `vgec_clean_label_0` (`clean_fp`): **1** mẫu (tổng `30/225` clean FPs theo trần lấy mẫu)
  - `vgec_probe_decision`: **9** mẫu (`label_1`: 3, `label_2`: 3, `label_4`: 3)
  - `wiki_grammar_tune`: **18** mẫu (`G1, G2, G3, G6a, G6b, clean_in_tune`: mỗi loại 3)
- **Quan sát thực tế trên các ca trong `manual_audit_samples.jsonl`:**
  1. **Điểm trúng hiếm hoi trên VGEC trùng kiểu với quy tắc tổng hợp:** `vgec_00030` (`label 1`) sửa đúng cặp thừa quan hệ từ `, nên` (`"Theo lời kêu gọi của Ban giám hiệu, nên mỗi học sinh..." → bỏ "nên"`).
  2. **Lỗi phá nghĩa / xóa từ thực thể trên câu đúng và câu VGEC:**
     - `vgec_00217` (`label 0` — câu sạch): `"lấy kinh tuyến 180° qua giữa"` → **`"lấy kinh tuyến qua giữa"`** *(xóa mất số đo `180°`)*.
     - `wiki_19889686_tune_0253_clean` (`wiki_clean`): `"Hồ thủy điện Thác Bà"` → **`"Hồ điện Thác Bà"`** *(xóa mất chữ `"thủy"`)*.
     - `wiki_80_tune_0124_clean` & `wiki_80_tune_0085_clean` (`wiki_clean`): `"để rồi xây dựng"` → `"để xây dựng"`, `"mùa mưa nhiều rồi mát mẻ"` → `"mùa mưa nhiều, mát mẻ"` *(xóa oan chữ `"rồi"` đúng ngữ cảnh do overfit quy tắc xóa `"rồi"`)*.
     - `wiki_1353_tune_0348_clean` (`wiki_clean`): `"và nay được trao"` → `"và được trao"` *(xóa oan chữ `"nay"`)*.
     - `vgec_00108` (`label 2`): `"Bộ Thủy sản"` → **`"Bộ sản"`**; `vgec_00120` (`label 2`): `"thỏa đáng"` → **`"đáng"`**; `vgec_00180` (`label 4`): `"xóa sổ nó."` → **`"sổ nó."`**; `wiki_70046_tune_0318_gram_seen_v2` (`G3`): `"Các tòa nhà"` → `"Các nhà"`; `wiki_19859769_tune_0074_gram_seen_v2` (`G3`): `"(AI tarpits)"` → `"(AIits)"`.

---

## 7. Lý do chốt DỪNG (NO-GO) & Hướng xử lý tiếp theo

1. **Không tích hợp `bartpho_generator.py`:** Theo đúng thỏa thuận phạm vi và cổng GO/NO-GO, dự án **dừng nhánh LoRA `G1–G3, G6a/b` tại đây** và chưa viết `vi/candidate_generators/bartpho_generator.py`.
2. **Nguyên nhân cốt lõi của thất bại (Synthetic Overfitting vs Real Error Gap):**
   - `wiki_grammar_finetune_train.jsonl` (19.426 cặp) và `wiki_grammar_tune.jsonl` cùng sinh từ bộ quy tắc tổng hợp (`G1–G3, G6a/b`, sửa chức năng từ / đảo trật tự đơn giản / chính tả), nên LoRA học thuộc rất sâu (`loss` xuống `0,000343`, TUNE `exact_gold = 82,51%`), đồng thời hình thành **thiên kiến xóa từ** (`nên`, `rồi`, `nay`, thậm chí xóa nhầm từ/số như `180°`, `Thủy`, `thỏa`, `xóa`).
   - Khi gặp phân phối lỗi thật của người Việt trên `vgec_probe_decision` (thiếu chủ ngữ, sai kết hợp cấu trúc, ngắt câu, thừa từ đầu câu dạng khác), LoRA chỉ tăng thêm `3/128` câu khớp gold, kéo `edit_precision` chỉ lên `0,2778` (thua xa sàn `0,50`) và đẩy `FP` trên `VGEC label 0` lên `6/100` (`6,00% > 5,0%`).
3. **Nếu nhóm muốn thử hướng LoRA lại về sau (ngoài phạm vi Tuần 2):** cần thay nguồn train từ quy tắc đơn giản bằng cặp lỗi ngữ pháp tự nhiên (hoặc giữ chặt tỷ lệ mẫu giữ nguyên không sửa đúng phân phối + regularization / trộn dữ liệu thật không rò rỉ `VGEC` holdout) trước khi tốn công tích hợp vào pipeline tạo ứng viên.

---

## 8. Giới hạn đã ghi nhận (không che giấu)

1. **Quá khớp dữ liệu tổng hợp (`TRAIN` vs `TUNE`):** `wiki_grammar_finetune_train.jsonl` và `wiki_grammar_tune.jsonl` dùng chung bộ quy tắc `G1–G3, G6a/b` (có phần tạo biến thể vẫn chấp nhận được theo `vi/WEEK1.md`), dẫn đến điểm TUNE tăng mạnh (`82,51%`) nhưng không chuyển hóa sang lỗi thật `VGEC`.
2. **Kích thước mẫu VGEC nhỏ:** `vgec_probe_decision.jsonl` chỉ có `128` câu lỗi (`label 2, 3, 4` chỉ có `16–18` câu mỗi nhãn) và `100` câu sạch `label 0`, nên khoảng tin cậy Wilson 95% khá rộng (ví dụ `label 0` FP `6/100` có CI `[0,0278; 0,1248]`).
3. **Giới hạn metric 1 gold / `nearest_reference`:** Một câu lỗi tiếng Việt có thể có nhiều cách sửa hợp lệ; dù đã chọn reference gần nhất theo edit token trên `vgec_probe_decision`, vẫn cần xem cột `manual_verdict` trong `manual_audit_samples.jsonl` (`57` ca, hiện để trống cho đánh giá con người).
4. **Hold-out `G4 / G5` và `FINAL`:** `wiki_grammar_holdout`, `paragraphs_final.jsonl` và `vgec_probe_locked.jsonl` cố ý không được đánh giá ở Tuần 2 theo kỷ luật `TUNE/FINAL`.
5. **Khác biệt phiên bản thư viện & bộ kiểm thử local:** Kaggle chạy `torch 2.11.0+cu130` / `transformers 5.20.2` / `peft 0.21.2` (`fp16`), khác máy local (`torch 2.14.0+cpu` / `transformers 5.17.0` / `peft 0.22.0`). Bộ `pytest` local chạy với `--ignore=tests/test_english_pipeline.py --ignore=tests/test_ner_extractor.py` do máy chưa cài `spacy`.
