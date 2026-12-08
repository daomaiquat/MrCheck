# data_processing.md — Xử lý dữ liệu tiếng Việt: đã làm gì, đang có gì, chạy vào model nào

Tài liệu mô tả nguồn, cách dựng và cách dùng dữ liệu trong `data/vi/`. TUNE và FINAL được khóa lần đầu ngày 2026-11-30 và cập nhật theo revision 2026-12-01. [Kế hoạch chung](../../plan_v2.md) · [Bản đồ code](../../STRUCTURE.md) · [Khóa dữ liệu](../../data/vi/benchmarks/split_lock.json)

---

## 1. Bản đồ tổng quan

```
NGUỒN THÔNG (data/vi/raw/)                    LOADER / SINH NHIỄU (vi/data/*.py)              SẢN PHẨM (data/vi/benchmarks/*.jsonl)
──────────────────────────                    ───────────────────────────────                ──────────────────────────────
raw/VSEC.jsonl (9.341 câu gốc)        ──►  vsec_loader.py        ──►  vsec_tune / vsec_final          (đánh giá chính tả thật, chấm slot I.8)
raw/vilexnorm/{dev,test,train}.csv    ──►  vilexnorm_loader.py   ──►  vilexnorm_tune / _final         (đánh giá chuẩn hóa, word-level P/R/F1)
"VGEC 2026_v2.json" (nguồn thô)      ──►  vgec_loader.py        ──►  vgec_probe.jsonl                 (probe ngoài lai, KHÔNG đụng TUNE/FINAL)
raw/wiki_clean.jsonl (2.422 đoạn)    ──►  wiki_noise.py         ──►  wiki_spelling_{train,tune,final} (đánh giá chính tả 3 mức)
                                           grammar_noise.py      ──►  wiki_grammar_{train,tune,final}  (đánh giá ngữ pháp G1–G6b)
                                                                     wiki_grammar_finetune_train.jsonl (corpus train model)
raw/wiki_expansion_raw.jsonl (fetch) ──►  ngram_overlap.py      ──►  raw/wiki_expansion_train.jsonl   (mở rộng train-only đã lọc trùng)
raw/references/{bmd,nrl}              ──►  (chỉ để kiểm trùng n-gram 8-gram, không sinh dữ liệu)
                                           __init__.py          ──►  paragraphs{,_tune,_final}.jsonl   (kho hợp nhất mọi biến thể theo split)
                                           split_lock.json      ──►  khóa mọi split ở cấp bài, seed 42
                                           spelling_dataset.py  ──►  spelling_model/{train,dev,select}.jsonl
                                                                     grammar_model/train.jsonl          (gom dữ liệu 2 task model — mục 9)
```

Nguyên tắc xuyên suốt:

- **Mọi biến thể nhiễu của cùng một đoạn Wikipedia nằm cùng một split** — khóa ở cấp *bài* (article), không phải cấp đoạn, chống rò rỉ.
- **TUNE dùng để chọn mọi thứ** (siêu tham số, beam, ngưỡng...); **FINAL chỉ chạy đúng một lần** ở tuần 4 với cấu hình đã khóa. Mọi bảng kết quả chính lấy số từ FINAL.
- **VGEC probe là tập nhìn ngoài lai**: dùng đo zero-shot và go/no-go fine-tune, tuyệt đối không tham gia TUNE/FINAL hay chọn siêu tham số.
- **Tái lập**: mọi file JSONL ghi bằng `json.dumps(..., ensure_ascii=False)` + CRLF; `split_lock.json` lưu sha256 của từng file để đối chiếu.

---

## 2. Nguồn thô hiện có trong `data/vi/raw/`

| Nguồn | File | Quy mô | Vai trò | Ghi chú |
|---|---|---|---|---|
| VSEC (chính tả học thuật, có chú thích âm tiết) | `raw/VSEC.jsonl` | 9.341 câu, 11.202 lỗi | Đánh giá chính tả **thật**, chấm tại vị trí chú thích (I.8) | Âm tiết đa tham chiếu; không có split công bố → tự chia stratified |
| ViLexNorm (chuẩn hóa văn bản) | `raw/vilexnorm/{train,dev,test}.csv` | 10.467 cặp (train 8.372 → GECToR; dev 1.050 → TUNE; test 1.045 → FINAL) | Đánh giá word-level P/R/F₁ trên token cần chuẩn hóa | Dùng nguyên split công bố: dev→TUNE, test→FINAL; train→GECToR từ 2026-12-01 (qua `spelling_model/`) |
| VLSP VGEC 2026 (ngữ pháp thật) | `VGEC 2026_v2.json` (nguồn thô, cung cấp qua CLI) | 457 câu: 200 sạch + 257 lỗi, 4 nhãn, 56 câu đa tham chiếu — **khoá 2 phần** decision (228) / locked (229) trước probe đầu tiên | Probe zero-shot + chỉ số "sửa oan câu sạch" | v1 là bản con của v2, luôn dùng v2 |
| Wikipedia tiếng Việt | `raw/wiki_clean.jsonl` | 2.422 đoạn sạch (58 bài) | Đáy sạch cho mọi nhiễu tổng hợp | 974 đoạn bị cờ trùng n-gram → chỉ 1.448 đoạn vào split (492 train / 478 tune / 478 final) |
| Wikipedia mở rộng | `raw/wiki_expansion_raw.jsonl` | 9.470 đoạn fetch bổ sung | Chỉ phục vụ **corpus fine-tune** (train-only) | Sau lọc trùng còn 3.746 đoạn (`raw/wiki_expansion_train.jsonl`) |
| bmd1905/error-correction-vi | `raw/references/bmd1905_vi_processed.csv` | 98MB, ~268,8k dòng (~537k câu) | Tham chiếu kiểm trùng n-gram | Cũng là pipeline train nền cho V.4 |
| nrl-ai/vn-spell-correction | `raw/references/nrl_train.jsonl` + `nrl_val.jsonl` | 459k + 5k dòng | Tham chiếu kiểm trùng n-gram | Đối chứng P2 `nrl-ai/vn-spell-correction-base` |

**Kiểm trùng n-gram (V.3.4)**: mọi đoạn Wikipedia trước khi dùng đều được soi qua index 8-gram blake2b-64 của bmd1905 + nrl-ai (đã index 31.049.920 8-gram + 1.463.385 câu tham chiếu). Một đoạn bị loại nếu trùng câu nguyên văn (exact) hoặc ≥1 8-gram trùng (`ngram_overlap.py`, `min_sent_tokens=6`, `min_ngram_hits=1`). Wiki expansion bị loại 5.724/9.470 (60,5%, trong đó 602 trùng exact) — tỷ lệ cao là chủ đích của bộ lọc: dữ liệu train mở rộng phải không đụng tập tham chiếu của model đối chứng.

---

## 3. Quy ước dữ liệu (schema I.3)

Mỗi dòng JSONL là một `ParagraphRecord`:

```json
{"para_id": "...", "lang": "vi", "text": "...", "split": "tune|final|train",
 "origin": "wiki_clean|wiki_spell_A|wiki_grammar_seen|vsec|vilexnorm|vgec_probe|...",
 "sent_spans": [[0, 54], [55, 193]], "noise_slots": [...]}
```

Mỗi `noise_slot` (vị trí tính theo **code point** trên text đã NFC):

```json
{"pos": [4, 7], "type": "spell|grammar|structure", "level": "A|B|C|vsec|...",
 "template": "swap_tone|G3|syllable_delete|...", "gold": "chuỗi thay thế đúng",
 "gold_alts": null | ["tham chiếu 2", "..."]}
```

- `gold` là chuỗi **thay thế** cho đoạn `text[pos[0]:pos[1]]` — phục dựng câu sạch bằng `text[:pos[0]] + gold + text[pos[1]:]`.
- **Slot xóa** (`template="syllable_delete"`): `gold=""`, `pos` trùm **âm tiết bị xóa + 1 dấu cách kề bên** để phục vụng tự nhiên. Ví dụ thật (`vsec_00015`, FINAL):
  - text: `"Tuy nh iên, mục tiêu của P4 là còn có thể tái cấu hình..."`
  - slot 1: `pos [4,7]="nh "`, `gold=""` (xóa âm tiết rẽ đôi); slot 2: `pos [7,11]="iên,"`, `gold="nhiên,"` → phục dựng `"Tuy nhiên, mục tiêu của P4..."` ✓
- **Đa tham chiếu** (`gold_alts`, 34 slot VSEC): cùng một lỗi có nhiều cách sửa đúng, chấm best-of-multi-ref. Ví dụ thật (`vsec_00122`): `gold="\"Gắn"`, `gold_alts=["\"Gắn", "\"Bắn"]`.
- `para_id` mang nguồn + split + chỉ số: `wiki_13501698_train_0002_spell_B`, `wiki_..._gram_seen_v2` (biến thể thứ 2), `vsec_00015`, `vgec_probe_0123`, expansion tag `_x` trong corpus fine-tune.

---

## 4. Đã làm gì (theo phép xử lý, tuần 1–2)

### 4.1 Sửa VSEC theo audit (task 1)
Audit 30/11 phát hiện bản sinh cũ **mất 328 slot xóa** (thay thế bằng alt rỗng) và **mất 28–34 tham chiếu phụ**. Đã sửa `vsec_loader.py`:
- slot xóa: `template="syllable_delete"`, `gold=""`, `pos` trùm 1 space kề (quy ước I.8);
- `gold_alts` khi nguồn có nhiều alternative_syllables;
- chia TUNE/FINAL **stratified theo số slot thay thế** để split cũ không xê dịch.

Kết quả regen (verify byte-identical phần thay thế): **11.202 slot = 10.874 thay thế + 328 xóa + 34 slot có `gold_alts`**; split giữ nguyên 4.671 TUNE / 4.670 FINAL.

### 4.2 ViLexNorm (nạp theo split công bố)
`vilexnorm_loader.py` đọc nguyên split công bố: dev→TUNE (1.050), test→FINAL (1.045). Chỉ số word-level P/R/F₁ trên token cần chuẩn hóa. **Train split công bố (8.372 cặp, `train.csv`) từ 2026-12-01 dùng cho train GECToR** (đã vào `spelling_model/`, mục 9) — nguồn teencode/non-standard thật; val/test giữ nguyên vai trò TUNE/FINAL, khi chấm GECToR trên ViLexNorm FINAL ghi rõ in-domain supervised.

### 4.3 VGEC probe (task 3)
`vgec_loader.py` (mới) nạp `VGEC 2026_v2.json`, xuất `vgec_probe.jsonl`: **457 câu** (200 sạch; nhãn 1=thừa hư từ:154, 2=cấu trúc câu:34, 3=chủ ngữ treo:33, 4=dấu câu:36; 56 câu đa tham chiếu). ~89% lỗi đổi số token nên **chấm mức câu, best-of-đa-tham chiếu** (`score_vgec_probe`), không theo slot. **Phân loại thao tác 154 câu nhãn 1** (word-diff: 111 sửa hỗn hợp, 25 chèn, 20 xóa thuần; `nên`/`cho` bị xóa 31 lần, prep đầu câu chỉ 5/154) là căn cứ thiết kế họ G6 — không chỉ dùng tên nhãn.

**Khoá hai phần trước probe đầu tiên** (chưa model nào chạm VGEC): `split_vgec_probe` (stratified theo nhãn, seed 42, 50/50) xuất `vgec_probe_decision.jsonl` (228 câu — được nhìn điểm lặp lại: zero-shot, go/no-go) và `vgec_probe_locked.jsonl` (229 câu — **chỉ chấm đúng 1 lần** trong báo cáo cuối, sau khi cấu hình đã khoá). sha256 + protocol nằm trong `split_lock.json → vgec_probe_split`.

### 4.4 Nhiễu chính tả wiki 3 mức (đã có từ tuần 1, không đổi)
`wiki_noise.py` sinh A (bỏ/đổi dấu), B (teencode, viết tắt), C (lỗi gõ) trên 1.448 đoạn sạch đã lọc trùng: train 1.967 dòng / tune 1.912 / final 1.912 (mỗi đoạn 1 bản sạch + tối đa 3 biến thể).

### 4.5 Scale ngữ pháp G1–G6b (task 4, revision 2026-12-01 lần 2)
`grammar_noise.py` nâng từ 5 khuôn (295 đoạn/split cũ) lên **≥400 đoạn/split**:
- **Họ G6 (thừa hư từ)** thiết kế theo **phân loại thao tác thật** của 154 câu nhãn 1 VGEC (word-diff: `nên`/`cho` bị xóa 31 lần; chỉ 5/154 là xóa prep đầu câu):
  - **G6b dẫn đầu** (57% slot ở tune): dấu phẩy nối hai mệnh đề → ` cho nên ` (đúng lỗi thật, có space hai bên);
  - **G6a thiểu số** (17%): prep treo `Với/Qua/Nhờ` chèn đầu câu — lỗi thật hiếm (5/154), matcher rất rộng nên **bị cap 12% trong corpus** (§4.7).
- G4 (sai giới từ), G5 (đảo mệnh đề lệch quan hệ từ) vẫn **hold-out, chỉ xuất hiện trong FINAL**.
- Mỗi đoạn sinh **tối đa 2 biến thể deterministic**: biến thể 0 ưu tiên G6b; biến thể 1 (`para_id` đuôi `_v2`) xoay ưu tiên sang G2/G1/G3 để mỗi khuôn có đủ mẫu.
- **Parity Python↔Node 9.688/9.688 bản ghi khớp tuyệt đối** (100 đoạn wiki × 2 biến thể × 2 split, rồi toàn bộ 2.422 đoạn). Quá trình parity phát hiện và sửa 3 bug port: regex G2/G5 thiếu case-sensitive (bắt nhầm `do...nên`, `dù...` viết thường), `isdigit` unicode (`924 km²`), và `\b` ASCII trong G6_START_BLOCK (chặn nhầm `Tuyến...`).

Kết quả: **train 654 / tune 730 / final 857 (694 seen + 163 holdout)** — đạt mốc ≥400/split, mọi khuôn seen đều có ≥45 slot ở tune. Phân bố slot tune: G6b 591 (57%), G3 172, G6a 174, G2 58, G1 45.

### 4.6 Kho hợp nhất paragraphs
`paragraphs.jsonl` (16.847) = mọi biến thể nhiễu của TUNE + FINAL theo nguồn, khối wiki xếp theo từng đoạn (clean → A → B → C); `paragraphs_tune` 8.363, `paragraphs_final` 8.484. Thứ tự **khối phi ngữ pháp** (vsec → vilexnorm → spelling) verify khớp tuyệt đối với bản cũ; khối grammar sinh lại theo họ G6 mới (revision 2026-12-01).

### 4.7 Corpus fine-tune + mở rộng train-only (task 4, Phase B, revision 2)
Hai nguồn train:
1. **492 đoạn train đã khóa** (wiki_spelling_train);
2. **3.746 đoạn expansion** fetch mới (9.470 → lọc n-gram → 3.746; 2.856 bài, **0 bài trùng** với 58 bài đã khóa).

`build_finetune_corpus()` ghép thành `wiki_grammar_finetune_train.jsonl` — **19.426 cặp (text, target)**, theo đúng thứ tự:

| Thành phần | Số cặp | Ý nghĩa |
|---|---|---|
| Grammar per-edit (locked) | 699 | 1 cặp = 1 lỗi đơn (dạy sửa chính xác vị trí) |
| Clean control (locked) | 669 | câu sạch → nguyên văn (mỗi câu thứ 3; chống sửa oan) |
| keep_prep (locked) | 14 | câu sạch bắt đầu `Với/Qua/Nhờ ` → nguyên văn — **điều khiển âm** |
| Cửa sổ 2 câu (locked) | 599 | ngữ cảnh liên câu |
| Grammar per-edit (expansion, tag `_x`) | 4.891 | quy mô chính của corpus |
| Clean control (expansion) | 4.879 | |
| keep_prep (expansion) | 46 | |
| Cửa sổ 2 câu (expansion) | 4.326 | |
| Cặp chính tả (spell_A/B/C từ wiki_spelling_train) | 3.303 | dạy cả chính tả, theo `sent_spans` |

**Corpus contract chống shortcut "xóa prep đầu câu"** (revision 2026-12-01): G6a bị cap 12% cả per-edit lẫn window (hash blake2b-64 trên `para_id|sent_idx|template|pos`, deterministic — `build_finetune_pairs(template_downsample={"G6a": 0.12})`); 60 cặp `keep_prep` là negative control. Kết quả: tỉ lệ teach-delete : teach-keep trên input bắt đầu prep giảm **260:1 → 9:1**; họ G6 chiếm 32,1% corpus (G6b chủ đạo đúng như phân bố lỗi thật); lỗi spacing G6b (`Acho nên B`) = 0.

Phân bố theo khuôn: G6b 3.094 + G6b_window 2.419 (chủ đạo), clean 5.548, G3 1.087 + 1.163 window, G6a 451 + 267 window, G1 650 + 672, G2 308 + 404, keep_prep 60, spell_A/B/C ~1.100 mỗi mức.

---

## 5. Dữ liệu trong `data/vi/`

Các JSONL và `split_lock.json` ở `benchmarks/`. Hai tập dành cho trainer ở `training/spelling_model/` và `training/grammar_model/`. Nhãn sinh từ cặp câu nằm ở `generated/`.

| File | Dòng | Vai trò | Ai dùng |
|---|---|---|---|
| `vsec_all/tune/final.jsonl` | 9.341 / 4.671 / 4.670 | Đánh giá chính tả thật theo slot | `evaluation/slot_metrics.py` |
| `vilexnorm_tune/final.jsonl` | 1.050 / 1.045 | Đánh giá chuẩn hóa (word-level) | run đánh giá chuẩn hóa |
| `vgec_probe.jsonl` | 457 | Probe gốc (ngoài lai) | `vgec_loader.score_vgec_probe` |
| `vgec_probe_decision.jsonl` | 228 | Phần probe được nhìn điểm lặp lại (go/no-go) | score_vgec_probe |
| `vgec_probe_locked.jsonl` | 229 | Phần probe **khoá** — chỉ chấm 1 lần ở báo cáo cuối | score_vgec_probe |
| `wiki_spelling_train/tune/final.jsonl` | 1.967 / 1.912 / 1.912 | Đánh giá chính tả 3 mức + nguồn cặp spell trong corpus | slot_metrics; corpus build |
| `wiki_grammar_train.jsonl` | 654 | Đoạn ngữ pháp train (tham chiếu, không dùng chọn siêu tham số) | phân tích |
| `wiki_grammar_tune.jsonl` | 730 | Chọn siêu tham số ngữ pháp trên TUNE | slot_metrics |
| `wiki_grammar_final.jsonl` | 857 (694 seen + 163 holdout) | Đánh giá FINAL: so khuôn đã thấy/chưa thấy | slot_metrics |
| `wiki_grammar_finetune_train.jsonl` | **19.426** | **Corpus train model ngữ pháp** (G6a cap 12% + keep_prep controls) | V.4 (LoRA warm-start bmd1905 từ `grammar_model/train.jsonl`) |
| `paragraphs{,_tune,_final}.jsonl` | 16.847 / 8.363 / 8.484 | Kho hợp nhất mọi biến thể theo split | run A–F, fixture |
| `sample_paragraphs.jsonl` | 16 | Fixture demo | CI, fixture I.8 |
| `raw/wiki_expansion_train.jsonl` | 3.746 | Expansion đã lọc trùng (train-only) | corpus build (re-run) |
| `raw/wiki_expansion_raw.jsonl` | 9.470 | Bản fetch thô (để lọc lại/tái lập) | lọc n-gram |
| `raw/wiki_clean.jsonl` | 2.422 | Đáy sạch + cờ trùng n-gram | tái lập split |
| `raw/VSEC.jsonl`, `raw/vilexnorm/`, `VGEC 2026_v2.json` | — | Nguồn thô | loader |
| `raw/references/*` | ~150MB | Tham chiếu n-gram + pipeline train nền | ngram_overlap; V.4 |
| `split_lock.json` | — | Khóa split + sha256 16 file + revision 2026-12-01 (lần 2: họ G6, cap corpus, VGEC 2 phần) | CI, verify |
| `spelling_model/{train,dev,select}.jsonl` | 15.905 / 1.040 / 1.393 | **Task spelling — train GECToR-PhoBERT** (4 nguồn + clean identity; select = phần model chưa thấy) | V.4.6 converter tag |
| `grammar_model/train.jsonl` | 19.426 | **Task grammar — copy byte-đồng nhất corpus** cho pipeline bmd1905 LoRA | V.4 train |

**Kiểm tra toàn vẹn**: `split_lock.json → files_sha256` so `sha256sum` từng file; mọi sai lệch nghĩa là dữ liệu bị sửa tay.

---

## 6. Phối hợp các thành phần

### 6.1 Luồng đánh giá (không train)
```
wiki_spelling_{tune,final} ──┐
vsec_{tune,final} ───────────┤► bmd1905/vietnamese-correction-v2 (zero-shot, KHÔNG train)
vilexnorm_{tune,final} ──────┘        │
                                      ▼
                            evaluation/slot_metrics.py — P/R/F₁ theo mức/khuôn tại vị trí slot (I.8)
                            vgec_probe — "sửa oan câu sạch" + recall mức câu theo 4 nhãn
```
- TUNE (spelling/vsec/vilexnorm tune + wiki_grammar_tune): **chọn** beam, K, ngưỡng, w₁/w₂/τ, guardrail.
- FINAL: chạy **một lần** cuối tuần 4, cấu hình khóa từ TUNE. `wiki_grammar_final` tách **seen (G1,G2,G3,G6a,G6b) / hold-out (G4,G5)** để trả lời "khâu tổng hợp có tổng quát hóa không".
- VGEC: phần **decision** (228) chạy trước và sau fine-tune (go/no-go + "sửa oan câu sạch"); phần **locked** (229) chỉ chấm đúng 1 lần trong báo cáo cuối.

### 6.2 Luồng train (tuần 2)
```
data/vi/training/grammar_model/train.jsonl (= corpus 19.426 cặp text→target, đã gom)
        │  chọn cột text và target
        ▼
bmd1905/vietnamese-correction-v2 + LoRA warm-start (CUDA T4, fp16)  ──►  LoRA adapter (~chục MB)
        │
        ▼
wiki_grammar_tune (chọn) ──► khóa cấu hình ──► wiki_grammar_final (đánh giá 1 lần, tách seen/holdout)
        │                                          │
        └──► vgec_probe_decision trước/sau (go/no-go) ▼
                                     trở thành "ứng viên ngữ pháp" trong run D/E/F (tầng chọn câu)

data/vi/training/spelling_model/{train,dev,select}.jsonl  (cặp câu gốc)
        │  vi/data/gector_tags.py, mỗi vòng một mẫu
        ▼
data/vi/generated/spelling_tags/  (train/dev/select dạng tag + tag_vocab.json)
        │  train_gector.py dùng train hội tụ và theo dõi dev đã lọc
        ▼
PhoBERT-base + hai đầu detect/tag ──► checkpoint chính tả
        │
        └──► VSEC select (hiệu chỉnh và go/no-go) ──► VSEC FINAL một lần (mục 7b)
```

### 6.3 Tầng chọn (sau khi có ≥ 2 nguồn ứng viên)
**Ba nguồn ứng viên**: bmd1905 zero-shot (bề mặt) + LoRA warm-start (ngữ pháp) + GECToR-PhoBERT (chính tả chuyên sâu) → `run_selection.py` chấm điểm đa dạng (PLL PhoBERT, embedding sbert guardrail), lọc multiset (NER), chọn theo đoạn — mọi trọng số chọn trên paragraph TUNE (không dùng VSEC TUNE), theo plan I.5–I.7. Lưu ý: bmd1905 và LoRA **cùng nền BARTpho-syllable** → không độc lập, đo tỷ lệ ứng viên trùng nhau ở run B (I.5.6); GECToR là nguồn độc lập thật sự. Dữ liệu `paragraphs_*.jsonl` là đầu vào run A–F.

---

## 7. Bước tiếp theo: nạp vào model nào

**Hai model cần train (chốt 2026-12-01, plan V.2/V.4)**:
1. **GECToR-PhoBERT** dùng mẫu theo vòng từ `data/vi/generated/spelling_tags/`. Các cặp gốc trong `spelling_model/` dùng để dựng lại dữ liệu và chấm theo câu.
2. **LoRA warm-start từ `bmd1905/vietnamese-correction-v2`** — ứng viên ngữ pháp/cấu trúc, train trên `data/vi/training/grammar_model/train.jsonl` (byte-đồng nhất corpus đã khóa).

Các model khác **không cần train trên dữ liệu này**:

| Model | Vai trò | Có train trên dữ liệu này không |
|---|---|---|
| `bmd1905/vietnamese-correction-v2` (nền BARTpho-syllable) | Ứng viên bề mặt thứ nhất | **Không** — dùng zero-shot; đồng thời là **điểm warm-start** cho LoRA ngữ pháp |
| **GECToR-PhoBERT** (PhoBERT-base + hai đầu detect/tag) | Ứng viên chính tả chuyên sâu | Cập nhật trọng số từ 18.015 mẫu `converged=true` của `spelling_tags/train.jsonl`. Dev theo dõi checkpoint và select hiệu chỉnh sau train |
| **LoRA warm-start `bmd1905/vietnamese-correction-v2`** | Ứng viên ngữ pháp/cấu trúc | **Có — LoRA r=16 trên `grammar_model/train.jsonl` (19.426 cặp)**; train từ đầu BARTpho-syllable/ViT5 chỉ là nấc rơi cuối khi cả LoRA lẫn full FT dưới ngưỡng go |
| PhoBERT-base | PLL chấm trôi chảy | Không train PLL; lưu ý GECToR fine-tune cùng nền → có ablation đổi LM chấm PLL (V.5 tuần 3) |
| keepitreal/vietnamese-sbert | Guardrail embedding | Không train |
| nrl-ai/vn-spell-correction-base | Đối chứng P2 | Không (dữ liệu của nó chính là raw/references để lọc trùng) |

**Công thức train ngữ pháp (plan V.4, đã chốt):**
1. Dùng đúng pipeline repo `bmd1905/vietnamese-correction` (`train.py`, `config/`, Poetry), **điểm khởi đầu = checkpoint `bmd1905/vietnamese-correction-v2` (warm start, không phải BARTpho-syllable thuần)**, thay dataset bằng `data/vi/training/grammar_model/train.jsonl`, ghi revision pipeline. Xem nhanh config trước khi chạy (đường dẫn/batch mặc định tính cho máy tác giả).
2. Với GPU T4 16GB, chạy LoRA với `r=16`, `fp16=True`, batch 16, `seq ≤ 160` và 3–5 epoch (~1–3 giờ cho 19,4k cặp). Nếu LoRA underfit, thử full fine-tune với fp16, gradient checkpointing, batch 4–8 và tích lũy gradient (~4–8 giờ).
3. Đầu vào chỉ cần 2 cột `text` → `target`; giữ thêm `para_id`/`template` trong file để phân tích lỗi theo khuôn sau này (không nạp vào model).
4. Ghim phiên bản `transformers` theo repo bmd1905. Lưu LoRA adapter (~chục MB) cùng manifest để pipeline suy luận nạp đúng revision.
5. Đánh giá sau train, theo thứ tự: (a) `wiki_grammar_tune` chọn siêu tham số suy luận (beam, độ dài, ngưỡng); (b) khóa cấu hình; (c) `wiki_grammar_final` một lần — báo cáo P/R/F₁ tách **seen (G1,G2,G3,G6a,G6b) vs hold-out (G4,G5)**; (d) **`vgec_probe_decision`** (228) trước/sau — recall 4 nhãn + tỷ lệ sửa oan trên câu sạch, kèm chỉ số fp riêng cho câu bắt đầu `Với/Qua/Nhờ` (đo shortcut G6a); (e) `vgec_probe_locked` (229) chỉ chấm đúng 1 lần trong báo cáo cuối.
6. **Go/no-go cuối tuần 2**: không kịp / không hội tụ / precision FINAL không khác baseline ⇒ dừng, nhánh ngữ pháp về bảng zero-shot trung thực, người lực chuyển sang tầng chọn.

**Nếu 19,4k cặp bị đánh giá là ít** (underfit rõ): mở rộng train-only bằng cách fetch thêm Wikipedia → lọc n-gram 8-gram → `build_finetune_corpus()` chập thêm (script fetch đã chạy thử 9.470 đoạn, giữ 3.746 sau lọc; có thể lặp nhiều lần, miễn không đụng 58 bài đã khóa). Ước: +10k đoạn fetch ≈ +20k cặp corpus.

### 7b. Công thức track spelling — GECToR-PhoBERT (plan V.4.6, chạy song song tuần 2)

1. **Converter** `vi/data/gector_tags.py` đã xuất `data/vi/generated/spelling_tags/` (mặc định `keep`) và `data/vi/generated/spelling_tags_split/` (đối chứng dấu câu). Mỗi dòng giữ token và tag của một vòng.
2. Bản `keep` có 5.788 nhãn. Độ phủ token đích cần sinh qua các vòng là 93,10% trên dev và 90,83% trên select. Các tỷ lệ này đo độ phủ vocab.
3. Lượt đầu dùng âm tiết thô với `punct_mode=keep`. Thử tách dấu câu hoặc VnCoreNLP sau khi trainer v1 chạy ổn và đã kiểm tra ánh xạ về nhãn.
4. Dùng trainer hai đầu và smoke test PhoBERT-base trên T4 trong 50–100 bước, có mở encoder và kiểm nạp checkpoint. Suy luận tối đa 5 vòng. [Hợp đồng trainer và lệnh chạy](spelling_model_architecture.md)
5. Dev dùng để chọn checkpoint và theo dõi sửa oan. Sau khi bỏ Wiki dev trùng câu đích với Wiki train, còn 898 câu, gồm 43 câu sạch. Chạy từ câu gốc để chấm ở mức câu. Khóa checkpoint rồi dùng select để chọn ngưỡng và go/no-go bằng cùng scorer với bmd1905. Tầng chọn dùng paragraph TUNE Wiki.
6. Chấm slot-level VSEC FINAL (I.8) đúng một lần, chung bảng với bmd1905 zero-shot và output sau LoRA. Ghi điều kiện huấn luyện của mỗi nguồn và tách cặp sai→đúng đã gặp/chưa gặp trong train thật.
7. **Timebox setup 1 ngày**: quá thời hạn thì bỏ track, bề mặt về một nguồn bmd1905, ghi ngoại lệ I.5.2.

---

## 8. Tái lập + checklist cho đội

**Tái lập bằng Python (canonical)** — mọi con số trên sinh từ `vi/data/`:
```
VSEC:        load_vsec_records(raw/VSEC.jsonl) → export vsec_{all,tune,final}.jsonl  (stratify theo số slot thay thế, split khóa)
ViLexNorm:   load_vilexnorm_records → vilexnorm_{tune,final}.jsonl
VGEC:        load_vgec_records("VGEC 2026_v2.json") → export_vgec_probe → vgec_probe.jsonl
Grammar:     export_grammar_jsonl_scaled(articles, output_dir, max_variants=2) → wiki_grammar_{train,tune,final}.jsonl
Corpus:      build_finetune_corpus(locked_train, expansion, spelling_records) → wiki_grammar_finetune_train.jsonl
Gom task:    py -m vi.data.spelling_dataset → spelling_model/{train,dev,select}.jsonl + grammar_model/train.jsonl
N-gram:      ReferenceNGramIndex → check_records / filter_overlapping_records (wiki_expansion)
```
Thứ tự cặp trong corpus và mọi hàm sinh đều **deterministic** (không RNG ngoài seed 42 của split).

**Checklist trước khi train:**
1. `pytest tests/test_vi_data.py` — **22/22 pass** (slot xóa, `gold_alts`, G6a/G6b, scale/holdout, corpus, VGEC loader/scoring, gom dữ liệu 2 task: rebuild target, split 60/10/30, build end-to-end + tái lập).
2. Đặt nguồn thô cá nhân trong `local/` và dữ liệu sinh mới trong `runs/vi/` hoặc `data/vi/generated/`. Git theo dõi các tập dữ liệu chính thức và `data/vi/benchmarks/split_lock.json`.
3. Đối chiếu sha256 với `split_lock.json` trước khi dùng FINAL cho bất kỳ kết luận nào.
4. Bảng kết quả chính luôn ghi: số từ FINAL, bootstrap 95%, tách seen/hold-out, và ghi rõ nguồn dữ liệu (revision 2026-12-01).

---

## 9. Gom dữ liệu theo task (2026-12-01) — `vi/data/spelling_dataset.py`

Hai model hai thư mục, mọi file là **dẫn xuất tái lập được** (không đụng file đã khóa; `split_lock.json` verify 16/16 OK sau build):

### `data/vi/training/spelling_model/` — task spelling (GECToR-PhoBERT)

| File | Số dòng | Thành phần theo nguồn |
|---|---|---|
| `train.jsonl` | 15.905 | vsec 2.813 · wiki_spell 3.148 · vilexnorm 8.001 · wiki_clean 1.943 (identity) |
| `dev.jsonl` | 1.040 | vsec 465 · wiki_spell 155 · vilexnorm 371 · wiki_clean 49 |
| `select.jsonl` | 1.393 | **100% VSEC — model KHÔNG được train trên đó** |

- VSEC TUNE 4.671 chia **60/10/30 stratified** theo (số slot, có xóa, có gold_alts) — vị trí trong stratum `i % 10` (<6 train, =6 dev, ≥7 select), deterministic không RNG.
- Câu target VSEC dựng bằng `rebuild_clean_text` (áp gold từng slot từ cuối về đầu; slot `syllable_delete` gold rỗng).
- Chọn lát dev của wiki_spell/vilexnorm/clean và tập clean bằng **hash blake2b-64 mod 10.000** (cùng style cap G6a).
- Động cơ thêm clean identity: đo 2026-12-01 cho thấy 3 nguồn lỗi đều **100% là câu có lỗi, 0 câu sạch** → model chưa thấy ví dụ "không có gì để sửa" sẽ dễ sửa oan.
- Các split rời rạc theo khóa bản ghi. Có 136 Wiki dev nhiễu và 6 Wiki dev sạch trùng câu đích với Wiki train sau chuẩn hóa khoảng trắng. Trainer lọc các bản ghi này khỏi dev. Checksum của các cặp gốc ghi trong `spelling_model/README.md`.

### `data/vi/training/grammar_model/` — task grammar (LoRA warm-start bmd1905)

`train.jsonl` = copy byte-đồng nhất `wiki_grammar_finetune_train.jsonl` (19.426 cặp, sha256 trùng file đã khóa) — đưa thẳng vào pipeline repo bmd1905 thay dataset.

Chạy lại toàn bộ: `python -X utf8 -m vi.data.spelling_dataset` (từ gốc repo). Test phủ: `tests/test_vi_data.py` **22/22 pass** (thêm 3 test: rebuild_clean_text, split 60/10/30 + determinism, build end-to-end trên dữ liệu giả gồm cả tái lập byte-đồng nhất).
