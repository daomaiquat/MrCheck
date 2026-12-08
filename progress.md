# Progress — MrCheck (nhánh tiếng Việt)

Cập nhật 2026-12-09. [Kế hoạch chung](plan_v2.md) · [Hợp đồng trainer GECToR](docs/vi/spelling_model_architecture.md)

## Bàn giao phiên mới — trạng thái nhánh tiếng Việt (2026-12-05)

Tài liệu dẫn đường: `docs/vi/fill_fix_candidates.md` (thiết kế ba tầng + gate 60/70), `plan_v2.md` mục I.5–I.8. Bốn kết quả đo của chu kỳ vừa rồi (chi tiết ở các mục dưới): (1) quy tắc phủ 97,3% nhóm A, chỉ 5/1.185 slot FN cần sinh tự do thật; (2) kho âm tiết 28.002/5.694 attested, nhóm A 98,0%; (3) trần oracle mở rộng 67,19% (tau_option 0,01); (4) **mở k thật + n-gram: 72,35% (1.206/1.667) — vượt gate 70%, tầng chọn được phép xây**.

**Quyết định đã chốt:** dữ liệu train nhánh chính = tự tổng hợp; MLM giữ hai vai chấm-trong-pool và sinh-top-k-tại-slot; không train seq2seq mới; FINAL nguyên trạng cho tới khi cấu hình mới khóa xong.

**Cập nhật ngân sách (2026-12-08):** **hủy lượt đối chứng Kaggle 105.000 bước trên bmd1905-v2** vì không đủ ngân sách GPU. Toàn bộ những phần đã đo trên CPU của lượt chuẩn bị (kiểm dữ liệu, nối CSV vào trainer, trần OOV 14,99%) vẫn giữ làm tham chiếu; bmd1905 chỉ còn vai **zero-shot đã đo** (baseline + nguồn ứng viên). Mọi ưu tiên dồn vào hoàn thiện model chính tả GECToR.

**Việc kế tiếp, theo thứ tự:**

| # | Việc | Dấu hiệu xong |
|---|---|---|
| 1 | **Tầng chọn mức slot, bản tuyến tính** trên pool của lượt 4: điểm = w1·z(model) + z(PLL); đặc trưng model cho ứng viên quy tắc = p_MLM tại slot + tiền nghiệm bảng nhầm lẫn + p_detect; KEEP luôn là ứng viên; quét w1/margin trên SELECT; cap nguồn theo điểm; guardrail Wiki sạch và bmd1905; 2 ablation I.7 | **Đã chạy full SELECT trên Kaggle (2026-12-09): F₁ 41,95%, +2,42 điểm so lượt khóa; Wiki sạch 1/43, bmd1905 không tệ hơn; wrapper khớp 100%.** |
| 2 | (Song song, độc lập với 1) **Nâng cấp `vi/data/vsec_style_noise.py` sinh cặp CHƯA GẶP** bằng permutation trên kho âm tiết (`vi/data/syllable_inventory.py` — kho dùng chung) → `extra_train` mới + manifest + test → 4 lượt GPU qua `vi/evaluation/gector_seed_experiment.py` | gỡ bucket B: 337 slot dưới detect 0,05 mà không nguồn ứng viên với tới |
| 3 | Sau 1 nếu còn dư địa: **ranker logistic** — train trên nhiễu tổng hợp (wiki TUNE + vsec_style_noise), grouped CV theo cặp sai→đúng VÀ câu gốc; KHÔNG train trên SELECT | — |
| 4 | Sau khi khóa cấu hình tầng chọn + checkpoint: **chấm VSEC FINAL đúng một lần**, tách cặp đã gặp/chưa gặp trong train, báo sửa oan Wiki sạch | bảng chính thức FINAL + manifest khóa |

**Lệnh tái lập các phép đo** (CPU, từ gốc repo):
`python -X utf8 -m vi.evaluation.fn_source_coverage --output runs/vi/gector_diagnosis/fn_source_coverage.json` ·
`python -X utf8 -m vi.data.syllable_inventory` (xuất `data/vi/generated/syllable_inventory.json`, gitignored) ·
`python -X utf8 -m vi.evaluation.topk_pool_eval --checkpoint-dir checkpoints/vi/gector_followup/keep_0p5 --output runs/vi/gector_diagnosis/topk_ext_openk_select.json --skip-pll --extended --tau-option 0.001 --threads 8` (full SELECT ~30 phút; smoke: thêm `--limit 60`).

**File của chu kỳ này** (chưa commit — working tree còn các thay đổi `en/`, `.github/`, `STRUCTURE.md`, `common/schema.py` không thuộc việc này, rà trước khi commit): `vi/evaluation/fn_source_coverage.py`, `vi/evaluation/topk_pool_eval.py` (chế độ `--extended` + `BigramContinuation`), `vi/data/syllable_inventory.py`, `tests/test_syllable_inventory.py`, báo cáo trong `runs/vi/gector_diagnosis/` (`fn_source_coverage.json`, `syllable_inventory.json` tại `data/vi/generated/`, `topk_ext_select.json`, `topk_ext_openk_select.json` + 2 smoke). Toàn repo 358 test pass ở cuối chu kỳ.

## Bước 0 xong + Việc 1 lên Kaggle: wrapper tái lập khóa, tier tuyến tính đóng gói (2026-12-08)

**Bước 0 — xong.** Wrapper `vi/candidate_generators/gector_generator.py` tái lập đúng **482 TP / 290 FP / 1.185 FN** trên SELECT qua toàn bộ đường wrapper (đóng 1.393 dòng thành paragraph I.3 → export ứng viên → ghép `merge_sentence_spans` → VsecScorer), 0/1.393 row lệch so decoder khóa; decode trực tiếp cùng lúc cũng tái lập 482/290/1185. **Lỗi tìm thấy và đã sửa**: wrapper áp `normalize_generated` (I.4.3) lên đầu ra GECToR — phép gộp khoảng trắng trước dấu câu méo token (9 row, "người dân ." → "người dân.") và làm lệch còn 480/320/1187 (F1 38,91). Tagger mức token phải xuất đúng `" ".join(tokens)` nguyên văn; chuẩn hóa I.4.3 chỉ dành cho sinh văn tự do (bmd1905_generator giữ nguyên). Script kiểm chứng `vi/evaluation/verify_gector_wrapper.py`, báo cáo `runs/vi/gector_wrapper_check/report.json`; `decoder.json` cạnh checkpoint được sinh idempotent từ selection_lock.json và hash-check mỗi lượt chạy.

**Việc 1 — tier tuyến tính viết xong, lượt chấm full SELECT chuyển sang Kaggle.** `vi/evaluation/slot_selection.py`: pool vòng 0 đúng trần 72,35% (vị trí detect ≥ 0,05 có thẻ p ≥ 0,001) + nguồn quy tắc skeleton/confusion/edit1/copy_case (tái dùng `RuleCandidates`) + MLM PhoBERT mask-tại-slot (một forward/vị trí, cấp p cho ứng viên quy tắc) + n-gram tiếp nối, **cap theo điểm từng nguồn** (mỗi nguồn giữ top theo model_raw — edit1 từ ~68 xuống 3/vị trí; tag top-5, MLM top-5, insert top-3), KEEP luôn là ứng viên. Điểm = **w1·z(model) + z(PLL)**, z hoá trong pool của câu; ứng viên quy tắc mang model_raw = log p_MLM(tại slot) + log prior(bảng nhầm lẫn cặp VSEC train, sàn 1/tổng cặp) + log p_detect; thẻ GECToR dùng log p_thẻ, KEEP dùng log p_keep; kích hoạt sửa khi hơn KEEP một margin (fire trên mọi vị trí cùng lúc, vòng 0). Cổng PLL giữ top-4/vị trí theo model-margin (kèm thẻ tốt nhất). Quét w1 ∈ {0, 0,5, 1, 2, 4, 8} × margin ∈ {0…2}; guardrail câu sạch Wiki 43 câu cùng đường ống (bank PLL riêng), sàn bmd1905 27,74; **2 ablation plan I.7**: bỏ PLL, và PLL bằng BARTpho-syllable teacher-forced (ghim revision `36eee8b`, logp per-row từ logits — không dùng loss trung bình batch; riêng lược bỏ `<s>` khỏi labels). Smoke 60 câu nhất quán giữa repo và bundle (baseline 25/11/35; tier chọn w1=4/m=1,5 F1 50,51 vs 52,08 — smoke nhỏ, không khái quát).

Lượt SELECT full (bundle Kaggle GPU, nguồn kết quả đã tải về `results (8)/`) giữ đúng baseline khóa trên 1.393 câu: **482 TP / 290 FP / 1.185 FN, P 62,44% / R 28,91% / F₁ 39,52%**. Pool gồm 1.923 vị trí, 165.453 ứng viên quy tắc trước cap và 7.692 ứng viên sống sót sau cap; tầng chọn quét 6 trọng số × 7 margin. Cấu hình được chọn theo guardrail: **w1=4, margin=0,75, PLL bật**, 1.003 vị trí sửa; SELECT **560 TP / 443 FP / 1.107 FN, P 55,83% / R 33,59% / F₁ 41,95%**, tăng **2,42 điểm F₁** so lượt khóa và cao hơn bmd1905 zero-shot **27,74%**. Số câu Wiki sạch bị sửa là **1**, bằng ngưỡng khóa 1/43.

- Tốt nhất trong grid có PLL trước guardrail: w1=4, margin=0, F₁ **42,31%** (571/461/1.096); cấu hình được chọn ở margin 0,75 vẫn đạt F₁ 41,95% và giữ Wiki sạch ở mức cho phép.
- Ablation bỏ PLL đạt tối đa **40,91%** (w1=8, margin=0,25; 548/464/1.119), thấp hơn cấu hình PLL được chọn. Ablation dùng BARTpho làm PLL đạt tối đa **35,02%**; không thay PLL PhoBERT.
- Theo bucket ở cấu hình chọn: 438/482 lỗi vốn được sửa vẫn đúng (90,87%); nhóm thẻ gold dưới ngưỡng tăng từ 0 lên 81/209; nhóm chọn sai thẻ 39/392; nhóm chưa phát hiện 0/435; nhóm không biểu diễn được 2/149. Kết quả cải thiện recall chủ yếu đến từ mở rộng pool/tầng chọn, còn FN do chưa phát hiện vẫn là trần chính.
- Báo cáo đầy đủ, gồm grid/ablation và checksum: `results (8)/slot_selection_select.json`. Kiểm wrapper trong `results (8)/verify_wrapper/report.json`: 1.393/1.393 dòng khớp, 0 khác biệt; direct decode và wrapper đều **482/290/1.185**, F₁ 39,52%. Checkpoint/model hash: `e708c44d977ed52952dff2fdadb267eabce2d601539a93e1b5dd0996ff1e78f6`; SELECT hash: `246d0116baa42c82a65b2e691dd2ad37a42ac25d7491a2d8bc2f5bf4d1fb6920`.

Quy ước mới ghi vào **AGENTS.md** ("Long-Running Tasks and Kaggle Bundles"): việc đo/train dự kiến >1 giờ CPU phải tự đóng gói bằng `scripts/package_kaggle_bundle.py` chạy trên Kaggle, local chỉ giữ smoke `--limit`; `/kaggle/` đã vào .gitignore. Test mới `tests/test_slot_selection.py` + `tests/test_verify_gector_wrapper.py` (13 test, gồm regression chặn normalize trong wrapper); `test_vietnamese_pipeline` + `test_gector_experiment` 31 test pass.

## Mở k thật + n-gram tiếp nối: trần oracle vượt gate 70% (2026-12-05, CPU, không train)

Chạy lại `topk_pool_eval --extended` với `--tau-option 0,001` (mở k thật — lượt trước phát hiện tau_option vừa cắt danh sách thẻ trước khi lấy top-k vừa khóa vị trí khỏi pool) và nguồn mới `ngram_insert`: index bigram tiếp nối dựng từ target spelling_model train + wiki_expansion_train (train-only), top-20 hậu tố thường gặp của token neo tại mỗi vị trí nghi lỗi, lọc qua kho âm tiết, chèn sau neo theo đúng semantics slot thiếu. Báo cáo `runs/vi/gector_diagnosis/topk_ext_openk_select.json`; baseline tái lập đúng hợp đồng (P 62,44 / R 28,91 / F1 39,52).

- Vị trí nghi lỗi 1.592 → **1.923** (+331 vị trí có detect ≥ 0,05 nhưng trước đó không thẻ nào đạt p 0,01). Trần hợp nhất 67,19% → **72,35% (1.206/1.667) — vượt gate 70% → quyết định "tier3"**: theo đúng tiêu chí tài liệu, triển khai tầng chọn mức slot theo I.6, đo recall/F₁ thực + câu sạch bị sửa trên SELECT.
- Theo nguồn: edit1 **63,53%** (đơn mạnh nhất), skeleton 51,71%, thẻ top-k 44,63% (vẫn k-invariant tới p 0,001 — gold nhóm C ngoài top-5 xếp dưới hạng 20 hoặc dưới p 0,001, chỉ quy tắc với tới), confusion 43,97%, MLM thay k=20 39,59%, n-gram chèn 0,42% (7 slot — SELECT có rất ít slot thiếu), copy hoa/thường 0.
- Theo bucket: **nhóm D phủ đủ 209/209**, nhóm C 349/392 (89%), nhóm A 81/149 (còn lại dưới trigger hoặc từ mượn ngoài dải quy tắc), nhóm B 98/435 — 337 slot B thiếu đúng dải detect < 0,05, chỉ lượt train nhiễu 2 seed gỡ được.
- 242.080 ứng viên trên 1.923 vị trí; edit1 chiếm 130.782 (~68/vị trí) — khi ghép tầng chọn phải cap theo điểm từng nguồn, không đưa toàn bộ vào pool.

Kết luận bước 1 của `fill_fix_candidates.md` đóng: pool đại diện được 72,35% gold slot — đủ để xây tầng chọn. Việc kế tiếp: tầng chọn mức slot bản tuyến tính (`w1·z(model) + z(PLL)`, quét w1/margin trên SELECT + guardrail câu sạch wiki và bmd1905, hai ablation đếm hai lần theo plan I.7), song song lượt train nhiễu 2 seed cho bucket B — hai việc gỡ hai trần độc lập.

## Trần oracle pool mở rộng trên SELECT — bước 1 của fill_fix_candidates (2026-12-05, CPU, không train)

`vi/evaluation/topk_pool_eval.py` thêm chế độ `--extended` theo docs/vi/fill_fix_candidates.md mục 3: sinh ứng viên ngoài từ điển nhãn tại mỗi vị trí nghi lỗi (p_detect ≥ 0,05, vòng 0), checkpoint/decoder khóa giữ nguyên — baseline tái lập đúng hợp đồng (P 62,44 / R 28,91 / F1 39,52). Nguồn: thẻ top-k (k ∈ {5,10,20}, lọc p ≥ 0,01), cùng khung chữ, bảng nhầm lẫn 1.855 cặp + cặp phụ âm chuẩn, cách 1 ký tự, copy hoa/thường — lọc qua kho âm tiết 28.002, gắn lại dấu câu mép + khối hoa; MLM PhoBERT mask-tại-slot (k ∈ {5,10,20}) dùng cho cả thay và chèn. Trần chấm bằng đúng `_match_vsec_edits` của scorer khóa: 179.733 ứng viên trên 1.592 vị trí nghi lỗi. Báo cáo `runs/vi/gector_diagnosis/topk_ext_select.json`; smoke 60 câu `topk_ext_smoke60.json` (baseline 25/11/35 trùng smoke cũ, bucket map đúng).

| Nguồn | Trần slot (1.667 gold) |
|---|---:|
| Thẻ top-k — k=5 = k=10 = k=20 | 41,75% |
| Cùng khung chữ | 48,41% |
| Bảng nhầm lẫn | 41,57% |
| Cách 1 ký tự | 59,51% |
| MLM thay — k=5 / k=20 | 25,43% / 36,95% |
| Quy tắc hợp nhất | 64,91% |
| **Hợp nhất mọi nguồn** | **67,19%** (1.120/1.667) |

- Trong cùng phương pháp đo của lượt này, thẻ top-5 đạt 41,75% (trigger detect + lọc p ≥ 0,01); nguồn ngoài từ điển nhãn cộng thêm **+25,4 điểm**. So mốc 55,25% của doc: mốc cũ đo không qua trigger, hai số không so thẳng được — số so sánh công bằng là cặp trong lượt.
- **"Mở k" hiện là giả**: k=5/10/20 cho kết quả trùng nhau vì tau_option 0,01 cắt danh sách thẻ trước khi lấy top-k. Mở thật phải hạ tau_option (0,001) — chính là prescription "mở k" của gate.
- Phần chưa phủ 547 slot: 375/435 nhóm B và phần lớn 82/149 nhóm A nằm ở vị trí **dưới ngưỡng trigger 0,05** — không nguồn ứng viên nào với tới; đúng chẩn đoán 329/432 slot B detect < 0,05. Trong tầm trigger chỉ còn thiếu 68 nhóm C, 9 nhóm D, 13 TP (gold đa token hoặc từ mượn ngoài dải quy tắc). MLM-chèn = 0 (SELECT không có slot chèn) và copy hoa/thường = 0 — đúng kỳ vọng.
- edit1 là nguồn đơn mạnh nhất (59,51%) nhưng đắt (107.774 ứng viên, ~68/vị trí) — khi ghép tầng chọn cần cap theo điểm, không đưa toàn bộ vào pool.

**Quyết định theo gate 60/70% của tài liệu: 67,19% → band 60–70% — "xét thêm nguồn (n-gram, mở k) trước khi làm tầng chọn".** Hai việc đo tiếp: (1) hạ tau_option 0,001 mở thật top-k thẻ; (2) nguồn n-gram tiếp nối (`vi/data/ngram_overlap.py`) cho slot thiếu. Trần cứng do trigger (~457 slot dưới 0,05) chỉ gỡ được bằng lượt train nhiễu 2 seed cho bucket B — giữ nguyên kế hoạch, hai việc gỡ hai tầng trần khác nhau. Toàn repo 358 test pass.

## Dựng kho âm tiết hợp lệ — việc 1 của tầng sinh ứng viên (2026-12-05, CPU, không train)

`vi/data/syllable_inventory.py` dựng kho âm tiết theo `docs/vi/fill_fix_candidates.md` mục 2.1, hai lớp: **attested** (token thật từ nguồn train-only đi qua ngữ pháp — vocab PhoBERT của checkpoint khóa, target spelling_model train, wiki_expansion_train, normalized ViLexNorm train; dev/SELECT không dùng làm nội dung) và **legal** (không gian sinh từ 28 phụ âm đầu × 186 vần không thanh × 6 dấu thanh theo quy tắc chính tả, mỗi mục mang cờ attested). Kho xuất tại `data/vi/generated/syllable_inventory.json` (gitignored, tái dựng bằng `python -X utf8 -m vi.data.syllable_inventory`; manifest nguồn + sha256 + độ phủ ghi trong file). Test `tests/test_syllable_inventory.py` 8 test; toàn repo **358 test pass**.

- Kho: **28.002 âm tiết hợp lệ, trong đó 5.694 attested**. Vị trí dấu thanh theo quy tắc nguyên âm chính (glide/đuôi trượt bỏ trước), cặp `ia/ua/ưa/uy` sinh cả hai vị trí (múa/lùa vs quý/lụy).
- Độ phủ trên chẩn đoán FN SELECT (đọc `select_error_analysis.json` chỉ để đo): **nhóm A 146/149 = 98,0%** — vượt rào 97% đã đặt; toàn FN 1.182/1.185 = 99,7%. Ba slot còn lại đều là từ nước ngoài (`axit.`, `wed → web` ×2) — đúng lớp "unseen thật" (53,5% của OOV test bmd) cần đầu sinh tự do.
- Vá vần bắt được bằng phép rà token-có-dấu-bị-từ-chối trên chính nguồn train-only: `ăn` (hạn/chặn/khăn), `oăn` (xoắn), `uang` (quảng), `uay` (quay), `uen` (quen), `uyt` (buýt), `uynh` (khuynh), `uơ` (quỡ), `uanh` (quạnh), họ `uă` (quặt/quẳng/quằn). Token còn bị từ chối đều đúng bị chặn: từ mượn (nitơ, kilômét), viết tắt (đc, nđ-cp), từ ghép gạch nối (vắc-xin), tên riêng chính tả đặc biệt (Đắk Lắk).

Quyết định: kho đủ chất lượng làm **bộ lọc tầng 2** và **nền cho bộ sinh nhiễu cặp chưa gặp** (mục 5 — permutation trên kho này thay vì lặp 1.855 cặp đã quan sát). Kế tiếp giữ thứ tự đã chốt: mở rộng `topk_pool_eval` với nguồn quy tắc a/b/c/f + k ∈ {5,10,20} đo trần hợp nhất trên SELECT (gate 60/70%), song song với nâng cấp `vsec_style_noise`.

## Đo độ phủ nguồn ứng viên quy tắc trên 1.185 slot bỏ sót SELECT (2026-12-05, CPU, không train)

Phân tích tĩnh từng slot FN trong `runs/vi/gector_select_diagnosis/select_error_analysis.json`, không chạy model: gold của từng slot đối chiếu với các nguồn ứng viên tầng 2 của [fill_fix_candidates.md](docs/vi/fill_fix_candidates.md) — copy hoa/thường, permutation thanh/dấu trên cùng khung chữ, cặp nhầm lẫn (bảng 1.855 cặp VSEC train + cặp phụ âm chuẩn ch/tr, s/x, d/gi/r, c/k/q, n/l, nh/ng), cách 1 ký tự, ghép/tách, teencode ViLexNorm, và biến thể dấu câu/hoa-thường của token đã có trong từ điển nhãn (2.893). Script `vi/evaluation/fn_source_coverage.py`, báo cáo `runs/vi/gector_diagnosis/fn_source_coverage.json`.

| Nhóm FN | n | Thẻ hiện có (kể cả tách dấu câu/hoa-thường) | Quy tắc sinh từ token nguồn | Cần sinh tự do |
|---|---:|---:|---:|---:|
| A · gold ngoài từ điển nhãn | 149 | 30 (20,1%) | 115 (77,2%) | 4 (2,7%) |
| B · detect < 0,2 | 435 | 424 (97,5%) | 11 | 0 |
| C · phát hiện, chọn sai thẻ | 392 | 387 (98,7%) | 4 | 1 |
| D · gold top-1, p_tag < 0,1 | 209 | 209 (100%) | 0 | 0 |

Toàn bộ 1.185 FN chỉ **5 slot (0,4%) thực sự cần đầu sinh tự do** (`trong → tròn`, `lên → nê`, `o → nghèo`, `nưỡng → ngưởng`, `Dường → Dường như`). Trần oracle pool mở rộng bằng nguồn quy tắc ước **≈ 63%** (905/1.667 của top-5 thẻ + 145 slot nhóm A) so với 55,25% hiện tại; dải detect 0,05–0,2 và nhóm C ngoài top-5 (331 slot ngoài top-10) là hai mỏ còn lại của trần.

Quyết định: sinh ứng viên quy tắc (a–f) + tầng chọn có cơ sở đo được; với slot **sai** trên VSEC, MLM chỉ cần vai trò CHẤM trong pool, không cần sinh tự do — nguồn MLM top-k tại slot của fill_fix_candidates.md giữ làm dự phòng cho slot **thiếu** (chèn) và 5 slot còn lại. Bước 1 của tài liệu (đo trần chính xác bằng `topk_pool_eval` mở rộng, k ∈ {5,10,20} + nguồn quy tắc) vẫn phải chạy trước khi viết tầng chọn; nhóm B sâu (329/435 slot detect < 0,05, ngoài tầm hạ ngưỡng sinh ứng viên) giữ kế hoạch train lại nhiễu 2 seed.

## Kiểm tra dữ liệu đối chứng bmd1905-v2 (2026-12-05)

Đã tải `bmd1905/vi-error-correction-v2` ở revision `44476b93567061c440e952a69405de2631f4afe1` vào `data/vi/raw/vi-error-correction-v2/` và xác minh hai file theo mã băm công bố. Split gốc gồm 339.993 cặp train và 20.000 cặp test. Sau chuẩn hóa NFC và khoảng trắng, 834 dòng test có câu đích xuất hiện trong train, còn số câu nguồn trùng và số cặp nguồn–đích trùng đều bằng 0.

Trên mẫu 3.000 cặp train lấy bằng seed 42, converter GECToR dựng đúng 2.990 đích trong tối đa 5 vòng. Có 3 cặp cần chèn đầu câu và 7 cặp chưa hội tụ. Trong toàn mẫu, 2.966 cặp hội tụ và vừa 128 subword ở mọi vòng, so với 2.988 cặp ở 256. Quyết định dùng bộ này cho lượt đối chứng riêng, lấy dev từ train theo nhóm câu đích, giữ test gốc để chấm cùng bmd1905-v2 và báo thêm nhóm câu đích chưa xuất hiện trong train. Phép kiểm tra chưa huấn luyện mô hình. Báo cáo `runs/vi/bmd1905_v2_data_check/audit.json`. [Nguồn công bố](https://huggingface.co/datasets/bmd1905/vi-error-correction-v2)

### Kiểm tra nối CSV bmd1905-v2 vào trainer GECToR

Gói pilot ở `runs/vi/bmd1905_v2_pilot/prepared/` lấy toàn bộ mẫu từ CSV train, chia 256 train / 32 dev / 32 select theo câu đích và xuất 545 vòng train với 2.586 nhãn. Vòng train CPU chạy 3 bước cập nhật trên các mẫu train đã chuyển nhãn bằng encoder RoBERTa một lớp khởi tạo ngẫu nhiên. Loss hữu hạn và kiểm tra đóng/mở băng encoder đều đạt. Đạt yêu cầu kiểm tra luồng dữ liệu, chưa đo chất lượng sửa và chưa huấn luyện PhoBERT đầy đủ. Báo cáo `runs/vi/bmd1905_v2_pilot/smoke_report.json`.

### Đối chứng cùng train/test với bmd1905-v2

Chốt theo yêu cầu mới: dùng toàn bộ 339.993 dòng train của bmd1905-v2, chạy GECToR trên Kaggle GPU với 105.000 bước cập nhật cố định, rồi chấm cả hai checkpoint trên cùng 20.000 dòng test bằng SacreBLEU của notebook tác giả. Bộ chuẩn bị ở `vi/experiments/bmd1905_v2/` thêm vị trí chèn đầu câu và chia cửa sổ để giữ toàn bộ dòng. Bốn test của luồng mới qua. Smoke trainer mới đạt 3/3 bước với encoder nhỏ trên CPU và xác nhận trọng số encoder đổi sau khi mở băng. Giữ đường chạy riêng cho các lượt VSEC.

Đã xuất toàn bộ 339.993 dòng train thành 721.237 cửa sổ với 116.396 nhãn ở `runs/vi/bmd1905_v2_shared/prepared/`. Sau bước tiền xử lý BARTpho, mọi cặp dựng đúng đích, 464 cặp dùng căn chỉnh dự phòng và không có cửa sổ nào bị cắt subword trong encoder GECToR. Bản xuất có 5.747 vòng cần nhiều cửa sổ. Giữ manifest để đối chiếu khi dựng lại dữ liệu trên Kaggle. Bộ kiểm thử luồng mới đạt 5 test, gồm kiểm tra ghép đầu ra qua cửa sổ và chèn ở đầu câu. [Manifest dữ liệu](runs/vi/bmd1905_v2_shared/prepared/manifest.json)

Đã kiểm tra khôi phục checkpoint trên tập train giả lập với encoder nhỏ trên CPU. Lượt chạy liền 4 bước và lượt dừng ở bước 2 rồi chạy tiếp đến bước 4 cho kết quả trùng từng phần tử ở cả 27 tensor trọng số. Checkpoint thử nằm ở `runs/vi/bmd1905_v2_shared/resume_verified_81be43357512412cbfa3495a18eb014f/`. Đã xác minh checksum hai CSV trong gói `local/kaggle/gector/bmd1905_v2/` và biên dịch các ô code của notebook. Dùng gói này để chạy trên Kaggle. SacreBLEU trên test gốc sẽ có sau lượt GPU.

### Sửa lệch quy tắc giải mã BARTpho rồi dựng lại gói Kaggle (2026-12-05)

Phát hiện gói ZIP và dữ liệu chuẩn ở lượt trên còn dùng mã trước khi sửa: `batch_decode` không ghim `clean_up_tokenization_spaces` (transformers 5.x mặc định False, còn notebook gốc tác giả chạy 4.38.2 mặc định True), và lượt baseline đọc cấu hình sinh từ checkpoint thay vì ghim greedy `max_length=20` tính cả token mở đầu decoder. Mã đã sửa trong `vi/experiments/bmd1905_v2/` ghim cả hai cho khớp notebook gốc, thêm khóa `bart_clean_up_tokenization_spaces` vào manifest và trainer từ chối dữ liệu thiếu khóa này.

Dựng lại toàn bộ 339.993 dòng train bằng mã đã sửa: **721.037 cửa sổ, 116.557 nhãn, 463 dòng căn chỉnh dự phòng, 5.746 vòng nhiều cửa sổ**, `train_windows_sha256 = b5a46a01902b82c2dc6af5efa08be2c22066dc208440960e9ed7419848d022d5`. Bản dựng cũ (721.237 cửa sổ, 116.396 nhãn, sha `e0be40fe5d78359dc617ec96d58c41b3d659b8f3bd982f90149fa46c8f91df1a`) bị đào thải vì trainer mới không nhận. Bản dựng mới đã thay thế làm `runs/vi/bmd1905_v2_shared/prepared/` sau khi khớp sha, số dòng và số nhãn với manifest.

Dựng lại `local/kaggle/gector/bmd1905_v2/mrcheck_bmd1905_v2.zip` với 5 file mã đã sửa, README mới và `expected_dataset_manifest.json` từ manifest bản dựng mới; hai CSV, tài sản tokenizer, requirements và các module dùng chung giữ nguyên từng byte so với gói cũ. Gói mới đạt: mọi file mã khớp repo, manifest kỳ vọng khớp dữ liệu chuẩn, checksum hai CSV, 6/6 test chạy ngay trong bản extract `check-9c81e7a2f43b4d658c3f10aa819b4402/` và 4 ô code notebook biên dịch. Dọn thư mục staging bỏ dở và check cũ. Còn đúng một việc: lượt GPU 105.000 bước trên Kaggle rồi lấy `sacrebleu_test.json`.

Notebook bàn giao đổi cách chia batch từ micro 2 × tích lũy 16 sang micro 16 × tích lũy 2 cho bớt thời gian chờ trên Kaggle: batch hiệu dụng vẫn đúng 32 nên cold steps (22.533), lịch LR, seed và số cập nhật 105.000 không đổi; chưa có lượt Kaggle nào chạy nên không manifest nào bị phá.

Vì máy chỉ có Kaggle T4x2 và 105.000 bước fp32 ở đó quá dài, trainer thêm cờ `--fp16` (AMP cho GPU không có bf16) và notebook truyền cờ này; manifest ghi precision `fp16` nên mọi phiên resume phải cùng precision. Toàn bộ phần còn lại của protocol khóa giữ nguyên: 105.000 bước, batch hiệu dụng 32, seed 42, dữ liệu theo sha, bộ test gốc và SacreBLEU. Đã dựng lại gói ZIP với train.py mới, thay bản extract kiểm chứng bằng `check-f6a91c04be8c4d0daaef03a2b31e4f1a/` (mã khớp repo từng byte, 6/6 test, `--fp16` đăng ký). Checkpoint dở của cấu hình cũ (nếu từng chạy trên Kaggle) bỏ và chạy lại từ đầu vì manifest từ chối resume khác cấu hình. Nếu sau ~10 phút đầu tốc độ vẫn chậm hơn 2 bước/giây, phương án dự phòng là giảm ngân sách cập nhật cố định thành một số nhỏ hơn (đổi kèm khóa step trong `evaluate.py`) — chỉ làm khi đo thấy thật sự cần.

Đối chiếu metadata checkpoint bmd gốc (revision `a3d342348d39d87622aa58aabd07de38ade8c17b`) và notebook gốc tác giả với protocol đã ghim: config.json ghi `transformers_version 4.38.2`, `vocab_size 40030`, `tokenizer_class BartphoTokenizer`, không có `generation_config.json` và không khóa generation nào → lượt chấm của notebook gốc dùng mặc định 4.38.2 là greedy `max_length=20` tính cả token mở đầu decoder, đúng tham số `evaluate.py` ghim. Ô chấm điểm của notebook gọi `batch_decode(skip_special_tokens=True)` dưới 4.38.2 (mặc định `clean_up_tokenization_spaces=True`) rồi strip và tính sacrebleu corpus — trùng khớp `protocol.py`. Tệp `sentencepiece.bpe.model` (sha256 `cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865`) và `dict.txt` (sha256 `4af19721ccc7a2bf2ef9fa63344377659e5b7a2652b764bc964edd8ed86827ae`) của checkpoint khớp từng byte với snapshot assets trong gói; nạp tokenizer từ assets ra đúng 40.030 token và id bos/pad/eos 0/1/2 như config. `model.safetensors` có mặt ở revision đó nên `use_safetensors=True` dùng được. Metadata bmd chỉ điều khiển nhánh baseline; nhánh GECToR dùng PhoBERT theo manifest riêng, hai nhánh chỉ chung tokenizer BARTpho, tập test và quy tắc dựng references.

### Đo trần nhãn ngoài từ điển trên test bmd1905-v2 (2026-12-05, CPU, không train)

Chạy đúng luồng teacher của `prepare.py` (BARTpho round-trip 512, `edit_rounds`) trên 20.000 dòng test rồi đối chiếu từng nhãn gold với từ điển 116.557 nhãn của lượt đối chứng: 429 dòng nguồn trùng đích sau BARTpho, 19.571 dòng cần chỉnh sửa trong 41.560 vòng gold. **2.933 dòng (14,99% số dòng cần sửa) chứa ít nhất một nhãn ngoài từ điển**, tổng 3.833 nhãn thiếu (3.768 duy nhất, ~1,3 nhãn mỗi dòng chịu ảnh hưởng). Phân loại 3.833 nhãn thiếu: **53,5% token đích chưa gặp anywhere** (danh từ riêng, từ nước ngoài: `(Dynamo`, `Unicode`, `didnt`), **38,8% là biến thể gắn dấu câu của token đã có trong từ điển** (`Christie.`, `Tôi?`, `ABC...`), **5,8% có trong nguồn khác hoa/thường**, **1,9% có sẵn đúng từng ký tự trong nguồn**. Nghĩa là ~46% nhãn OOV xử lý được bằng redesign (tách dấu câu khỏi token nhãn, copy nguồn chuẩn hóa hoa/thường), còn ~54% chỉ giải được bằng đầu sinh tự do như seq2seq. Từ điển APPEND toàn một token, không có nhãn APPEND nhiều token.

Quyết định: **không đổi từ điển hay kiến trúc trước lượt GPU** — lượt đối chứng phải giữ đúng model đã định để biết mức hiện tại; ảnh hưởng lên SacreBLEU corpus bị chặn bởi số n-gram hiếm, chờ số thực để định lượng. Sau lượt GPU, độ ưu tiên theo chẩn đoán VSEC SELECT vẫn là detect (+25,9 recall) và xếp hạng thẻ (+31,2) trước độ phủ từ điển (+8,9); nếu sửa từ điển thì theo hướng tách dấu câu + copy nguồn, không phình bằng corpus ngoài vì đầu labeling tăng tuyến tính theo số nhãn (hiện ~89,6 triệu tham số cho 116.557 nhãn).

## Kiểm tra sau khi chuyển cấu trúc repo (2026-12-04)

Run A trên fixture `data/vi/benchmarks/sample_paragraphs.jsonl` giữ nguyên 16/16 đoạn, 35 câu, toàn bộ bất biến đạt. Đầu ra ở `runs/vi/layout_smoke_568456ee493249a49340ff8b2428ac75/run_a/`. Cùng lượt kiểm tra, lệnh chuẩn bị GECToR xuất được cặp câu, tag, vocab và manifest vào thư mục `gector_data/` cạnh `run_a/`. Khóa dữ liệu Việt khớp 16/16 checksum. Dùng cấu trúc mới cho các lượt chạy kế tiếp. [Bản đồ đường dẫn](STRUCTURE.md#đường-dẫn-đã-chuyển)

Bản dựng W&I+LOCNESS từ đường dẫn mới ở `runs/en/layout_check_5f23449962a54d2fa981bdfde0af506b/` khớp byte với cả bốn file đoạn văn và đáp án TUNE/FINAL trong `data/en/processed/`. Checkpoint GECToR đã chọn cùng tokenizer khớp 5/5 checksum, cặp câu và tag khớp 6/6 checksum trong khóa SELECT. Bộ kiểm thử toàn repo đạt 344 test.

---

## Chẩn đoán slot bỏ sót SELECT — Bước 1/2/3 (2026-12-03, không train lại)

Script `vi/evaluation/missed_slot_diagnosis.py` chấm lại checkpoint khóa bằng đúng ngưỡng đã khóa (CPU local tái lập đủ 482 TP / 1185 FN / 1667 slot). Báo cáo: `runs/vi/gector_diagnosis/keep_0p5_select.json`.

**Phân 4 nhóm 1.185 slot bị bỏ sót** (tổng 1.667 slot gold, recall 28,91%):

| Nhóm | Số slot | % slot bỏ sót | Nếu sửa hết (+điểm recall) |
|---|---:|---:|---:|
| A · không biểu diễn được (gold ngoài vocab đích) | 149 | 12,6% | +8,9 |
| B · không phát hiện (p_detect < 0,2) | 432 | 36,5% | +25,9 |
| C · phát hiện nhưng chọn sai thẻ (gold ≠ top-1) | 520 | 43,9% | +31,2 |
| D · gold là top-1 nhưng p_tag < 0,1 | 81 | 6,8% | +4,9 |

- Chi tiết dải: B có 329/432 slot với p_detect < 0,05 (đầu detect không thấy, không phải sát ngưỡng); D có 41 slot p < 0,05 và 40 slot 0,05–0,1 (τ_t=0,05 chỉ đền ~40); C chia 136 slot gold-trong-top-5 và 384 slot ngoài top-5 (rank gold: 331 ngoài top-10) — chọn sai thẻ chủ yếu là bài toán xếp hạng, không phải ngưỡng.
- **Cặp đã gặp/chưa gặp trong train** (việc đã hẹn, đúng `seen_pairs` hợp đồng FINAL): recall cặp đã gặp **47,78%** (442/925) so với cặp chưa gặp **5,39%** (40/742). Trên khung sửa-đổi (FP gán theo cặp nguồn→dự đoán): F1 đã gặp 0,6225 (P 89,3%) so với chưa gặp 0,0810 (P 16,3%). Nhóm A hoàn toàn là cặp chưa gặp; C lệch nặng về chưa gặp (335/520).
- **Trần pool** từ điểm vòng 0: nhận top-1 bỏ mọi cổng → recall 41,3%; nhận top-5 non-KEEP → recall **55,25%** (+26,3 điểm so với 28,91%) — dư địa cho tầng chọn.

**Bước 2a — chuẩn hoá kiểu PhoBERT: đo rồi bỏ qua theo quy tắc.** Map chuẩn dựng trực tiếp từ vocab PhoBERT (kiểu cũ: hoá, khoá, xoá, khoẻ — dạng "hóa/khóa/xóa" không hề có trong vocab). Trên dữ liệu dự án chỉ **0,42% (train) / 0,49% (dev) / 0,57% (select)** token đổi (NFC chỉ 0,05%), 37/2.893 nhãn đích đổi. Gần bằng 0 → không tốn lượt train riêng. Báo cáo: `runs/vi/gector_diagnosis/normalization_measure.json`, script `vi/data/measure_normalization.py`.

**Bước 2b — nhiễu kiểu VSEC từ bảng nhầm lẫn train (đã sinh, chờ huấn luyện).** `vi/data/vsec_style_noise.py`: bảng 1.855 cặp nhầm lẫn trên 901 âm tiết, chỉ từ phần train 60% của VSEC TUNE; sinh **8.753 cặp nhiễu** (2.811 câu target VSEC train + 5.970 câu wiki expansion train-only, đã lọc trùng dev/SELECT) với 8,13% slot, ba phép replace/lặp/xoá mirror đúng semantics slot VSEC (slot xóa = token + space; slot thiếu = gold neo 2 token như `thỏa → thỏa mãn`). Tập đối chứng gồm 24.658 câu train và giữ nguyên từng byte của dev và SELECT. Converter cho **vocab 3.613 đích (2.893 cũ)**, **26.783 mẫu vòng (18.015 cũ)**, phủ token phải sinh SELECT 91,99% (90,83% cũ). Lượt đó có 10 test pass.

**Thiết lập 2 cấu hình × 2 seed.** Baseline giữ nguyên dữ liệu khóa. Bản VSEC dùng tập đối chứng trên cùng cấu hình `keep_0p5` với seed 42 và 7, chấm bằng `calibrate` cùng guardrail bmd1905 của lượt khóa. Ước ~16 phút/lượt baseline và ~25 phút/lượt VSEC. [Lệnh chuẩn bị dữ liệu](docs/vi/spelling_model_architecture.md#chuẩn-bị-dữ-liệu-đối-chứng-nhiễu-vsec)

**Bước 3 — pool top-k + tầng chọn (đang đo trên CPU).** `vi/evaluation/topk_pool_eval.py`: baseline khóa 5 vòng, pool top-k vòng 0, trần oracle, frontier ngưỡng, và tầng chọn thu nhỏ `w1·z(model) + z(pll)` theo plan I.6 (PLL Salazar PhoBERT gốc, cổng model lỏng trước khi PLL xếp hạng). Kết quả ghi bổ sung khi chạy xong.

---

## Kết quả gần nhất — GECToR GO cho VSEC FINAL

Hai lượt đối chứng `gector_followup` chạy đủ 10 epoch trên Kaggle, cùng seed 42, microbatch 16 và tích lũy gradient 2. Mỗi lượt mất khoảng 16 phút, VRAM đỉnh 3,18 GiB. Báo cáo lưu trong `gector_followup/experiment_report.json`.

| Lượt chạy | Epoch tốt nhất | Edit-F₁ VSEC dev | Gold top-5 non-KEEP | Edit-F₁ SELECT | Câu Wiki sạch bị sửa |
|---|---:|---:|---:|---:|---:|
| GECToR `KEEP=1,0` | 10 | 26,56% | 58,58% | 38,83% | 1/43 |
| **GECToR `KEEP=0,5`** | **8** | **27,75%** | **60,39% (904/1.497)** | **39,52%** | **1/43** |
| bmd1905 zero-shot | — | — | — | 27,74% | 12/43 |

- **Checkpoint chọn bằng dev.** Bản `KEEP=0,5` hơn đối chứng 1,19 điểm F₁ dev. Epoch 10 bằng epoch 8 về F₁ và số câu sạch bị sửa, nên giữ epoch 8. Lượt 3 epoch trước đó đạt F₁ dev 6,88%. Thông số nằm trong `gector_followup/keep_0p5/manifest.json`.
- **Cấu hình TUNE đã khóa.** Dùng `keep_0p5/model.pt`, decoder `non_keep`, detect 0,2, tag 0,1, tối đa 5 vòng, tắt mask tag 0 mẫu. Trên 1.393 câu SELECT, precision đạt 62,44%, recall 28,91% và 340 câu khớp gold chính. F₁ cao hơn bmd1905 11,78 điểm. Khóa được lưu trong `gector_followup/selection_lock.json`.
- Đã đối chiếu checksum của checkpoint, tokenizer, dữ liệu train/dev/select và code với manifest khóa. Kết quả hiện ở giai đoạn TUNE. **VSEC FINAL còn chờ chạy đúng một lần** với cấu hình đã khóa.

### Chẩn đoán bỏ sót trên VSEC SELECT

Chạy lại checkpoint `keep_0p5` epoch 8 trên CPU, tái lập 482 TP, 290 FP và 1.185 FN của decoder khóa. Báo cáo từng slot bị bỏ sót nằm trong `runs/vi/gector_select_diagnosis/select_error_analysis.json`.

| Cặp sai→đúng trong train | Slot gold | TP | FP | Recall | Edit-F₁ |
|---|---:|---:|---:|---:|---:|
| Đã gặp | 925 | 442 | 60 | 47,78% | 61,95% |
| Chưa gặp | 742 | 40 | 230 | 5,39% | 7,91% |

TP và FN được xếp theo việc có ít nhất một gold hợp lệ đã xuất hiện trong cặp train. FP được xếp theo cặp token thực tế mà model sửa sai, từ cùng căn chỉnh với scorer chính.

| Lý do bỏ sót | Toàn bộ FN | FN cặp chưa gặp |
|---|---:|---:|
| Từ điển thẻ không sinh được token đích cần cho slot | 149 | 149 |
| Detect dưới 0,2 | 435 | 194 |
| Phát hiện nhưng chọn sai thẻ | 392 | 280 |
| Thẻ gold có trong top-5 nhưng xác suất dưới 0,1 | 209 | 79 |

Trong cả 149 slot thiếu độ phủ, mỗi gold hợp lệ cần ít nhất một token ngoài từ điển với số lần xuất hiện nhiều hơn trong span nguồn. Trong nhóm chọn sai thẻ, 384 slot nằm ngoài top-5 và 8 slot có thẻ gold đủ ngưỡng nhưng xếp dưới top-1. Chẩn đoán theo đường sửa riêng của từng slot, dùng các trạng thái sửa gold trung gian cho lỗi nhiều vòng.

- **Pool top-k.** Trên cùng 1.667 slot, ứng viên một thẻ ở vòng đầu phủ 474 slot với top-3 hoặc top-5 và ngưỡng khóa. Trong 1.185 FN, chỉ 8 slot có ứng viên như vậy (5 chưa gặp). Top-5 bỏ cả hai ngưỡng phủ 905 slot, gồm 435 FN. Đây là độ phủ ứng viên theo gold, chưa chạy tầng chọn PLL hoặc đo F₁ của pool.
- **Chuẩn hóa.** NFC và quy tắc chuyển vị dấu thanh của VinAI làm đổi 1.527/333.320 token đầu vào train (0,46%) và 205/42.069 token đầu vào SELECT (0,49%). Hoãn train riêng cho chuẩn hóa dấu. [Quy tắc VinAI](https://raw.githubusercontent.com/VinAIResearch/BARTpho/main/VietnameseToneNormalization.md)
- **Quyết định.** Thử top-3 với ngưỡng sinh ứng viên riêng trên TUNE và đo lại số câu sạch bị sửa sau tầng chọn. Nếu chạy đối chứng dữ liệu, ưu tiên nhiễu tổng hợp từ thống kê của VSEC train 60% và dùng cùng hai seed cho baseline và cấu hình mới. Chỉ dùng dev để chọn checkpoint và SELECT để so sánh. FINAL còn nguyên trạng. Thiết kế chi tiết mở rộng nguồn ứng viên (MLM mask-tại-slot, bảng nhầm lẫn, copy nguồn) và tiêu chí go/no-go theo trần oracle nằm trong [Hướng điền từ + sửa từ lỗi](docs/vi/fill_fix_candidates.md).

## 1. Kiến trúc mô hình — ĐÃ CHỐT (2026-12-01)

| Thành phần | Mô hình | Vai trò |
|---|---|---|
| Bề mặt (spelling) — chuyên sâu | **GECToR-PhoBERT** (hai đầu detect và `KEEP/REPLACE/DELETE/APPEND`) | Nguồn ứng viên chính tả. Lượt đầu dùng `spelling_tags/` với âm tiết thô và `punct_mode=keep` |
| Bề mặt (spelling) — thứ nhất | `bmd1905/vietnamese-correction-v2` — nền **BARTpho-syllable** (kiến trúc mBART-large ~400M, đã verify), zero-shot | gen_source bề mặt; **điểm warm-start cho LoRA ngữ pháp** |
| Ngữ pháp | **LoRA r=16 warm-start từ bmd1905** trên corpus 19.426 cặp | gen_source ngữ pháp; full FT nếu underfit, train từ đầu BARTpho/ViT5 là nấc rơi cuối |
| Trôi chảy | PhoBERT-base pseudo-perplexity (Salazar 2020) | `pll_tok`, rerank + sàn cảnh báo sửa oan |
| Tầng chọn | DP cấp đoạn trên pool ứng viên | đóng góp chính của dự án |

bmd1905 zero-shot và LoRA ngữ pháp dùng chung nền BARTpho-syllable. Run B đo tỷ lệ ứng viên trùng nhau giữa hai nguồn. Với GECToR, dev theo dõi checkpoint, select dùng cho hiệu chỉnh và go/no-go. FINAL ghi điều kiện huấn luyện của từng nguồn và tách cặp sai→đúng đã gặp/chưa gặp trong train. Chọn `w₁, w₂, τ` trên paragraph TUNE Wiki.

## 2. Dữ liệu — ĐÃ KHÓA sha256 (`data/vi/benchmarks/split_lock.json`, revision 2026-12-01, verify 16/16 OK)

| Nguồn | Số liệu | Vai trò |
|---|---|---|
| VSEC | 9.341 câu / 11.202 slot (10.874 thay thế + 328 xóa + 34 gold_alts); TUNE 4.671 / FINAL 4.670 | train GECToR (60/10/30 từ TUNE) + đo slot-level trên FINAL (I.8); **36% cặp unique / 58,1% slot FINAL trùng TUNE → bắt buộc tách seen/unseen khi báo cáo** |
| ViLexNorm | 10.467 cặp; TUNE 1.050 / FINAL 1.045; **train 8.372 cặp (`raw/vilexnorm/train.csv`) đã vào spelling_model → train GECToR** | đo chuẩn hóa từ (word-level P/R/F₁); train GECToR học teencode thật |
| wiki_grammar | train 654 / tune 730 / final 857 (694 seen + 163 holdout G4/G5) | nhiễu tổng hợp ngữ pháp; seen G1, G2, G3, G6a, G6b; G6b chủ đạo đúng phân bố VGEC |
| paragraphs | 16.847 / tune 8.363 / final 8.484 | schema I.3, kèm noise_slots; paragraph TUNE là nơi chọn `w₁, w₂, τ` |
| Corpus fine-tune | **19.426 cặp**: G6b 3.094+2.419 win, clean 5.548, G3 1.087+1.163, G6a 451+267 (cap 12%), G1 650+672, G2 308+404, keep_prep 60, spell ~1.100×3 | train LoRA ngữ pháp (đã khóa, không thêm dữ liệu) |
| Wiki expansion | fetch 9.470 → kept 3.746 (2.856 bài, đã lọc n-gram 8) | train-only |
| VGEC probe | **decision 228 / locked 229** (stratified theo nhãn, seed 42) | decision: đo zero-shot, go/no-go; locked: **chỉ chấm đúng 1 lần** trong báo cáo cuối |
| **spelling_model/** | train 15.905 / dev 1.040 / select 1.393 cặp | Nguồn cặp câu gốc, checksum ghi trong README |
| **spelling_tags/** | train 18.020 / dev 1.128 / select 1.404 mẫu theo vòng | Bản `keep` đã kiểm. Trainer lấy 18.015 mẫu train hội tụ và theo dõi 898 câu dev sau lọc Wiki trùng câu đích |
| **grammar_model/** | train 19.426 | **task grammar đã gom xong** — copy byte-đồng nhất corpus cho pipeline bmd1905 |

Kiểm chứng gần nhất: shortcut G6a 260:1 → 9:1; họ G6 45,6% → 32,1%; dính chữ G6b 3.140 → 0; parity Python↔Node 9.688/9.688 khớp.

## 3. Code

**Đã triển khai và kiểm tra**

- `vi/data/` — đầy đủ + test: `vsec_loader`, `vilexnorm_loader`, `vgec_loader` (+`split_vgec_probe`), `grammar_noise` (G1–G6b, cap, keep_prep), `wiki_noise`, `ngram_overlap`
- `vi/data/spelling_dataset.py` — gom dữ liệu 2 task: VSEC 60/10/30 stratified + rebuild target + trộn 4 nguồn + copy corpus (chạy được, tái lập)
- `vi/ner_extractor.py` (9,7KB)
- `vi/data/gector_tags.py` đã xuất đầy đủ từng vòng. Đã đối chiếu mọi bản ghi `keep` và `split` với converter và áp lại nhãn theo từng câu. Bản xuất đánh dấu một cặp ViLexNorm lệch nội dung `converged=false`.
- `vi/finetune/train_gector.py`, `vi/evaluation/calibrate_gector.py`, `vi/evaluation/slot_metrics.py` và baseline `vi/candidate_generators/bmd1905_generator.py` đã chạy qua hai lượt đối chứng và SELECT trên Kaggle.
- `vi/evaluation/gector_experiment.py` điều phối `tune`, ghi manifest khóa khi đạt GO và cung cấp lệnh FINAL có kiểm checksum.
- Bộ test dữ liệu, trainer và luồng đối chứng gần nhất **72 test pass**.
- Tài liệu thiết kế và luồng dữ liệu của nhánh Việt nằm trong `docs/vi/`.

**Các phần còn phải viết**

- `common/` toàn bộ (splitter, pool, scoring, selection, constraints, term_normalizer, manifest, run_template, invariants, schema, evaluation, cross_sentence_flags...)
- Track spelling còn wrapper `vi/candidate_generators/gector_generator.py` để đưa cấu hình đã khóa vào pool. Pipeline, fluency scorer, embedding model, trainer LoRA và các probe còn ở dạng stub.
- `scripts/` và `api/`; 5 test file common (merger, schema, scoring, selection, splitter) cũng 0 byte

## 4. Kỷ luật — KHÔNG được làm

1. `vgec_probe_locked.jsonl` (229 câu): không nhìn, không chấm trước khi mọi cấu hình khóa xong.
2. File trong `split_lock.json`: không sửa tay — sha256 sẽ vỡ.
3. FINAL: mỗi nguồn chạy đúng 1 lần với cấu hình khóa từ TUNE.
4. Train cập nhật trọng số, dev theo dõi checkpoint, select hiệu chỉnh ngưỡng và go/no-go. Tầng chọn lấy siêu tham số từ paragraph TUNE Wiki.
5. Chỉ stage file cần commit. Giữ checkpoint và tệp dữ liệu lớn ngoài commit.

## 5. Việc tiếp theo (theo thứ tự)

| # | Việc | Dấu hiệu xong |
|---|---|---|
| 1 | Viết `vi/evaluation/zero_shot_probe.py` (stub 0 byte) rồi probe bmd1905 trên **vgec_probe_decision 228**; jitter sbert/FastText 500 cặp | bảng zero-shot + đối chứng "checkpoint chính tả không đụng ngữ pháp" |
| 2 | **Xong** trainer GECToR và hai lượt đối chứng KEEP trên Kaggle | Checkpoint epoch 8 của `KEEP=0,5` đã chọn bằng dev |
| 3 | Viết trainer **LoRA warm-start bmd1905** dùng `data/vi/training/grammar_model/train.jsonl` | adapter + điểm dev |
| 4 | **Xong TUNE, GO.** Giữ manifest khóa để chấm VSEC FINAL đúng một lần. Bảng chính thức ba nguồn cần sẵn checkpoint LoRA cùng GECToR và bmd1905 | Bảng FINAL dùng cùng scorer và tách cặp sai→đúng đã gặp/chưa gặp |
| 5 | Viết `common/` (splitter → pool → selection) rồi run B; đo đa dạng + tỷ lệ trùng ứng viên bmd↔LoRA | bảng B |
| 6 | Tuần 3–4: run C (+ 2 ablation I.7 + ablation đổi LM PLL), D, Oracle; chọn `w₁, w₂, τ` trên paragraph TUNE; **bootstrap CI trước FINAL**; FINAL đúng 1 lần | bảng chính FINAL |

Track chính tả đã đạt GO. Giữ checkpoint và ngưỡng đã khóa cho lượt FINAL. [Đối chứng trọng số KEEP](docs/vi/spelling_model_architecture.md#14-đối-chứng-trọng-số-keep)
