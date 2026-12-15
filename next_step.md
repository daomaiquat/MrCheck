# Làm gì tiếp trong MrCheck

> Hai tài liệu bàn giao mô tả workspace `hong-quan` sau khi hợp nhất trên máy. Các lệnh và trạng thái triển khai trong tài liệu thuộc workspace đó.

Cập nhật ngày 04/12/2026 theo workspace `hong-quan`. Tài liệu này dùng để bàn giao việc code và kiểm thử cho hai nhóm. [Plan chung](plan_v2.md) quy định hợp đồng dữ liệu và cách đánh giá. [Bản đồ repo](STRUCTURE.md) chỉ vị trí các module.

| Hạng mục | Bàn giao cần có |
| --- | --- |
| Anh · Pipeline và đánh giá | Demo đã chạy trên CPU, bảng A/B/C/Oracle trên cùng bộ đoạn, hai đối chứng của Run C |
| Anh · GECToR tùy chọn | So sánh checkpoint tagger có sẵn với T5 trong giới hạn một ngày thiết lập |
| Việt 1 · Hoàn thiện chính tả | Wrapper GECToR đã khóa và bmd1905 zero-shot cùng trả ứng viên theo schema chung |
| Việt 2 · Thử LoRA ngữ pháp | So sánh zero-shot với LoRA và quyết định giữ hay dừng dựa trên lỗi thật |
| Việt 3 · Ghép và đánh giá | Pipeline đoạn văn, bảng B/C/D và Oracle trên TUNE, manifest khóa trước FINAL |

## Nhánh tiếng Anh

### Đã xác minh chạy đầu cuối

Đã chạy lại [EnglishPipeline.process_paragraph](https://github.com/daomaiquat/MrCheck/blob/65bf5936cb65cdc936baed7b6f15d6fdd3e5c824/en/pipeline.py) trên CPU ngày 04/12/2026. T5 sinh ứng viên theo câu, GPT‑2 chấm độ trôi chảy, MiniLM tính tương đồng, spaCy trích thực thể, sau đó tầng chọn ghép lại đoạn. Lượt chạy dùng T5 `vennify/t5-base-grammar-correction@9e4a09d`, GPT‑2 `openai-community/gpt2@607a30d`, MiniLM `1110a24` và `en_core_web_sm`. T5 và GPT‑2 đã có ở `runs/en/checkpoints/` trên máy đã chạy. Máy khác có thể nạp các revision tương ứng và truyền đường dẫn vào `T5Generator`, `FluencyScorer` và `EmbeddingModel`.

**Đầu vào**

> Anna go to the library every Saturday. Last week, she borrow three books about history. She plan to return them next Monday.

**Đầu ra pipeline mặc định**

> Anna and I go to the library every Saturday. Last week, she borrowed three books on history. She plan to return them next Monday.

T5 top‑1 đã đề xuất `goes`, `borrowed` và `plans`. Trong lượt chạy lại, bộ lọc loại `Anna goes ...` vì spaCy bỏ sót tên `Anna` trong câu này. Ứng viên `Anna and I ...` giữ nguyên danh sách thực thể mà spaCy nhận diện và được tầng chọn lấy. Pipeline giữ câu gốc ở câu 3. Đây là ca kiểm tra luồng xử lý và là fixture hồi quy cho bước lọc, xếp hạng.

### Đo chất lượng với checkpoint có sẵn

Giữ trọng số T5. Phép đo chính là so đầu ra với chú thích W&I+LOCNESS và đo phần thay đổi do tầng chọn. Repo có **4.573 đoạn TUNE** và **509 đoạn FINAL**. Báo cáo thử ngưỡng hiện lưu kết quả trên **20 đoạn TUNE**. [Thống kê dữ liệu](https://github.com/daomaiquat/MrCheck/blob/65bf5936cb65cdc936baed7b6f15d6fdd3e5c824/data/processed/en/build_stats.json) · [Lượt thử ngưỡng](https://github.com/daomaiquat/MrCheck/blob/65bf5936cb65cdc936baed7b6f15d6fdd3e5c824/data/processed/en/tune.threshold_results.json)

| Chỉ số | Cách đo |
| --- | --- |
| **Chất lượng sửa** | Dùng ERRANT đếm TP, FP, FN theo span và nội dung edit. Cộng số đếm trước khi tính precision, recall và F₀.₅ toàn tập. Báo thêm theo loại lỗi khi có đủ mẫu. |
| **Chất lượng phát hiện** | So vị trí edit dự đoán với vị trí được chú thích, rồi báo precision, recall riêng với chỉ số sửa đúng. |
| **Sửa oan** | Số câu sạch bị chỉnh chia cho số câu sạch đã đánh giá. Dùng nhóm câu sạch của TUNE để chọn ngưỡng và báo riêng LOCNESS theo split đã khóa. |
| **Giá trị của tập ứng viên** | Báo tỷ lệ có ít nhất một ứng viên khớp tham chiếu trong top‑K trên câu cần sửa, tỷ lệ câu có từ hai ứng viên khác nhau, và độ phủ trước/sau bộ lọc. |
| **Bảo toàn đầu vào** | Báo số ca mất tên, đổi số hoặc ngày, thay đổi số câu, và số đoạn bị loại vì lệch căn chỉnh. Ghi rõ mẫu số và lý do loại. |

1. **Chạy A, B, C và Oracle trên cùng tập đoạn.** A ghép nguyên văn để kiểm tách–ghép. B lấy top‑1 hợp lệ của T5 theo từng câu. C áp ràng buộc và xếp hạng theo điểm mô hình, điểm trôi chảy và margin so với câu gốc. Với Oracle theo câu, ưu tiên ứng viên khớp tham chiếu, rồi ưu tiên nhiều edit đúng và ít edit sai hơn. Báo độ phủ và điểm ERRANT của lựa chọn này. Báo thêm hai đối chứng của C khi bỏ điểm trôi chảy và khi bỏ lọc multiset. [Thang chạy](plan_v2.md#i7-thang-chạy-chuẩn-template--mỗi-nhánh-lắp-mô-hình-của-mình)
2. **Hoàn thiện bộ lọc và ghi điểm.** Dùng ca `Anna` để kiểm chứng câu sửa đúng qua bộ lọc khi tên vẫn có mặt theo biên từ. Kiểm riêng ứng viên thêm người tham gia, chẳng hạn `and I`. Dùng [bộ lọc chung](https://github.com/daomaiquat/MrCheck/blob/65bf5936cb65cdc936baed7b6f15d6fdd3e5c824/common/constraints.py) và [runner chọn câu](https://github.com/daomaiquat/MrCheck/blob/65bf5936cb65cdc936baed7b6f15d6fdd3e5c824/scripts/run_selection.py). Demo mặc định đang dùng điểm GPT‑2 trong `logp_tok` và đặt trọng số `pll_tok` bằng 0. Để chạy C theo plan, lưu riêng điểm sinh có điều kiện của T5 và điểm trôi chảy của GPT‑2, kể cả điểm câu gốc. Ghi rõ cách tính điểm GPT‑2 và chọn trọng số, margin cùng ngưỡng lọc trên TUNE.
3. **Lưu kết quả và khóa cấu hình.** Tái sử dụng [bộ chấm ERRANT](https://github.com/daomaiquat/MrCheck/blob/65bf5936cb65cdc936baed7b6f15d6fdd3e5c824/en/evaluation/errant_wrapper.py) và [script chấm](https://github.com/daomaiquat/MrCheck/blob/65bf5936cb65cdc936baed7b6f15d6fdd3e5c824/scripts/evaluate.py). Khi chạy đối chứng, giữ cùng danh sách `para_id`, báo ID thiếu hoặc lệch số câu, và so trên cùng tập có thể căn chỉnh. Lưu ứng viên, lựa chọn, đoạn đã sửa, bảng số đếm và manifest dưới `runs/en/<run>/`. Báo chênh lệch C so với B cùng khoảng tin cậy bootstrap ghép cặp theo bài nếu còn ánh xạ bài, theo đoạn nếu chỉ có khóa đoạn. Chạy FINAL một lượt sau khi khóa cấu hình.

Hoàn thành khi tái lập được demo, test hồi quy giữ được ứng viên `Anna goes ...` qua bước lọc và xử lý được ứng viên thêm chủ thể, có bảng TUNE A/B/C/Oracle và hai đối chứng C, kèm cấu hình đã khóa để chấm FINAL.

### Đề xuất thử GECToR tiếng Anh

Dùng checkpoint GECToR đã huấn luyện sẵn như một nguồn ứng viên tùy chọn. GECToR gán nhãn chỉnh sửa theo token, bổ sung kiểu sửa cục bộ bên cạnh đầu ra T5. Dành tối đa **một ngày cho setup** theo [mục E.2 và E.5](plan_v2.md#e2-mô-hình-và-checkpoint). Nếu quá thời gian, tiếp tục bảng một nguồn với T5 và ghi ngoại lệ theo plan. [Bài báo GECToR](https://aclanthology.org/2020.bea-1.16/)

- Điền adapter `en/candidate_generators/gector_tagger.py` để trả `CandidateRecord` với `gen_source="gector"`. Giữ chỉ số câu và văn bản gốc, lưu phiên bản checkpoint và tokenizer. Dùng chung bộ lọc, bộ chấm và cách ghép với T5.
- Trên TUNE, so **T5 top‑1 với GECToR top‑1** và **C(T5) với C(T5 + GECToR)**. Giữ cùng danh sách câu, tầng chọn và điều kiện chấm. Ghi ngân sách ứng viên, độ phủ top‑K, ERRANT F₀.₅, sửa oan và thời gian suy luận.
- Kiểm tra dữ liệu huấn luyện và tập chọn checkpoint của bản tải về. Bài báo GECToR dùng W&I+LOCNESS trong huấn luyện, trong khi [bộ dựng dữ liệu của repo](https://github.com/daomaiquat/MrCheck/blob/65bf5936cb65cdc936baed7b6f15d6fdd3e5c824/scripts/build_paragraphs.py) lấy TUNE từ `*.train.json` và FINAL từ `*.dev.json`. Nếu có giao nhau, ghi rõ đo trong miền hoặc giới hạn phép so sánh theo mức độ trùng.

## Nhánh tiếng Việt

### 1. Hoàn thiện chính tả và bàn giao hai nguồn ứng viên

**Đầu vào.** GECToR–PhoBERT `keep_0p5`, epoch 8, đã đạt GO trên 1.393 câu SELECT, với Edit‑F₁ **39,52%** so với **27,74%** của bmd1905 zero-shot. Trên mẫu Wiki sạch dùng trong lượt đối chứng, GECToR sửa 1/43 câu. Decoder đã khóa là `non_keep`, detect `0.2`, tag `0.1`, tối đa 5 vòng và `mask_zero_samples=false`. Bảng SELECT (tệp cục bộ) · Manifest khóa (tệp cục bộ)

Checkpoint và manifest nằm trong thư mục kết quả cục bộ. Nếu nhận bản results.zip (tệp cục bộ), giải nén vào `local/kaggle/exports/results/` để có `local/kaggle/exports/results/runs/vi/gector_followup/`. Giữ bộ trọng số, tokenizer và manifest đi cùng nhau khi bàn giao giữa máy. Dùng `vi/finetune/prepare_dataset.py` để chuẩn bị dữ liệu cho lượt chạy mới qua CLI.

1. **Viết `vi/candidate_generators/gector_generator.py`.** Tái sử dụng `load_tagger`, `BatchedTagger.decode` và `Thresholds` trong [mã hiệu chỉnh](https://github.com/daomaiquat/MrCheck/blob/3df5d0974528c488155afffeb94ab1a9bcb4a968/vi/evaluation/calibrate_gector.py) để gọi đúng decoder đã khóa. Giữ tokenizer và thứ tự nhãn đi kèm checkpoint. Nạp một lần cho cả lượt chạy, hỗ trợ CPU/GPU, và kiểm tra checksum của checkpoint cùng tokenizer theo manifest.
2. **Bọc bmd1905-v2 theo cùng giao diện.** Dùng [bộ sinh bmd1905](https://github.com/daomaiquat/MrCheck/blob/3df5d0974528c488155afffeb94ab1a9bcb4a968/vi/candidate_generators/bmd1905_generator.py) và revision `a3d342348d39d87622aa58aabd07de38ade8c17b` cho baseline đã ghi nhận. Bảo toàn chính sách xử lý câu vượt giới hạn token. Nếu sinh thêm top‑K, lưu riêng cấu hình beam, thứ hạng và chính sách cắt hoặc fallback. Hai nguồn trả `CandidateRecord` theo [schema chung](https://github.com/daomaiquat/MrCheck/blob/65bf5936cb65cdc936baed7b6f15d6fdd3e5c824/common/schema.py) với `para_id`, `sent_id`, `source_text`, `candidate_text` và `gen_source` nhất quán. Pool chung thêm câu gốc và xử lý ứng viên trùng.
3. **Kiểm chứng trên SELECT.** Đối chiếu đầu ra wrapper với decoder khóa trên cùng câu; khi tái lập toàn tập, đối chiếu **482 TP, 290 FP, 1.185 FN** theo [VsecScorer](https://github.com/daomaiquat/MrCheck/blob/3df5d0974528c488155afffeb94ab1a9bcb4a968/vi/evaluation/slot_metrics.py). Giữ test cho slot xóa, ứng viên giữ nguyên, câu dài và dấu tiếng Việt. Nếu thử mở rộng tập ứng viên, dùng [topk_pool_eval.py](https://github.com/daomaiquat/MrCheck/blob/3df5d0974528c488155afffeb94ab1a9bcb4a968/vi/evaluation/topk_pool_eval.py) trên SELECT và báo riêng độ phủ ứng viên, F₁ sau chọn và sửa oan. Hai lượt smoke hiện có 20 và 60 câu. Gói Kaggle nhiễu kiểu VSEC và đối chứng hai seed đã sẵn ở `local/kaggle/gector/seeds_v1/` khi cần chạy thêm.

Hoàn thành khi cùng một đoạn đầu vào sinh được ứng viên bmd1905 và GECToR theo schema chung, và đầu ra ở cấu hình GECToR đã khóa khớp lượt SELECT.

### 2. Thử LoRA ngữ pháp và quyết định GO hoặc dừng

**Dữ liệu và mốc.** [Corpus train](https://github.com/daomaiquat/MrCheck/blob/3df5d0974528c488155afffeb94ab1a9bcb4a968/data_vi/grammar_model/train.jsonl) có **19.426 cặp** với `text`, `target`, `template`, `para_id`, `sent_idx` và `origin`. Dùng [Wiki grammar TUNE](https://github.com/daomaiquat/MrCheck/blob/3df5d0974528c488155afffeb94ab1a9bcb4a968/data_vi/wiki_grammar_tune.jsonl) để theo dõi checkpoint và [VGEC decision](https://github.com/daomaiquat/MrCheck/blob/3df5d0974528c488155afffeb94ab1a9bcb4a968/data_vi/vgec_probe_decision.jsonl) **228 câu** để kiểm tra lỗi thật và quyết định. Probe cũ trên 20 câu tổng hợp cho kết quả bmd1905 giữ nguyên 20/20, khớp đáp án 0/20. [Probe tuần 1](https://github.com/daomaiquat/MrCheck/blob/203e64c212691c4a844c9a3acbce89cd5728bb5a/reports/vi/week1/probe.json)

1. **Đo baseline trên VGEC decision.** Chạy bmd1905-v2 giữ nguyên trọng số. Nạp các dòng probe thành `VGECRecord`, ghép dự đoán theo `para_id`, rồi gọi `score_vgec_probe(outputs, records)` với đúng thứ tự. Báo tỷ lệ câu lỗi khớp ít nhất một tham chiếu theo nhãn và tỷ lệ câu sạch bị đổi. Lưu phương án giải mã và chuẩn hóa để dùng lại cho LoRA. [Bộ chấm VGEC](https://github.com/daomaiquat/MrCheck/blob/3df5d0974528c488155afffeb94ab1a9bcb4a968/vi/data/vgec_loader.py)
2. **Điền trainer `vi/finetune/train_lora.py`.** Warm-start từ cùng checkpoint bmd1905-v2. Theo plan, bắt đầu bằng LoRA `r=16` trên T4 và chạy smoke test trước khi train đủ. Đọc `text → target` theo chuẩn NFC, mask padding của nhãn thành `-100` và thống kê số cặp bị cắt do giới hạn chiều dài. Dùng `rebuild_clean_text` từ [spelling_dataset.py](https://github.com/daomaiquat/MrCheck/blob/3df5d0974528c488155afffeb94ab1a9bcb4a968/vi/data/spelling_dataset.py) để dựng target từ slot khi chấm Wiki TUNE. Lưu adapter, tokenizer hoặc revision tokenizer, seed, checksum dữ liệu, tham số LoRA và cấu hình huấn luyện vào manifest. [Plan V.4](plan_v2.md)
3. **So trước và sau trên VGEC decision.** Chọn checkpoint bằng Wiki TUNE. So zero-shot và LoRA trên cùng 228 câu, cùng cách giải mã và chấm. Chốt trước mức sửa oan câu sạch chấp nhận được. Giữ LoRA làm nguồn ngữ pháp nếu có thêm câu lỗi thật được sửa đúng với mức sửa oan chấp nhận được. Nếu chỉ cải thiện trên lỗi tổng hợp hoặc quá thời hạn, giữ bảng zero-shot và tiếp tục với hai nguồn chính tả.
4. **Nếu GO, điền `vi/candidate_generators/bartpho_generator.py`** để nạp base và adapter cho suy luận. Ghi `gen_source` riêng cho LoRA và đo độ trùng ứng viên với bmd1905 zero-shot vì hai nguồn dùng cùng nền.

Hoàn thành khi có cặp báo cáo zero-shot/LoRA trên cùng VGEC decision, manifest lưu cấu hình và quyết định GO hoặc dừng có số liệu.

### 3. Ghép pipeline đoạn và đánh giá

#### Gói demo để ghép pipeline

Để bắt đầu ghép pipeline trên CPU, dùng một đoạn nhiều câu và ứng viên đã sinh từ **một checkpoint, top‑1**. Có thể dùng đoạn `demo_vi_six` trong fixture sẵn có. Lưu các tệp dưới đây, chẳng hạn trong `runs/vi/demo_handoff/`. [Fixture demo](data_vi/fixtures/demo_paragraphs.jsonl)

| Tệp | Nội dung |
| --- | --- |
| `paragraphs.jsonl` | Đoạn đầu vào UTF‑8 theo `ParagraphRecord`, kèm `para_id`, `text`, `sent_spans` và `noise_slots` nếu có. |
| `candidates.jsonl` | Một dòng `CandidateRecord` cho mỗi ứng viên. `sent_id` bắt đầu từ 0, `source_text` khớp chính xác với `text[start:end]` của câu, `gen_source` nhận diện nguồn. Điểm chưa có có thể để `null` hoặc bỏ trường. Pool tự thêm câu gốc ở mọi vị trí. |
| `manifest.json` | Phiên bản hoặc checksum checkpoint, tokenizer, mã nguồn và cấu hình giải mã đã dùng để xuất ứng viên. |

Ví dụ minh họa định dạng `paragraphs.jsonl` với hai câu.

```jsonl
{"para_id":"demo_vi_two","lang":"vi","split":"tune","origin":"demo_fixture","text":"Lan mua 2 quyển sắch.\nLan giữ hóa đơn.","sent_spans":[[0,21],[22,38]],"noise_slots":[{"pos":[16,20],"type":"spell","level":"A","template":"demo_typo","gold":"sách"}]}
```

Ví dụ `candidates.jsonl` tương ứng. Câu 0 có một ứng viên, câu 1 được giữ nguyên nhờ câu gốc trong pool.

```jsonl
{"para_id":"demo_vi_two","sent_id":0,"source_text":"Lan mua 2 quyển sắch.","candidate_text":"Lan mua 2 quyển sách.","gen_source":"gector","beam_rank":0}
```

Khi cập nhật checkpoint, đổi ngưỡng hoặc tăng top‑K, xuất lại ứng viên theo cùng schema JSONL và ghi revision, cấu hình mới trong manifest. Với cùng đoạn đầu vào, giữ `para_id`, `sent_id` và `source_text` để chạy lại cùng pipeline. Nếu đổi kiến trúc hoặc tokenizer, cập nhật adapter phía sinh ứng viên. Khi đưa nhiều nguồn hoặc nhiều bản checkpoint vào cùng pool, đặt `gen_source` riêng cho từng nguồn hoặc bản. [Schema JSONL](common/schema.py)

#### Các bước ghép và kiểm thử

1. **Chạy A trên fixture của repo.** Runner hiện có nhận `--run A` và trả `selection.jsonl`, `paragraphs_corrected.jsonl`, `summary.json`, `manifest.json`. Kỳ vọng `identity_passed` và `invariants_passed` bằng số đoạn. [Runner](scripts/run_experiment.py) · [Báo cáo Run A mẫu](reports/vi/week1/run_A_demo.json)

   ```powershell
   python -X utf8 -m scripts.run_experiment --run A --input data_vi/fixtures/demo_paragraphs.jsonl --output runs/vi/paragraph_demo_a
   ```

2. **Thêm đường chạy đọc ứng viên từ file trong `vi/pipeline.py`.** Dùng `read_jsonl(path, model)` để kiểm schema. Ghép ứng viên vào đoạn theo `para_id`, rồi dùng `sent_id` và span sẵn có để kiểm câu nguồn. Với đầu vào văn bản mới, chuẩn hóa NFC trước khi tách câu và tính span. Loại đầu ra rỗng hoặc tách thành nhiều câu, rồi tạo pool. Để lọc tên/số/ngày, lấy nhóm `ENTITY` và `NUM_DATE` từ `multiset_signature` của câu gốc và ứng viên, giữ cả các giá trị lặp khi điền `CandidateFeatures` theo khóa `(sent_id, candidate_text)`. Sau khi chọn, tạo một `SelectionItem` cho mỗi câu theo thứ tự, ghép bằng `merge_paragraph`, kiểm bằng `check_invariants` và trả `SelectionRecord` cùng đoạn đã sửa. [JSONL](common/jsonl.py) · [Pool](common/candidate_pool.py) · [NER Việt](vi/ner_extractor.py) · [Bộ lọc](common/constraints.py) · [Ghép đoạn](common/paragraph_merger.py) · [Bất biến](common/invariants.py)
3. **Làm Run B trước khi nối điểm.** Với từng nguồn, chọn ứng viên hợp lệ có `beam_rank` nhỏ nhất và giữ câu gốc khi hết ứng viên. Gói demo ở trên phải sửa `sắch` thành `sách`, giữ nguyên `Lan`, số `2`, câu thứ hai và dấu xuống dòng. Kiểm thêm ca ứng viên đổi `2` thành `3` bị loại, hai câu trùng nhau giữ đủ vị trí và ứng viên trùng được gộp trong pool. Đo độ phủ và độ trùng **theo nguồn từ dữ liệu trước khi gộp**, vì pool chung chỉ giữ một bản khi hai nguồn sinh cùng câu.

#### Sau khi demo chạy

| Bước | Việc và tiêu chí bàn giao |
| --- | --- |
| **B và Oracle** | Cố định danh sách `para_id` từ các đoạn có `origin` bắt đầu bằng `wiki_` trong `paragraphs_tune.jsonl`. Chạy B theo nguồn và Oracle chọn theo gold trên cùng tập ứng viên đã lưu, báo độ phủ trước/sau lọc. Giữ một danh sách đoạn chung cho các bảng so sánh và ghi rõ ID thiếu nếu có. [Tập TUNE](data_vi/paragraphs_tune.jsonl) |
| **C và đối chứng** | Nối PhoBERT PLL vào pipeline, có thể tái sử dụng phần chấm ở `topk_pool_eval.py`. Dùng `run_paragraph` làm mẫu luồng xử lý. Bộ chấm hiện tại chuẩn hóa cả pool theo câu. Với C, hiệu chỉnh điểm theo nguồn trên Wiki paragraph TUNE, tính điểm cho câu gốc và áp margin trước khi chọn. Chạy hai đối chứng bỏ PLL và bỏ lọc multiset, cùng đối chứng đổi LM chấm PLL khi pool có GECToR theo plan. [Luồng mẫu](common/run_template.py) · [PLL](vi/evaluation/topk_pool_eval.py) · [Thang chạy Việt](plan_v2.md#v5-thang-chạy-và-lịch-tuần) |
| **D, E/F** | Sau khi C ổn, thêm ứng viên thuật ngữ chuẩn vào pool của D để qua chung bước lọc/chọn. Chạy E/F nếu AUC và jitter đạt điều kiện trong plan. [Thuật ngữ](common/term_normalizer.py) · [Thang chạy Việt](plan_v2.md#v5-thang-chạy-và-lịch-tuần) |
| **Lưu bảng và khóa** | Lưu `candidates.jsonl`, `selection.jsonl`, `paragraphs_corrected.jsonl` và manifest dưới `runs/vi/<run>/`. Báo slot P/R/F₁ theo chính tả/ngữ pháp, tỷ lệ câu sạch bị sửa, số ứng viên bị loại theo lý do và số ca câu vượt giới hạn token. Khóa cấu hình trên TUNE rồi chấm một lượt cho mỗi cấu hình đã khóa. Dùng VSEC FINAL cho bảng chính tả có tách cặp đã gặp/chưa gặp, dùng VGEC locked **229 câu** cho lỗi thật và giữ nguyên checksum dữ liệu. [Khóa dữ liệu](data_vi/split_lock.json) |

**Tái lập lượt FINAL chính tả theo khóa cũ.** [Lệnh `gector_experiment final`](https://github.com/daomaiquat/MrCheck/blob/3df5d0974528c488155afffeb94ab1a9bcb4a968/vi/evaluation/gector_experiment.py) kiểm tra cả SHA‑256 code, dữ liệu, checkpoint, tokenizer và cài đặt chạy. Mã trong workspace đã thay đổi từ lúc tạo khóa. Bundle gốc (tệp cục bộ) đã được đối chiếu và chứa đủ **8/8 tệp code** khớp khóa. Dùng bản nguồn và môi trường tương ứng trong thư mục chạy riêng nếu tái lập khóa này. Giữ nguyên manifest cũ. Pipeline mới cần kiểm chứng TUNE và khóa riêng trước lượt FINAL của nó.

Hoàn thành khi có một demo Việt đầu cuối trên đoạn nhiều câu, bảng TUNE theo nguồn và cấu hình, test bảo toàn tên/số/khoảng trắng, cùng manifest trước khi chấm FINAL.

## Kiểm tra trước khi bàn giao

Chạy từ thư mục gốc, với Python 3.12 và môi trường của repo.

```powershell
python -X utf8 -m pytest -q tests/test_english_pipeline.py tests/test_schema.py tests/test_jsonl.py tests/test_run_template.py
python -X utf8 -m pytest -q tests/test_vi_data.py tests/test_gector_tags.py tests/test_train_gector.py tests/test_gector_experiment.py
```

Lưu đầu ra và manifest trong `runs/en/` hoặc `runs/vi/`, kèm revision, seed khi áp dụng, tập chấm, checkpoint và ngưỡng. Sau mỗi kết quả thí nghiệm mới, ghi đường dẫn, tập chấm, chỉ số chính và quyết định vào progress.md (tệp cục bộ) trước khi chuyển việc. Thay đổi `common/` hoặc hợp đồng JSONL cần review chéo theo `AGENTS.md`.
