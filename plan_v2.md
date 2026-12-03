# Rà soát lỗi đoạn văn bằng ứng dụng transformer có sẵn và tầng quyết định cấp đoạn

Kế hoạch chia ba phần để hai nhóm làm việc độc lập: **Phần I dùng chung** là hợp đồng giao diện giữa hai nhóm, ai cũng phải đọc; **Phần II tiếng Việt** và **Phần III tiếng Anh** tự chứa đủ dữ liệu, mô hình, lịch và rủi ro của nhánh mình. Hai nhánh giống nhau về kiến trúc, khác nhau về mô hình và dữ liệu; mọi quy ước đã chốt trong Phần I thì hai nhánh không được tự định nghĩa lại.

---

# PHẦN I — DÙNG CHUNG

## I.1. Mục tiêu và nguyên tắc

Đề bài: **ứng dụng của transformer trong việc rà soát lỗi chính tả, ngữ pháp, cấu trúc câu cho tiếng Việt và tiếng Anh.**

1. **Không dùng LLM.** Mọi thành phần mô hình là transformer cổ điển: seq2seq denoising (BARTpho, T5), encoder gán nhãn (GECToR), MLM scoring (PhoBERT, GPT-2), sentence embedding (SBERT). Không instruction model, không prompt hệ thống trong pipeline lẫn đánh giá.
2. **"Rà soát" đo theo hai mặt**: phát hiện (gắn cờ đúng chỗ) và sửa (sửa đúng nội dung), báo cáo riêng cho mọi lớp lỗi.
3. Hệ thống nhận **một đoạn đã đúng thứ tự câu**, lỗi nằm gọn trong từng câu, trả về **đoạn đã sửa, giữ thứ tự và nội dung**. Không huấn luyện mô hình sửa đoạn: checkpoint sửa câu là **bộ sinh ứng viên**, tầng quyết định cấp đoạn là **người chọn**. Đóng góp của dự án là tầng chọn, **dựa trên ràng buộc đếm được**.
4. Câu hỏi nghiên cứu: **tầng quyết định cấp đoạn có chọn bản sửa tốt hơn sửa từng câu độc lập không?** Câu hỏi có thể trả lời phủ định; kết quả phủ định là kết quả hợp lệ, tuyên bố trước trong báo cáo.

## I.2. Kiến trúc — ba vai trò của transformer

| Giai đoạn | Đầu vào | Đầu ra |
|---|---|---|
| 1 · Tách và ghép | Đoạn gốc | Các câu kèm `start`, `end`, nguyên văn |
| 2 · Sinh ứng viên | Từng câu | Tối đa `K` ứng viên mỗi nguồn + câu gốc, kèm điểm |
| 3 · Chọn theo đoạn | Toàn bộ ứng viên | Một phương án mỗi vị trí, ghép theo thứ tự |

Ba vai trò của transformer (xương kể khi bảo vệ): (1) denoising seq2seq **sinh ứng viên**; (2) MLM scoring **rà soát độ trôi chảy**; (3) encoder **phụ trợ tầng chọn** (embedding, NER, GECToR).

## I.3. Hợp đồng dữ liệu — schema JSONL

Hai nhóm trao đổi **duy nhất** qua các file JSONL dưới đây; đổi schema phải sửa Phần I và review chéo.

- `paragraphs.jsonl` — mỗi dòng một đoạn với `para_id`, `lang`, `text`, `split` (`tune` hoặc `final`), `origin`, `sent_spans` và `noise_slots`. `sent_spans` và `noise_slots[].pos` dùng cặp `[start, end)` theo chỉ số ký tự Python trong chính `text`. Chuẩn hóa văn bản nguồn trước khi tính vị trí. Mỗi slot có `type`, `level`, `template`, `gold` và có thể có `gold_alts` là danh sách đáp án thay thế. Chuỗi rỗng trong `gold` hoặc `gold_alts` biểu thị phép xóa vùng đã đánh dấu. Phép chèn có thể dùng span rỗng `[i, i)`. Đoạn không có chú thích dùng `noise_slots: []`.
- `candidates.jsonl` — mỗi dòng một ứng viên: `para_id`, `sent_id`, `source_text` (nguyên byte), `candidate_text` (đã qua chuẩn hóa đầu ra I.4.3), `gen_source` (tên checkpoint hoặc `original`/`canonical`), `beam_rank`, `seq_logp`, `logp_tok` (điểm mô hình theo token), `pll_tok` (điểm trôi chảy theo token).
- `selection.jsonl` — kết quả tầng chọn: `para_id`, `selections` là list theo thứ tự câu, mỗi vị trí một mục `{sent_id, chosen, reason, n_filtered}` (`sent_id` từ 0), cờ `flags` chứa `{type, span, evidence}`.
- `manifest.json` — mỗi lần chạy: revision mọi checkpoint và pipeline, cấu hình sinh (`num_beams`, `K`, `length_penalty`, `max_new_tokens`), trọng số, ngưỡng, seed, đường dẫn JSONL, phiên bản thư viện ghim.

Hai pipeline dùng `common/schema.py` để kiểm tra định dạng trao đổi. Loader Anh và Việt xử lý định dạng nguồn trong thư mục `data/` của từng ngôn ngữ. Các split nội bộ `train`, `dev` và `select` giữ định dạng của pipeline huấn luyện tương ứng.

Thư mục repo: `common/` (tách–ghép, tầng chọn, script đánh giá, schema — thuộc sở hữu chung, mọi thay đổi phải được người của nhánh kia review), `vi/`, `en/` (mỗi nhóm tự chịu). Bảng kết quả hai nhánh theo đúng một mẫu để ghép thành bảng cuối.

## I.4. Tách câu, chuẩn hóa và ghép

1. Tự viết bộ tách câu bằng regex **trả về offset**, không dùng hàm thư viện chỉ trả chuỗi rồi căn lại bằng `find`. Ca biên phải vào kiểm thử CI: dấu ba chấm, viết tắt kiểu `TP.HCM`, số thập phân, câu trong ngoặc kép, xuống dòng giữa đoạn, câu cuối thiếu dấu kết thúc.
2. NFC chuẩn hóa **một lần khi nạp**, trừ nguồn có offset cần giữ (JSON tiếng Anh): đường đó áp edit trước trên nguyên văn, NFC sau.
3. **Chuẩn hóa đầu ra chỉ áp cho văn bản do mô hình sinh**: khoảng trắng thừa, khoảng trắng trước dấu câu, dấu chấm cuối tự thêm, viết hoa đầu câu. Câu gốc được chọn giữ nguyên byte.
4. Ghép: thay span theo phương án chọn, giữ nguyên khoảng trắng và xuống dòng giữa các span. Đầu vào rỗng trả về rỗng. Câu lặp giữ đủ vị trí.
5. **Bất biến kiểm tự động sau mỗi lần chạy**: số câu và thứ tự trùng khớp tuyệt đối; không mất ký tự ngoài span; văn bản không đổi khi chọn toàn câu gốc; giữ đủ vị trí khi có câu lặp.

## I.5. Sinh ứng viên — quy tắc chung

1. Beam search, độ rộng ≥ `K`. Lưu thứ hạng, lọc bản trùng, rỗng, hoặc làm thay đổi số câu tại vị trí đang sửa. Bổ sung câu gốc vào pool.
2. **Pool ứng viên là hợp nhất các nguồn** xác định trong từng nhánh; mỗi ứng viên ghi `gen_source`. Mỗi nhánh có **ít nhất hai nguồn sinh** để tầng chọn có tư liệu — trừ khi nhánh đó chứng minh trên TUNE rằng nguồn thứ hai không tăng độ phủ.
3. **Điểm mô hình** `logp_tok`: log-probability trung bình theo token của từng ứng viên (kể cả câu gốc) dưới cùng mô hình và cùng câu vào. Mô hình được train để luôn biến đổi nên `logP(s|s)` thấp có hệ thống: ước offset trên câu sạch của TUNE **theo từng nguồn**, hiệu chỉnh trước khi so.
4. **Điểm trôi chảy** `pll_tok`: log pseudo-likelihood trung bình theo token theo Salazar và cộng sự, ACL 2020, backend theo nhánh (PhoBERT / GPT-2). Vai trò: thành phần rerank và **sàn cảnh báo** — ứng viên trôi chảy kém hơn hẳn câu gốc thì nghi sửa oan, theo dõi riêng.
5. z-score hóa `logp_tok`, `pll_tok` **trong tập ứng viên của chính câu đó**, có epsilon và fallback về thứ hạng thô khi độ lệch chuẩn dưới ngưỡng.
6. Chẩn đoán vĩnh viễn mỗi pool: chất lượng top-1 từng nguồn, tỷ lệ phủ top-`K`, độ đa dạng (tỷ lệ câu có từ hai ứng viên khác nhau thật sự), tỷ lệ câu vượt giới hạn token (nếu cao: cắt theo mệnh đề và ghi lại), tỷ lệ câu bỏ sót theo nguồn.

## I.6. Tầng quyết định cấp đoạn

### Hàm điểm

```text
điểm_tổng(cᵢ) = w₁ · z(logp_tok(cᵢ)) + w₂ · z(pll_tok(cᵢ))
Điểm(c₁…cₙ)  = Σᵢ điểm_tổng(cᵢ) + λ · Σᵢ gain(cᵢ, cᵢ₊₁)
gain(cᵢ, cᵢ₊₁) = cos(e(cᵢ), e(cᵢ₊₁)) − cos(e(sᵢ), e(sᵢ₊₁))
```

- `w₁, w₂, λ, τ` chọn trên TUNE và khóa trước FINAL.
- **Margin nhận/giữ dùng tổ hợp thô đã hiệu chỉnh thiên lệch**: `margin = tổ_hợp(c) − tổ_hợp(s) ≥ τ`. Câu gốc luôn hợp lệ.
- **Guardrail**: sàn `cos(e(sᵢ), e(cᵢ))` (bảo toàn nghĩa) và sàn `pll_tok` so với câu gốc — chỉ dùng loại bỏ, không dùng xếp hạng. Ngưỡng chọn trên TUNE.
- **gain giữ vai trò thí nghiệm**: trước khi chạy có gain, đo (a) jitter — 500 cặp (sạch, nhiễu cùng nội dung) lấy phân bố cosine, đó là sàn nhiễu; (b) AUC xếp hạng ứng viên chỉ theo cosine trên câu có từ hai ứng viên khác nhau. Jitter lớn hoặc AUC gần 0.5 ⇒ khóa `λ = 0`, kết luận phủ định.

### Ràng buộc cứng — thực hiện ở cấp ứng viên, không ghi đè sau chọn

- **Bảo toàn thực thể và số liệu**: trích từ đoạn gốc số, đơn vị, ngày tháng, tên riêng (NER theo nhánh + token viết hoa + regex). Chuẩn hóa giá trị trước khi so (`1.000` ≡ `1000`, `năm 1970` ≡ `1970`). Ứng viên làm lệch multiset bị loại. Ngoại lệ có căn cứ: khoảng cách chỉnh sửa nhỏ **và** dạng đúng xuất hiện ở câu khác trong đoạn.
- **Chuẩn hóa thuật ngữ toàn đoạn — cấp ứng viên**: gom nhóm biến thể (khớp không phân biệt hoa-thường, khoảng cách chỉnh sửa ≤ 1) như `TPHCM`/`TP.HCM`; dạng chuẩn = dạng nhiều nhất trong đoạn gốc, hòa bằng thì lấy dạng mô hình đã sửa ở vị trí khác với margin cao nhất. Tại mỗi vị trí thuộc nhóm **thêm một ứng viên "dạng chuẩn"** vào pool; ứng viên này qua đủ bộ lọc rồi mới được DP cân. Đo: số nhóm chuẩn hóa hết trên tổng nhóm.
- **Ngân sách thay đổi**: trên tập sạch là **trạng thái đếm của DP** (`O(NK²·b)`) — nhiều nhất `b%` vị trí được sửa mỗi đoạn; trên tập nhiễu không ép, chỉ báo cáo phân phối.

### Lỗi liên câu: gắn cờ, không sửa

Đại từ không có tiền ngữ trong câu nhưng có thực thể ở câu trước; động từ đổi bất thường giữa hai câu kề; PLL tăng đột biến tại ranh giới: gắn cờ bằng heuristic, báo tỷ lệ riêng, không sửa. Là ranh giới trung thực khi chỉ có checkpoint mức câu.

### Chọn và ghép

DP bậc một trên danh sách hợp lệ sau lọc; tổng điểm ngang nhau ưu tiên bản ít chỉnh sửa hơn. Ghép theo I.4.4.

## I.7. Thang chạy chuẩn (template — mỗi nhánh lắp mô hình của mình)

| Chạy | Cấu hình | Ý nghĩa |
|---|---|---|
| A | Ghép nguyên văn theo span | Kiểm vòng tách–ghép |
| B | Top-1 hợp lệ mỗi câu | Mốc sửa-câu-độc-lập |
| C | Rerank `w₁+w₂` + margin `τ` + lọc multiset | Đóng góp rerank + lọc cứng |
| D | C + thuật ngữ cấp ứng viên | Đóng góp thông tin toàn đoạn |
| E | D + gain câu kề (`λ` từ AUC/jitter) | Thí nghiệm ngữ cảnh câu kề |
| F | E, hàng xóm xáo trộn | Đối chứng: F ≈ E ⇒ không có tín hiệu thật |
| Oracle | Chọn theo tham chiếu | Trần tầng chọn |

Nhánh nào chạy đến đâu ghi trong phần nhánh đó. Mọi bảng chính báo cáo thêm hai ablation của C: bỏ PLL, bỏ lọc multiset.

## I.8. Quy ước chỉ số và kỷ luật đánh giá

- **Nhiễu tổng hợp**: chấm theo từng slot đã ghi vị trí — phát hiện đúng slot, sửa đúng slot, đúng theo khuôn; P/R/F₁ theo mức và theo khuôn, tách khuôn thường và khuôn hold-out.
- **Benchmark có gold**: tách phát hiện và sửa; mọi thay đổi tại vị trí không được chú thích là **false positive**, mẫu số precision là tổng thay đổi của hệ thống.
- **Thống kê**: bootstrap 95% mọi chỉ số chính; McNemar cho cặp câu đúng/sai; approximate randomization cho F₀.₅; effect size. Không kết luận khác biệt khi khoảng tin cậy của hiệu chứa 0.
- **TUNE/FINAL**: mỗi nguồn dữ liệu chia hai phần; TUNE để chọn mọi thứ (K, beam, `w₁, w₂, τ, λ, ngưỡng guardrail, NER, thuật ngữ); FINAL khóa ở tuần 2, chạy đúng một lần cuối với cấu hình đã khóa. Mọi bảng kết quả chính nhận số từ FINAL.
- **Tái lập**: mọi lần chạy kèm manifest I.3; bất biến I.4.5 chạy trong CI; fixture demo đoạn 6 câu (ba mức nhiễu, nhóm biến thể, câu sạch cho margin, số liệu cho multiset, cờ liên câu) + một đoạn nhiễu dày để minh họa giới hạn.

## I.9. Mốc chung theo tuần, phân công và phạm vi

| Tuần | Việc chung (hai nhánh) | Điều kiện ra |
|---|---|---|
| 1 | Chốt schema I.3 (đóng băng); splitter + kiểm thử biên; run A; các nhánh sinh dữ liệu riêng | Hợp đồng dữ liệu, fixture, A |
| 2 | Run B; đo đa dạng/phủ top-K; **khóa TUNE/FINAL** | Bảng B, tập đã khóa |
| 3 | Run C + Oracle; chọn `w₁, w₂, τ` trên TUNE | Danh sách hợp lệ khóa |
| 4 | FINAL đúng một lần; các run phụ theo nhánh | Bảng chính trên FINAL |
| 5 | Thống kê, phân tích lỗi | Bảng kết quả + phân tích |
| 6 | Demo chung, báo cáo ghép | Demo hai ngôn ngữ, báo cáo |

| Mức | Nội dung |
|---|---|
| **P0** | A, B hai nhánh với đủ chỉ số nhánh mình; C tiếng Anh; demo; báo cáo |
| **P1** | C tiếng Việt, D tiếng Việt, Oracle, fine-tune ngữ pháp Việt, PLL |
| **P2** | E/F (thí nghiệm gain), GECToR, chấm tay 50 cặp, đối chứng phụ |

Thay đổi trong `common/` phải được người của nhánh kia review; mỗi PR một mục đích; trọng số và ngưỡng chỉ tồn tại trong manifest và báo cáo, không hard-code trong `common/`.

---

# PHẦN II — NHÁNH TIẾNG VIỆT

## V.1. Vai trò nhánh

Nhánh tiếng Việt là **nơi đặt đóng góp của dự án**: fine-tune mô hình ngữ pháp trên nhiễu tổng hợp, tầng thuật ngữ cấp đoạn (run D), thí nghiệm ngữ cảnh câu kề (E/F), và bộ đo slot có tham chiếu. Lịch sử ra quyết định: probe zero-shot tuần 1, go/no-go fine-tune cuối tuần 2.

## V.2. Mô hình và checkpoint

| Vai trò | Checkpoint và cách dùng | Ghi chú verified |
|---|---|---|
| Ứng viên chính tả, dấu, teencode | `bmd1905/vietnamese-correction-v2`, `MBartForConditionalGeneration`, apache-2.0, 512 token. Dùng pipeline của repo GitHub `bmd1905/vietnamese-correction` làm nền cho mọi thứ liên quan train | Card v2 rỗng (chỉ usage); điểm chưa mô tả được giải bằng repo GitHub: dataset `error-correction-vi` 360k cặp, một split, **cặp nhiều câu** với nhiễu bề mặt dày (bỏ dấu, ký tự liền kề, dính từ) — ghi vào báo cáo, và vì cặp nhiều câu nên đo tỷ lệ vượt 512 theo cả đơn vị cửa sổ 2–3 câu. Output có thêm dấu chấm/khoảng trắng tự tiện — đã vào chính sách I.4.3 |
| Ứng viên ngữ pháp, cấu trúc | **BARTpho-syllable fine-tune tự làm** (mục V.4) trên nhiễu V.3.3 | Nguồn sinh thứ hai bắt buộc |
| Rà soát trôi chảy | PhoBERT-base, pseudo-perplexity theo Salazar 2020 | Rẻ, CPU chạy được |
| Embedding guardrail + thí nghiệm gain | `keepitreal/vietnamese-sbert` (RoBERTa/PhoBERT nền, mean pooling, `max_seq_length` 256 — đo tỷ lệ câu bị cắt trên TUNE). Đối chứng: FastText `cc.vi.300` + trung bình hoá, chịu lỗi chính tả tốt, dùng cùng phép đo jitter | `bkai-foundation-models/vietnamese-bi-encoder` chỉ là biến thể sau khi tách từ, không mặc định |
| NER cho multiset | Chọn 1 trong underthesea / VnCoreNLP trên TUNE; cộng token viết hoa + regex số/ngày | NER sai là nguyên nhân lọc oan — đo tỷ lệ từ chối trên TUNE, báo riêng |
| Đối chứng chính tả (P2) | `nrl-ai/vn-spell-correction-base` (ViT5, 459k cặp nhiễu tổng hợp — trùng nguồn với nhiễu dự án nên báo in-domain/out-of-domain) | Chỉ khi còn thời gian |

Nạp bằng `AutoTokenizer`/`AutoModelForSeq2SeqLM`; ghi revision của tokenizer và checkpoint; pin phiên bản thư viện.

## V.3. Dữ liệu

1. **VSEC** — 9.341 câu / 11.202 lỗi, chú thích âm tiết đa tham chiếu. Không có split chính thức: chia stratified theo loại lỗi thành TUNE/FINAL, không so với số công bố. Chấm tại vị trí chú thích theo quy ước I.8.
2. **ViLexNorm** — 10.467 cặp, có split công bố: val làm TUNE, test làm FINAL. Chỉ số word-level P/R/F₁ trên token cần chuẩn hóa.
3. **Nhiễu tổng hợp từ Wikipedia tiếng Việt** (dump muộn hơn thời điểm train checkpoint nếu xác định được). Tách theo bài; mọi biến thể nhiễu của một đoạn cùng split. Mục tiêu ≥ 400 đoạn mỗi (điều kiện × split), chốt lại sau đo thời gian tuần 1:
   - **Chính tả 3 mức**: A bỏ/đổi dấu; B teencode, viết tắt; C lỗi gõ bàn phím. Ghi `noise_slots` đủ loại/mức/vị trí/tham chiếu.
   - **Ngữ pháp + cấu trúc**: sinh bằng quy tắc cục bộ `vi/data/grammar_noise.py` từ cùng Wikipedia, xuất theo schema I.3. Kiểm tra tuần 1: [`vgec-forge`](https://github.com/nguyenbbt/vgec-forge/tree/952a9c1dd56e3234b8334c5fa31493e6e2d5e9b8) dùng Qwen làm generator/verifier, trái I.1.1, nên không chạy và không nhập dữ liệu LLM từ repo này. Adapter cũ chỉ giữ để tương thích định dạng. Bảng khuôn bắt buộc:

   | Nhóm | Khuôn ví dụ | Nhãn đề bài |
   |---|---|---|
   | G1 | `một chiếc gỗ bàn nhỏ` → `một chiếc bàn gỗ nhỏ` | Cấu trúc câu |
   | G2 | `Dù trời mưa nhưng tôi vẫn đi` (lệch cặp quan hệ từ) | Ngữ pháp |
   | G3 | Lặp phụ từ thời gian (`đã … rồi`) | Ngữ pháp |
   | G4 | Sai giới từ (`ở ngày hôm qua`) | Ngữ pháp |
   | G5 | Đảo mệnh đề phụ sai liên từ | Cấu trúc câu |

   **Hai khuôn hold-out chỉ xuất hiện trong FINAL**, không dùng train/tune. Báo cáo tách khuôn đã thấy / khuôn mới — con số thứ hai là thước đo khái quát; mọi kết luận ngữ pháp giới hạn trong phân bố nhiễu tổng hợp, ghi rõ trong báo cáo.
   - **Tập sạch**: đoạn Wikipedia nguyên bản, không nhiễu — đo "tỷ lệ đoạn sạch bị sửa" như chỉ số chính.
4. **Kiểm trùng n-gram** giữa Wikipedia đã dùng với `bmd1905/error-correction-vi` (360k) và `nrl-ai/vn-spell-correction-train`; ghi phần không kiểm tra được.
5. **VLSP 2026 VGEC là bonus không block**: nếu liên hệ xin được dữ liệu thật thì dùng làm tập nhìn ngoại lai; không thì phần hạn chế đã ghi sẵn.

## V.4. Fine-tune BARTpho ngữ pháp (chạy trên Kaggle T4)

1. **Dùng đúng pipeline repo bmd1905** (`train.py`, `config/`, notebooks, Poetry), thay dataset bằng nhiễu V.3.3; ghi revision pipeline. Xem nhanh config của họ trước khi chạy vì đường dẫn và batch mặc định tính cho máy của tác giả.
2. **Kaggle T4 16GB chạy được cả hai kịch bản**:

   | Cách | VRAM | Cài đặt | Ước thời gian (50–100k cặp, 3–5 epoch) |
   |---|---|---|---|
   | LoRA (chạy trước) | 6–8GB | r=16, `fp16=True` (không bf16 — T4 không có tensor core bf16), batch 16, seq ≤160 | 1–3 giờ |
   | Full fine-tune (nếu LoRA underfit) | 10–13GB | fp16 + gradient checkpointing, batch 4–8 + grad accum | 4–8 giờ |

   Quota ~30 GPU-giờ/tuần đủ chạy LoRA nhiều lần thí nghiệm + một lần full. Tuần 2 chốt LoRA trước, chỉ full FT khi LoRA không đạt ngưỡng go.
3. **Dữ liệu chuẩn bị trên notebook CPU** (sinh nhiễu là việc CPU), xuất JSONL thành Kaggle Dataset riêng; notebook GPU chỉ đọc. Không tải Wikipedia dump trong phiên train.
4. **Pin phiên bản thư viện** đúng như repo (nhất là `transformers`); xuất LoRA adapter (~chục MB) hoặc weight fp16 (~0.8GB) ra Kaggle Dataset hoặc HF repo riêng (token trong Kaggle Secrets); pipeline suy luận nạp bằng revision cố định.
5. **Go/no-go cuối tuần 2**: không kịp, không hội tụ, hoặc precision trên TUNE thấp không khác baseline ⇒ dừng, nhánh ngữ pháp về **bảng zero-shot trung thực** (probe V.5), người lực chuyển sang tầng chọn. Không dùng FINAL để quyết định go/no-go.

## V.5. Thang chạy và lịch tuần

Dự kiến theo kế hoạch chung I.7:

| Chạy | Nhánh Việt chạy |
|---|---|
| A, B, C, D, E, F, Oracle | Đủ thang; E/F chỉ chạy nếu AUC/jitter cho phép `λ > 0` |

| Tuần | Việc nhánh Việt |
|---|---|
| 1 | Sinh nhiễu 3 mức + quy tắc ngữ pháp G1–G5; probe **zero-shot ngữ pháp 20 câu** theo khuôn G1–G5, chạy qua bmd1905, đếm tỷ lệ y nguyên (chỉ kết luận trên bộ probe); đo jitter sbert/FastText 500 cặp. Probe là tập chẩn đoán riêng, không dùng train/tune hoặc chọn ngưỡng, kể cả các ví dụ G4/G5. |
| 2 | Train LoRA ngữ pháp (go/no-go cuối tuần); run B; đo đa dạng, phủ top-K, tỷ lệ vượt 512 theo câu và theo cửa sổ 2–3 câu |
| 3 | Run C (+ hai ablation); Oracle; chọn `w₁, w₂, τ`, guardrail trên TUNE; AUC pre-check cho gain |
| 4 | Run D luôn; E/F nếu được phép; khóa cấu hình, chạy FINAL một lần |
| 5 | Thống kê, phân tích lỗi theo mức/khuôn, so khuôn đã thấy/chưa thấy |
| 6 | Demo nhánh Việt, đóng góp phần báo cáo |

## V.6. Rủi ro riêng

| Rủi ro | Xử lý |
|---|---|
| Dữ liệu ngữ pháp tự sinh tự chấm | Khuôn hold-out chỉ ở FINAL; tách báo cáo khuôn đã thấy/chưa thấy; probe zero-shot làm đối chứng; ghi giới hạn |
| Quota Kaggle hết giữa tuần | Train trong phiên ≤ 9h, checkpoint định kỳ; dữ liệu nhỏ (50–100k) nên 1–3 giờ/phiên là đủ |
| bmd1905 sửa oan câu sạch | Margin `τ`, ngân sách DP trên tập sạch, theo dõi "đoạn sạch bị sửa" |
| Jitter embedding nuốt tín hiệu gain | Đo jitter trước, khóa `λ = 0`, kết luận phủ định có đối chứng F |
| VSEC lệch vị trí chú thích sau NFC | Canh lại bằng khớp âm tiết, không dùng chỉ số cũ |

---

# PHẦN III — NHÁNH TIẾNG ANH

## E.1. Vai trò nhánh

Nhánh tiếng Anh chạy **mức tối thiểu đủ mặt đề bài**: thang A, B, C + Oracle trên dữ liệu có gold trong repo, cộng một nội dung đặc trưng transformer — **so sánh hai paradigm GEC** (seq2seq T5 và encoder tagger GECToR) trên cùng dev. Không fine-tune, không dữ liệu tự sinh: mọi đo lường trên W&I+LOCNESS có gold. Năng lực dư chuyển sang hỗ trợ `common/`.

## E.2. Mô hình và checkpoint

| Vai trò | Checkpoint và cách dùng | Ghi chú verified |
|---|---|---|
| Ứng viên chính (ngữ pháp, phần spelling) | `vennify/t5-base-grammar-correction`, tiền tố `grammar: ` | Card ghi train trên **JFLEG** ⇒ JFLEG không dùng làm benchmark (đã bị loại khỏi phạm vi ngay từ đầu); license `cc-by-nc-sa-4.0` — repo giáo dục/demo nội bộ là ổn, không phát hành serving thương mại, không phát hành mô hình dẫn xuất thương mại |
| Ứng viên thứ hai — paradigm tagger | **GECToR** checkpoint public train trên BEA-2019 (repo `grammarlab/gector`), encoder gán nhãn KEEP/REPLACE/DELETE/APPEND. **Timebox 1 ngày:** setup quá một ngày thì bỏ, báo cáo ghi một nguồn | Là ví dụ "encoder transformer làm GEC" tốt nhất cho phần bảo vệ; ERRANT-dependent, cài cùng lúc với tool đánh giá |
| Rà soát trôi chảy | GPT-2, perplexity theo token (backend trung tâm) | Dùng sàn cảnh báo và rerank phụ như I.5.4 |
| Embedding guardrail | `sentence-transformers/all-MiniLM-L6-v2`, normalize_embeddings | Không chạy E/F ở nhánh Anh ⇒ embedding chỉ làm guardrail |
| NER multiset | spaCy `en_core_web_sm` + regex số/ngày/tháng | Không đua NER, chỉ cần multiset ổn |

## E.3. Dữ liệu — tất cả từ `wi+locness/` trong repo (release 2.1, BEA-2019)

1. **Đánh giá mức câu**: `m2/ABCN.dev.gold.bea19.m2` — 350 bài, 4.384 câu. Chỉ số **ERRANT F₀.₅**; chạy approximate randomization khi so sánh. Không dùng `ABCN.test.bea19.orig` (không có gold).
2. **Đánh giá mức đoạn**: từ `json/*.dev.json` (A/B/C/N dev): mỗi dòng một bài, `text` là cả bài, `edits` là offset ký tự dạng `[annotator, [[start, end, correction], ...]]`. Áp edit **từ cuối về đầu**; **bỏ qua correction `null`** (chỉ phát hiện), `""` là xóa; không sửa `text` trước khi áp offset. Sau đó cắt bài thành đoạn theo dòng trống; **loại đoạn có edit chạm ranh giới**; đếm và báo tỷ lệ đoạn bị loại. Đoạn gốc và đoạn gold cắt theo cùng một cách để căn từng câu; đếm số câu không khớp giữa hai bản và điền vào bảng độ tin cậy của bộ đoạn.
3. **Tập sạch**: `N.dev` (LOCNESS, 988 câu, người bản xứ, phần lớn không có edit) — đo "tỷ lệ câu sạch bị sửa".
4. **Căn chỉnh tách câu với M2**: nhánh tiếng Anh tách câu theo đúng đơn vị câu của M2 để ERRANT chấm được; khác biệt còn lại (vì M2 tách theo token) phải đo và ghi: số câu khớp tuyệt đối giữa splitter của mình và M2.
5. **Tool**: ERRANT bản tương thích spaCy 3.x, pin phiên bản; kết quả chạy lại được từ manifest.

## E.4. Thang chạy và lịch tuần

| Chạy | Nhánh Anh chạy |
|---|---|
| A, B, C, Oracle | Đủ bốn; trong C báo hai ablation theo I.7 |

| Tuần | Việc nhánh Anh |
|---|---|
| 1 | Splitter tiếng Anh khớp M2 + kiểm thử; dựng đoạn gold từ JSON; run A; cài ERRANT |
| 2 | Run B (T5 vennify); đo đa dạng, phủ top-K; setup GECToR trong timebox 1 ngày |
| 3 | Run C hai nguồn + Oracle; chọn `w₁, w₂, τ` trên TUNE (TUNE/FINAL tách article theo I.8) |
| 4 | Khóa cấu hình, chạy FINAL một lần; bảng so sánh paradigm T5 vs GECToR |
| 5 | Thống kê, phân tích lỗi theo nhãn ERRANT |
| 6 | Demo nhánh Anh, đóng góp phần báo cáo; hỗ trợ ghép bảng cuối |

## E.5. Rủi ro riêng

| Rủi ro | Xử lý |
|---|---|
| vennify viết lại văn phong kể cả câu sạch | Margin `τ`; đo trên N.dev như chỉ số "câu sạch bị sửa" |
| GECToR setup tốn quá 1 ngày | Bỏ theo timebox, nhánh một nguồn — hợp quy tắc I.5.2 (chứng minh trên TUNE rằng nguồn 2 không tăng phủ, hoặc ghi ngoại lệ) |
| Lọc đoạn biên làm bộ đoạn nhỏ, CI rộng | Báo số đoạn trước/sau lọc; nếu dưới ~120 đoạn thì chỉ kết luận ở mức câu, mức đoạn ghi mô tả |
| Splitter lệch M2 | Bảng khớp câu E.3.4; lệch > 2% phải sửa splitter trước khi chấm |
| License khi công bố repo | vennify `cc-by-nc-sa-4.0`, W&I+LOCNESS chỉ giáo dục phi thương mại — README ghi từng mục |

---

## Tham chiếu chính

- bmd1905/vietnamese-correction-v2 — checkpoint và pipeline train (model card v2 rỗng; dataset 360k cặp một split, cặp nhiều câu, nhiễu bề mặt dày).
- vgec-forge — đã kiểm tra revision `952a9c1`: dùng LLM, không phù hợp I.1.1; nhánh này dùng quy tắc G1–G5 cục bộ.
- Salazar và cộng sự, ACL 2020 — pseudo-perplexity cho MLM scoring.
- Omelianchuk và cộng sự, ACL 2020 — GECToR.
- Chollampatt và cộng sự, ACL 2019; Yuan và Bryant, BEA 2021 — ngữ cảnh trong GEC.
- VSEC (arXiv 2111.00640); ViLexNorm (EACL 2024); BEA-2019 shared task; Kaggle GPU quota (T4 16GB, ~30 GPU-giờ/tuần).
