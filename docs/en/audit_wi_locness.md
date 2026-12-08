# Checklist kiểm tra bộ W&I+LOCNESS v2.1 (BEA-2019)

Tài liệu này giao cho một agent chạy trên máy có dữ liệu. Mục tiêu: kiểm tra tính toàn vẹn, định dạng, thống kê và rủi ro rò rỉ dữ liệu của bộ `wi+locness`, rồi báo cáo kết quả bằng số liệu.

## 0. Quy tắc cho agent

1. **Chỉ đọc.** Không sửa, không xoá, không ghi đè bất kỳ file nào trong thư mục dữ liệu gốc. Mọi thứ agent sinh ra nằm trong thư mục riêng `reports/en/bea19_audit/`.
2. **Đọc `readme` của bộ dữ liệu trước tiên** và tóm tắt lại. Nếu `readme` mâu thuẫn với giả định nào bên dưới, **tin `readme`** và ghi rõ chỗ mâu thuẫn trong báo cáo.
3. **Không đoán.** Với mỗi giả định về định dạng (đặc biệt cấu trúc trường `edits` trong JSON), in ra bản ghi đầu tiên và xác nhận bằng mắt trước khi viết code xử lý hàng loạt.
4. **Báo số, không diễn giải.** Gặp điều bất thường thì ghi lại giá trị, vị trí (file, dòng) và vài ví dụ. Không tự kết luận dữ liệu "sai".
5. Cố định seed cho mọi bước lấy mẫu ngẫu nhiên và ghi lại phiên bản Python và các thư viện đã dùng (kể cả ERRANT nếu dùng).
6. Mỗi mục kiểm tra có mã (ví dụ `I-01`). Báo cáo phải dùng đúng mã này.

Mức kết quả:
- **FAIL**: vi phạm cấu trúc hoặc định dạng (file thiếu, JSON hỏng, chỉ số vượt phạm vi...).
- **WARN**: số liệu lệch khỏi giá trị tham khảo hoặc có điểm bất thường cần người xem.
- **INFO**: chỉ ghi nhận thống kê.

Các giá trị "tham khảo" bên dưới lấy từ tài liệu công khai, không phải ngưỡng bắt buộc. Lệch thì báo WARN, không báo FAIL.

---

## 1. Toàn vẹn thư mục và file

| Mã | Kiểm tra | Mức khi không đạt |
|---|---|---|
| I-01 | Có đủ: `json/`, `m2/`, `test/`, `json_to_m2.py`, `licence.wi`, `license.locness`, `readme`. | FAIL |
| I-02 | `json/` chứa `A.train.json`, `B.train.json`, `C.train.json`, `A.dev.json`, `B.dev.json`, `C.dev.json`, `N.dev.json`. **Không** mong đợi có `N.train.json`. Liệt kê mọi file thực tế rồi so sánh. | WARN |
| I-03 | `m2/` chứa các file dạng `{A,B,C}.train.gold.bea19.m2`, `{A,B,C}.dev.gold.bea19.m2`, `N.dev.gold.bea19.m2`, `ABC.train.gold.bea19.m2`, `ABCN.dev.gold.bea19.m2`. Liệt kê và so sánh. | WARN |
| I-04 | Liệt kê toàn bộ nội dung `test/` (tên file, kích thước, số dòng). **Không giả định** tên file. Xác nhận trong thư mục này không có đáp án sửa lỗi. | INFO |
| I-05 | Mọi file khác 0 byte, đọc được bằng UTF-8, không có ký tự điều khiển lạ (trừ `\n`, `\t`). Báo số ký tự bị lỗi giải mã. | FAIL |
| I-06 | Nếu còn giữ file nén gốc `wi+locness_v2.1.bea19.tar.gz`: kích thước và SHA-256 có khớp `6.120.469` byte và `d5cbf68cda3da0c3af69dd672614d07287bfe996b87da0c75051d5349d76c666` không? Giá trị này lấy từ metadata của Hugging Face. Lệch thì chỉ báo WARN, vì bản tải của bạn có thể khác. | WARN |
| I-07 | Tóm tắt nội dung `licence.wi` và `license.locness` (điều kiện sử dụng, có giới hạn phi thương mại không). Chỉ trích ý chính, không tự diễn giải pháp lý. | INFO |

---

## 2. Kiểm tra JSON (mức bài viết)

Mỗi file `.json` là một đối tượng JSON trên mỗi dòng.

| Mã | Kiểm tra | Mức |
|---|---|---|
| J-01 | Mọi dòng parse được bằng `json.loads`. Báo số dòng lỗi. | FAIL |
| J-02 | Mỗi bản ghi có `id`, `cefr`, `text`, `edits`. Riêng W&I (A, B, C) có thêm `userid`. LOCNESS (N) không có `userid`. Báo số bản ghi thiếu trường. | FAIL |
| J-03 | `id` duy nhất trong từng file và duy nhất khi gộp tất cả file. | FAIL |
| J-04 | Số bài khớp giá trị tham khảo (theo Hugging Face): tổng train A+B+C = 3.000, tổng dev A+B+C = 300, `N.dev` = 50. Báo số thực tế từng file. | WARN |
| J-05 | Ký tự đầu của `cefr` khớp chữ cái tên file (file `A.*` có `cefr` bắt đầu bằng `A`, ... , file `N.*` có `cefr` là `N`). Báo phân phối giá trị `cefr` đầy đủ, không chỉ ký tự đầu. | WARN |
| J-06 | `edits` có dạng danh sách các annotator, mỗi phần tử là `[annotator_id, [[start, end, text], ...]]`. In bản ghi đầu tiên để xác nhận cấu trúc thực tế trước khi kiểm tra tiếp. | FAIL |
| J-07 | Với mỗi edit: `0 <= start <= end <= len(text)`. Báo số edit vi phạm. | FAIL |
| J-08 | **Xác định `start`/`end` là offset ký tự hay byte.** In `text[start:end]` cho 20 edit ngẫu nhiên và so với bản m2 tương ứng. Ghi kết luận. | INFO |
| J-09 | Đếm edit có phần sửa là `None`, là chuỗi rỗng `""`, và có phần sửa trùng đúng với `text[start:end]` (edit không thay đổi gì). | INFO |
| J-10 | Kiểm tra các edit trong cùng một bản ghi có chồng lấn nhau không. | WARN |
| J-11 | Số annotator trên mỗi bản ghi (`edits` có bao nhiêu phần tử). Báo phân phối. | INFO |
| J-12 | Báo thống kê bài: số bài, số ký tự và số token (tách theo khoảng trắng) mỗi bài, trung bình/trung vị/lớn nhất, theo từng mức A/B/C/N và từng split. | INFO |

---

## 3. Kiểm tra M2 (mức câu)

| Mã | Kiểm tra | Mức |
|---|---|---|
| M-01 | Các khối cách nhau bằng dòng trống. Dòng đầu mỗi khối bắt đầu bằng `S `. Các dòng còn lại bắt đầu bằng `A `. | FAIL |
| M-02 | Mỗi dòng `A` có đúng 6 trường tách bằng `\|\|\|`: `start end`, loại lỗi, nội dung sửa, `REQUIRED`, `-NONE-`, mã annotator. Báo số dòng lỗi định dạng. | FAIL |
| M-03 | Với edit thường: `0 <= start <= end <= số token của dòng S`. Edit loại `noop` thường dùng `-1 -1`, hãy xác nhận bằng dữ liệu. | FAIL |
| M-04 | Số câu trong `ABC.train.gold.bea19.m2` so với tham khảo ~34.304 (theo bảng dữ liệu của GECToR). Báo số thực tế. | WARN |
| M-05 | Tỷ lệ câu có ít nhất một edit thật (loại trừ `noop`, `UNK`, `Um`) so với tham khảo ~67,3% ở tập train W&I+LOCNESS (theo bảng GECToR). Báo cả tỷ lệ chỉ tính `noop`. | WARN |
| M-06 | Tổng số câu ở các file `m2/` khớp tổng các file riêng lẻ: `ABC.train` = `A.train` + `B.train` + `C.train`, tương tự `ABCN.dev`. | WARN |
| M-07 | Bộ nhãn loại lỗi: liệt kê mọi nhãn và số lượng. Xác định xem nhãn có dạng ERRANT (tiền tố `M:`, `R:`, `U:` kèm loại như `VERB:TENSE`, `DET`) hay không. Nếu bỏ tiền tố, số loại chính (category) có xấp xỉ 25 không (tham khảo từ tổng quan BEA-2019)? | INFO / WARN |
| M-08 | Tỷ lệ các loại đặc biệt `noop`, `UNK`, `Um` trên tổng số edit, theo từng split. | INFO |
| M-09 | Trong các edit loại `UNK`, đếm bao nhiêu edit khi áp dụng **không làm đổi câu** (có phần sửa trùng với văn bản gốc). Nhóm thảo luận BEA từng có người báo khoảng 2% annotation ở một file dev rơi vào trường hợp này. Chỉ báo số liệu của bạn, đừng giả định con số đó đúng. | WARN |
| M-10 | Với mỗi câu, áp dụng toàn bộ edit của annotator 0 (bỏ `noop`, `UNK`, `Um`) từ cuối câu về đầu để ra câu đã sửa. Báo: số câu đã sửa rỗng, số câu có token lạ, số lần hai edit chồng lấn khiến việc áp dụng bị mơ hồ. | WARN |
| M-11 | Phân phối độ dài edit (số token phía gốc và phía sửa). Liệt kê các edit dài hơn 10 token và lấy 20 ví dụ. | INFO |

---

## 4. Nhất quán giữa JSON và M2

| Mã | Kiểm tra | Mức |
|---|---|---|
| C-01 | Với 50 bài ngẫu nhiên, ghép các dòng `S` của m2 lại và so với `text` trong JSON (bỏ khác biệt khoảng trắng). Báo số bài lệch nội dung. Tách câu và tách từ có thể khác nhau, nên báo mức độ lệch chứ không tự kết luận. | WARN |
| C-02 | Đọc `json_to_m2.py` và `--help` của nó, tóm tắt các tham số. Nếu máy có ERRANT, chạy lại một lát nhỏ (ví dụ 20 bài của một file dev) với chế độ dùng edit của người gán nhãn (`-gold`) rồi so sánh với m2 cung cấp: số câu, số edit, tập loại lỗi. Ghi lại mọi lệch. **Không** ghi đè file m2 gốc. | INFO |
| C-03 | Mức độ khớp mức trình độ: tập hợp các bài trong `A.*`, `B.*`, `C.*`, `N.*` của JSON có tương ứng các file m2 cùng tên không (số bài hoặc số câu hợp lý). | WARN |

---

## 5. Chia tập và rò rỉ dữ liệu

| Mã | Kiểm tra | Mức |
|---|---|---|
| L-01 | **Trùng chính xác** giữa câu nguồn của train và dev (sau khi chuẩn hoá: hạ chữ thường, cắt khoảng trắng đầu cuối). Báo số lượng và 20 ví dụ. | WARN |
| L-02 | Trùng `id` giữa train và dev. | FAIL |
| L-03 | Trùng `userid` giữa train và dev (chỉ W&I). Đây chưa chắc là lỗi, chỉ báo số lượng người viết xuất hiện ở cả hai nơi. | INFO |
| L-04 | Câu nguồn **trùng lặp trong nội bộ train** (cùng nguồn, nhiều lần). Báo số nhóm trùng, và số nhóm có **các edit khác nhau** cho cùng một câu nguồn. | WARN |
| L-05 | Nếu `test/` có file câu nguồn: đếm số câu (tham khảo: tập test W&I+LOCNESS có 4.477 câu theo tổng quan BEA-2019), và đếm số câu trùng với train và dev. | WARN |
| L-06 | **Không** dùng nội dung `test/` để thống kê chọn ngưỡng hay huấn luyện. Chỉ đếm và kiểm tra trùng như trên. | – |

---

## 6. Thống kê theo mức trình độ và loại lỗi

Với từng nhóm A, B, C, N và từng split (train, dev), ghi bảng CSV vào `reports/en/bea19_audit/stats/`:

| Mã | Chỉ số |
|---|---|
| S-01 | Số bài, số câu, số token, độ dài câu trung bình/trung vị/lớn nhất. |
| S-02 | Số edit thật mỗi 100 token (tỷ lệ lỗi). |
| S-03 | Phân phối nhãn loại lỗi (số lượng và %), cả ở mức đầy đủ (`R:VERB:TENSE`) lẫn mức loại chính (`VERB:TENSE`). |
| S-04 | Danh sách loại lỗi chiếm dưới 0,5% tổng edit, kèm số mẫu. |
| S-05 | Quan sát có hợp lý không: tỷ lệ lỗi của N (người bản ngữ) so với A/B/C. Chỉ báo số, không kết luận. |
| S-06 | Mức độ thay đổi: số token đổi trên mỗi câu, và tỷ lệ edit `M:`, `R:`, `U:`. |

---

## 7. Kiểm tra mẫu bằng mắt (cho người, không cho agent phán xét)

| Mã | Việc làm |
|---|---|
| H-01 | Với 10 loại lỗi phổ biến nhất, lấy ngẫu nhiên 20 edit mỗi loại. Xuất `reports/en/bea19_audit/samples/<LOAI>.md` gồm: câu gốc, vị trí edit, nội dung sửa, nhãn, câu sau khi sửa. |
| H-02 | Lấy 50 câu có edit dài nhất và 50 câu có nhiều edit nhất. |
| H-03 | Lấy 30 câu loại `UNK` và 30 câu `noop`. |

Agent **chỉ xuất mẫu**, không tự đánh giá đúng/sai. Người dùng sẽ đọc.

---

## 8. Mức sẵn sàng cho pipeline huấn luyện (tuỳ chọn, nếu agent có thư viện)

| Mã | Kiểm tra |
|---|---|
| P-01 | Tokenize toàn bộ câu nguồn bằng tokenizer của `roberta-base`. Báo phân phối số subword mỗi câu, tỷ lệ câu vượt 64, 128 và 256 subword, và tỉ lệ subword trên từ. |
| P-02 | Xây từ điển thẻ chỉnh sửa theo kiểu: KEEP, DELETE, APPEND_x, REPLACE_x từ tập train. Báo tỷ lệ edit được phủ khi giữ K thẻ phổ biến nhất, với K = 1.000, 5.000, 10.000. Tính riêng cho train và dev. |
| P-03 | Số edit không biểu diễn được bằng một thẻ trên một token (ví dụ edit dài, đảo trật tự) và tỷ lệ của chúng. |

---

## 9. Định dạng báo cáo cần nộp

1. `reports/en/bea19_audit/audit_report.md` gồm:
   - Tóm tắt 10 dòng: số mục PASS / WARN / FAIL / INFO.
   - Bảng đầy đủ mọi mã kiểm tra: mã, kết quả, số liệu, file/dòng liên quan.
   - Danh sách mọi điểm bất thường, mỗi điểm kèm vài ví dụ.
   - Danh sách những gì agent **không kiểm tra được** hoặc **không chắc**, và lý do.
2. `reports/en/bea19_audit/stats/*.csv`: các bảng thống kê (mục 6).
3. `reports/en/bea19_audit/samples/*.md`: các mẫu cho người đọc (mục 7).
4. `python -m scripts.en.audit_bea19`: chạy lại audit vào `runs/en/bea19_audit/`.

Không được báo "đạt" cho một mục nếu chưa thực sự chạy kiểm tra. Mục nào bỏ qua phải ghi rõ lý do.
