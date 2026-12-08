# Kiểm tra W&I+LOCNESS v2.1 tại máy

Ngày kiểm tra: 2026-11-20 (Asia/Bangkok). Nguồn: toàn bộ file trong `data/en/raw/wi+locness/`, đối chiếu `data/en/raw/wi+locness/readme.txt` và `docs/en/audit_wi_locness.md`. Script: `scripts/en/audit_bea19.py`; Python 3.12.6; seed lấy mẫu 2019. Script chỉ đọc dữ liệu gốc, lưu kết quả dưới `reports/en/bea19_audit/`. `errant` chưa cài; spaCy 3.8.7, Transformers 5.14.1, tokenizers 0.22.2 có trong môi trường nhưng không dùng để sinh số liệu dưới đây.

## Kết luận ngắn

- Đủ dữ liệu **train/dev cho phương án tối thiểu** ở `plan.md`: 3.000 bài / 34.308 câu train, 350 bài / 4.384 câu dev. Các số này khớp README. Plan ghi khoảng 34.304 câu theo GECToR; số đúng của bản v2.1 hiện có là **34.308**.
- Test BEA có 4.477 câu nguồn, **không có gold**; không thể tự chấm F0.5 trên test. CoNLL-2014, FCE, NUCLE, Lang-8 và C4_200M không có trong workspace.
- Mọi file đều khác 0 byte và đọc được UTF-8; không có lỗi cấu trúc M2. JSON có **53 bài W&I thiếu `userid`**, trái mô tả trường trong README; đây là FAIL theo tiêu chí J-02 của checklist, nhưng không cản train theo câu nếu loader cho phép giá trị thiếu.
- Có 67 câu nguồn train/dev trùng chính xác sau khi hạ chữ và bỏ khoảng trắng đầu cuối; 100 `userid` ở cả hai tập. Cần kiểm tra khi diễn giải kết quả, không tự coi là lỗi dữ liệu.
- Trong 62.034 edit thật của train, 50.599 edit (81,57%) biểu diễn được bằng **một thẻ** KEEP/DELETE/APPEND một token/REPLACE một token trước khi giới hạn từ vựng. Từ vựng 5.000 thẻ train phủ 79,73% edit train và 73,92% edit dev. Đây là phép đo thẻ đơn giản, chưa phải toàn bộ khả năng biểu diễn của GECToR.

## Số liệu chính

| Split | Bài JSON | Câu M2 | Token M2 | Edit thật M2 | Câu có edit thật, annotator 0 |
|---|---:|---:|---:|---:|---:|
| A.train | 1.300 | 10.493 | 183.684 | 28.185 | 8.194 |
| B.train | 1.000 | 13.032 | 238.112 | 23.862 | 9.138 |
| C.train | 700 | 10.783 | 206.924 | 9.987 | 5.405 |
| **ABC.train** | **3.000** | **34.308** | **628.720** | **62.034** | **22.737 (66,27%)** |
| A.dev | 130 | 1.037 | 18.691 | 2.948 | 819 |
| B.dev | 100 | 1.290 | 23.725 | 2.498 | 922 |
| C.dev | 70 | 1.069 | 21.440 | 1.086 | 571 |
| N.dev | 50 | 988 | 23.117 | 929 | 507 |
| **ABCN.dev** | **350** | **4.384** | **86.973** | **7.461** | **2.819 (64,30%)** |

`ABC.train` và `ABCN.dev` là bản gộp của các file thành phần: **không cộng file gộp lần nữa**. Tổng 53 bản ghi thiếu `userid`: A.train 32, B.train 12, C.train 6, A.dev 2, B.dev 1. Chi tiết CEFR, độ dài, nhãn và vị trí lỗi nằm ở `stats/audit_results.json`, `stats/essays.csv`, `stats/sentences.csv`, `stats/error_types.csv`.

## Kết quả theo mã checklist

Ký hiệu: PASS = đã kiểm và đạt; WARN = số liệu hoặc ngoại lệ cần lưu ý; FAIL = không đạt tiêu chí cứng của checklist; INFO = thống kê; CHƯA = chưa kiểm được. Mã có nhiều việc con được ghi rõ phạm vi.

| Mã | Kết quả | Số liệu / ghi chú |
|---|---|---|
| I-01 | WARN | Đủ thư mục/script/license/readme về nội dung. Checklist ghi tên `licence.wi`, `license.locness`, `readme`, nhưng tên thực tế có `.txt`. |
| I-02 | PASS | Đúng 7 file JSON dự kiến; không có N.train. |
| I-03 | PASS | Đúng 9 file M2 dự kiến. |
| I-04 | PASS | `test/ABCN.test.bea19.orig`: 437.326 byte, 4.477 dòng; `test/readme.txt`: 588 byte, 10 dòng. Không có gold. |
| I-05 | PASS | 22 file khác 0 byte; 0 lỗi giải mã UTF-8; 0 ký tự điều khiển lạ. |
| I-06 | CHƯA | Không có tar.gz gốc để so kích thước/SHA-256. SHA-256 từng file đã ghi trong JSON kết quả. |
| I-07 | INFO | W&I: chỉ nghiên cứu/giáo dục phi thương mại, không chuyển nhượng quyền sử dụng; LOCNESS: phi thương mại, ghi công CECL và hạn chế phân phối cho bên thứ ba. Đọc license gốc trước khi chia sẻ. |
| J-01 | PASS | 3.350 dòng JSON đều parse được. |
| J-02 | FAIL | 53 bài W&I thiếu `userid`; mọi bài đều có `id`, `cefr`, `text`, `edits`. Ví dụ A.dev:36, A.train:80. |
| J-03 | PASS | Không có `id` trùng trong/giữa các file. |
| J-04 | PASS | Train 3.000 bài; W&I dev 300; N.dev 50, khớp README. |
| J-05 | PASS | CEFR khớp tiền tố A/B/C/N; phân phối chi tiết trong JSON kết quả. |
| J-06 | PASS | Bản ghi đầu có dạng `[[0, [[start, end, correction], ...]]]`; mỗi bài hiện có một annotator. |
| J-07 | PASS | 0 span vượt `len(text)` hoặc thứ tự sai trong các edit đã đọc. |
| J-08 | INFO | Script chuyển đổi và README xác nhận **offset ký tự**; các lát cắt `text[start:end]` mẫu nằm trong JSON kết quả. Chưa đối chiếu thủ công 20 cặp với M2. |
| J-09 | INFO | Train: 1.660 `None`, 6.657 chuỗi rỗng, 6 phần sửa giống span gốc; dev: 171 `None`, 756 chuỗi rỗng, 0 giống span gốc. |
| J-10 | PASS | 0 cặp span chồng lấn trong cùng annotator theo phép kiểm cặp kề sau khi sắp xếp. |
| J-11 | INFO | 3.350 bài đều có 1 annotator trong JSON. |
| J-12 | INFO | Bảng `stats/essays.csv`. Token ở đây tách theo khoảng trắng thô, khác token M2. |
| M-01–M-03 | PASS | 0 khối/dòng M2 sai định dạng; 0 span vượt token; `noop` dùng `-1 -1`. |
| M-04 | INFO | 34.308 câu train, đúng README v2.1; khác số tham khảo 34.304 trong plan. |
| M-05 | INFO | 22.737/34.308 câu train có edit thật ở annotator 0 = 66,27%; 11.263 câu có `noop` = 32,83%. |
| M-06 | PASS | Tổng câu file gộp bằng tổng file thành phần ở cả train/dev. |
| M-07 | PASS | 56 nhãn gồm 54 nhãn ERRANT dạng M:/R:/U: và hai nhãn đặc biệt `noop`, `UNK`; 24 category chính khi bỏ tiền tố. |
| M-08 | INFO | Train: `noop` 11.263, `UNK` 1.649, `Um` 0 trên 74.946 annotation; dev: 1.528, 171, 0 trên 9.160. |
| M-09 | INFO | 1.649/1.649 `UNK` train và 171/171 dev có correction trùng span gốc theo token; mẫu có file/dòng trong JSON kết quả. |
| M-10 | WARN | Áp edit thật annotator 0 cho ra 4 câu rỗng train, 2 câu rỗng dev; 0 cặp edit chồng lấn. Chưa có phép đánh giá tự động “token lạ”. |
| M-11 | INFO | Phân phối span gốc/span sửa trong JSON kết quả; 20 mẫu dài trong `samples/long_edits.md`. |
| C-01 | CHƯA | M2 không giữ ranh giới bài viết; chưa làm phép ghép 50 bài với JSON. |
| C-02 | CHƯA | Đã đọc `json_to_m2.py`: `-gold` dùng alignment có sẵn; `-auto`, `-sents`, `-no_min`, `-old_cats`, `-lev`, `-merge`, `-out`. Chưa chạy lại vì `errant` chưa cài; script gốc được README mô tả cho phiên bản ERRANT/spaCy cũ. |
| C-03 | PASS | Số câu từng nhóm A/B/C/N của M2 khớp đúng bảng README. |
| L-01 | WARN | 67 câu nguồn duy nhất trùng train/dev sau chuẩn hóa; ví dụ có `dear sir ,`, `best wishes .`; toàn bộ 20 ví dụ trong JSON. |
| L-02 | PASS | 0 `id` trùng train/dev. |
| L-03 | INFO | 100 `userid` W&I có mặt ở cả train/dev. |
| L-04 | WARN | 261 nhóm câu train trùng, 915 lần lặp dư; 44 nhóm có tập edit khác nhau. Nhiều câu là lời chào/kết thư. |
| L-05 | WARN | Test có 4.477 câu; 65 câu nguồn duy nhất trùng train, 24 trùng dev theo cùng cách chuẩn hóa. |
| L-06 | PASS | Test chỉ dùng để đếm/trùng lặp; không dùng chọn ngưỡng hay xây từ vựng. |
| S-01–S-03 | INFO | `stats/sentences.csv`, `stats/error_types.csv`; nhãn đầy đủ và category tính được từ cột `category`. |
| S-04–S-06 | CHƯA | Chưa xuất bảng riêng cho loại dưới 0,5%, tỷ lệ M/R/U và mức token đổi; dữ liệu đếm nhãn/span có trong JSON để tính tiếp. |
| H-01–H-03 | INFO | Mẫu cho các loại phổ biến và `noop`/`UNK`, câu dài/nhiều edit trong `samples/`; đây là mẫu để người đọc, không có phán xét chất lượng. |
| P-01 | CHƯA | Chưa đo subword bằng tokenizer `roberta-base`; lệnh tải cục bộ chưa hoàn thành trong môi trường này. |
| P-02 | INFO | Với 1.000/5.000/6.137 thẻ thật có trong train: phủ train 67,79/79,73/81,57%; phủ dev 65,43/73,92/75,16%. 10.000 thẻ yêu cầu nhưng train chỉ sinh 6.137 thẻ theo quy ước đơn giản. |
| P-03 | INFO | 11.435/62.034 edit train (18,43%) và 1.354/7.461 edit dev (18,15%) không là một thao tác DELETE/APPEND một token/REPLACE một token. Chưa xét cách mã hóa nhiều thẻ/vòng suy luận. |

## Việc cần làm trước khi huấn luyện và đánh giá

1. Viết loader đọc **M2 theo câu**, cho phép JSON thiếu `userid`, và không đưa cột này vào đầu vào mô hình. Chỉ dùng file gộp hoặc các file thành phần, không dùng cả hai cùng lúc.
2. Quy định ánh xạ M2 edit sang thẻ token: insertion ở đầu câu, span nhiều token, thay nhiều token, dấu câu, `UNK` và `noop`. Đo coverage sau khi áp chính quy ước thật của mô hình; số P-02 trên đây chỉ là mốc đơn giản.
3. Dùng train để dựng từ vựng và thống kê; dùng dev để chọn mô hình/ngưỡng/temperature. Nếu dev đồng thời hiệu chỉnh và báo ECE, nên tách một phần dev cố định cho calibration và phần còn lại cho báo cáo, hoặc dùng cross-validation; không báo ECE trên đúng dữ liệu dùng fit temperature như một phép đánh giá độc lập.
4. Cần triển khai code trong `plan.md`: dataset/collator, model 3 head, train/infer lặp, calibrate, evaluate và 4 cấu hình ablation. Dữ liệu hiện có không tự tạo ra pipeline này.
5. Để có F0.5 test như plan, lấy CoNLL-2014 gold theo điều kiện sử dụng phù hợp hoặc dùng hệ chấm BEA nếu còn truy cập được; test BEA tại đây chỉ có input. Các nguồn FCE/NUCLE/Lang-8/C4 là phần mở rộng tùy chọn của plan.

## Giới hạn của lần audit

Không chạy ERRANT để tái tạo M2; không đối chiếu JSON/M2 ở mức 50 bài; không đánh giá đúng/sai của từng annotation; không dùng tokenizer pretrained; không kiểm tra nguồn tải và điều kiện dịch vụ đánh giá trên mạng. Các mục chưa làm được ghi CHƯA, không được tính là PASS.
