# Hướng dẫn dùng và metadata: W&I+LOCNESS v2.1

Tài liệu mô tả bản dữ liệu tại `data/en/raw/wi+locness/`. Đọc hướng dẫn và giấy phép của bộ gốc trước khi sử dụng hoặc chia sẻ. [README bộ gốc](../../data/en/raw/wi+locness/readme.txt) · [Báo cáo kiểm tra ngày 2026-11-20](../../reports/en/bea19_audit/audit_report.md) · [Số liệu JSON](../../reports/en/bea19_audit/stats/audit_results.json)
Mấy tuần trước tớ có down sẵn ở máy, các cầu xem thử xem ổn không, không thì tìm bộ nào đó cho phù hợp.
## 1. Bộ dữ liệu này là gì?

| Thuộc tính | Giá trị |
|---|---|
| Tên/bản phát hành | Cambridge English Write & Improve + LOCNESS, release 2.1, BEA-2019 GEC |
| Ngày ghi trên README | 25-03-2019; README ghi cập nhật script và thêm test ngày 02-07-2020 |
| Ngôn ngữ | Tiếng Anh |
| Bài toán | Sửa lỗi ngữ pháp/văn bản tiếng Anh (GEC), có loại lỗi trong M2 |
| Nguồn W&I | Bài viết của người học tiếng Anh, có CEFR A/B/C và edit của người gán nhãn |
| Nguồn LOCNESS | Bài luận của người viết tiếng Anh bản ngữ, ký hiệu N; chỉ có dev/test, không có N.train |
| Đơn vị JSON | Một bài viết mỗi dòng (JSON Lines, đuôi `.json`) |
| Đơn vị M2 | Một câu mỗi khối, nguồn `S`, annotation `A` |
| Tập test tại máy | 4.477 câu đã tách token, **không có đáp án sửa lỗi** |
| Giấy phép | Nghiên cứu/giáo dục phi thương mại; LOCNESS hạn chế phân phối cho bên thứ ba. Xem file license gốc để biết điều khoản đầy đủ. |

README cho biết W&I đã được ẩn danh một số thông tin cá nhân, gồm tên, ngày sinh, địa chỉ, email/tên đăng nhập và số điện thoại. Vẫn nên xử lý nội dung bài viết cẩn thận khi xuất ví dụ hoặc công bố.

## 2. Bố cục và quy mô

```text
wi+locness/
  readme.txt
  licence.wi.txt
  license.locness.txt
  json_to_m2.py
  json/                 # A/B/C train + A/B/C/N dev, theo bài viết
  m2/                   # các tập riêng và tập gộp, theo câu
  test/
    ABCN.test.bea19.orig  # câu nguồn, một câu/dòng, không có gold
    readme.txt
```

| Tập | Bài JSON | Câu M2 | Token M2 | Vai trò khuyến nghị |
|---|---:|---:|---:|---|
| A.train | 1.300 | 10.493 | 183.684 | Train |
| B.train | 1.000 | 13.032 | 238.112 | Train |
| C.train | 700 | 10.783 | 206.924 | Train |
| **ABC.train** | **3.000** | **34.308** | **628.720** | File M2 gộp ba tập trên |
| A.dev | 130 | 1.037 | 18.691 | Dev |
| B.dev | 100 | 1.290 | 23.725 | Dev |
| C.dev | 70 | 1.069 | 21.440 | Dev |
| N.dev | 50 | 988 | 23.117 | Dev người bản ngữ |
| **ABCN.dev** | **350** | **4.384** | **86.973** | File M2 gộp bốn tập trên |
| ABCN.test | 350 bài theo README; không có JSON test tại máy | 4.477 | 85.668 theo README | Chỉ input test |

**Quan trọng:** `ABC.train.gold.bea19.m2` là bản gộp A+B+C; `ABCN.dev.gold.bea19.m2` là bản gộp A+B+C+N. Chọn **file gộp hoặc các file riêng**, không nối cả hai vì sẽ nhân đôi dữ liệu. M2 `N.dev` dùng để đánh giá theo nhóm N; không có N.train.

## 3. Cách đọc JSON

Mỗi dòng là một object, không phải toàn bộ file là một JSON array. Trường thông dụng:

| Trường | Ý nghĩa | Lưu ý thực tế |
|---|---|---|
| `id` | ID bài viết | Không trùng trong/giữa 7 file tại máy. |
| `userid` | ID người viết W&I | **Thiếu ở 53/3.300 bài W&I train/dev**. Dùng `record.get("userid")`; N.dev không có trường này. Không dùng làm feature mô hình. |
| `text` | Bài gốc, chưa tách câu/token | Có xuống dòng; giữ nguyên khi dùng offset. |
| `cefr` | Mức chi tiết, ví dụ `A2.ii`, `B1.i`, `C2+`, `N` | Chữ đầu khớp A/B/C/N của file. |
| `edits` | Danh sách annotator và edit ở mức **ký tự** | Bản hiện có mỗi bài một annotator. |

Cấu trúc `edits` thực tế là `[[annotator_id, [[start, end, correction], ...]], ...]`. Span `[start, end)` là offset **ký tự Python** trên `text`, `end` không bao gồm. `correction` có thể là `null` trong JSON (Python `None`, dùng cho annotation phát hiện mà không sửa), `""` (xóa), hoặc chuỗi thay/chen. `start == end` là chèn. Không sửa `text` trước khi áp offset; việc chuẩn hóa Unicode/khoảng trắng có thể làm lệch vị trí.

Ví dụ đọc an toàn:

```python
import json
from pathlib import Path

path = Path("data/en/raw/wi+locness/json/A.train.json")
with path.open(encoding="utf-8") as fh:
    for line in fh:
        record = json.loads(line)
        user_id = record.get("userid")  # có thể thiếu
        text = record["text"]
        for annotator_id, edits in record["edits"]:
            for start, end, correction in edits:
                original_span = text[start:end]
                # correction is None: chỉ phát hiện; "": xóa
```

Nếu cần câu đã sửa từ JSON, không tự áp mọi edit mà bỏ qua `None` và xử lý thứ tự từ **cuối về đầu** theo offset; một số edit thay đổi dấu câu/khoảng trắng. Với pipeline GEC theo câu, M2 đã xử lý tách câu và token nên thường thuận tiện hơn.

## 4. Cách đọc M2

Một khối M2 gồm dòng `S ` chứa câu nguồn đã tách token, theo sau là các dòng `A ` chứa edit, rồi một dòng trống. Ví dụ:

```text
S It 's difficult answer at the question ...
A 3 3|||M:VERB:FORM|||to|||REQUIRED|||-NONE-|||0
A 4 5|||U:PREP||||||REQUIRED|||-NONE-|||0
```

Sáu trường sau `A `, ngăn bởi `|||`, lần lượt là: `start end` theo **token**, loại lỗi, phần sửa, `REQUIRED`, `-NONE-`, ID annotator. Span cũng là `[start, end)`. `M:` = thiếu/chèn, `R:` = thay, `U:` = thừa/xóa. `noop` có span `-1 -1` và nghĩa là không có edit; `UNK` có trong dữ liệu và không nên xem như nhãn sửa thường. Cần giữ nguyên `|||` rỗng ở trường correction khi xóa.

```python
from pathlib import Path

path = Path("data/en/raw/wi+locness/m2/ABC.train.gold.bea19.m2")
for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
    lines = block.splitlines()
    source_tokens = lines[0][2:].split()
    for line in lines[1:]:
        span, error_type, correction, required, comment, coder = line[2:].split("|||")
        start, end = map(int, span.split())
        if error_type in {"noop", "UNK", "Um"}:
            continue
        # Dùng source_tokens[start:end], correction, error_type
```

Snippet này chỉ minh họa cách đọc. Khi huấn luyện, nên viết parser kiểm tra định dạng, xử lý nhiều annotator và lưu `sentence_id` ổn định. Các nhãn lỗi đầy đủ có trong [`audit/stats/error_types.csv`](../../reports/en/bea19_audit/stats/error_types.csv).

## 5. Dùng với `plan.md`

**Có thể bắt đầu phương án tối thiểu:** train trên `ABC.train.gold.bea19.m2`, chọn checkpoint/ngưỡng trên `ABCN.dev.gold.bea19.m2`, làm bốn ablation A/B/C/D. Dữ liệu M2 có edit và loại lỗi cho edit/type head; detection label có thể suy từ edit thật ở token nguồn, nhưng phải chốt quy tắc riêng cho insertion tại ranh giới token, `noop`, `UNK` và span nhiều token. Dữ liệu không chứa sẵn nhãn thẻ GECToR, confidence đã hiệu chỉnh, hoặc code model.

**Cần triển khai trước khi train:**

1. Parser M2 → ví dụ theo câu; tách train/dev cố định. Giữ `N.dev` để báo kết quả theo trình độ, dù train không có N.
2. Bộ quy tắc ánh xạ edit span sang KEEP/DELETE/APPEND/REPLACE, đồng thời nhãn type và detection. Báo tỷ lệ edit bị bỏ vì không biểu diễn được. Với quy tắc **một thẻ cho một edit** đơn giản, 18,43% edit train và 18,15% edit dev không biểu diễn được ngay.
3. Chỉ dựng từ vựng thẻ/loại lỗi từ train. Với 5.000 thẻ phổ biến nhất, coverage đo sơ bộ là 79,73% edit train và 73,92% edit dev; quy tắc thẻ thực tế có thể làm số này thay đổi.
4. Dataset/collator, backbone và 3 head, train/infer lặp, ERRANT evaluation, hiệu chỉnh confidence và 4 cấu hình ablation như plan. Cài phiên bản ERRANT tương thích và kiểm tra lệnh theo phiên bản đó trước khi chạy.
5. Dành dữ liệu dev tách biệt cho việc fit temperature và cho phép đo ECE độc lập, nếu báo cáo yêu cầu kết luận về calibration. Không dùng test để chọn ngưỡng.

**Chưa có trong bộ hiện tại:** FCE, NUCLE, Lang-8, C4_200M; tất cả là phần mở rộng tùy chọn trong plan. CoNLL-2014 test/gold chưa có, nên chưa thể chạy đánh giá test CoNLL. BEA test chỉ có câu nguồn, không có gold để chấm offline. Muốn đánh giá test BEA phải có quyền truy cập hệ chấm phù hợp; tình trạng hệ chấm chưa được xác minh ở lần audit này.

## 6. Kiểm tra và tái tạo số liệu

Chạy từ thư mục dự án:

```powershell
python -m scripts.en.audit_bea19
```

Script chỉ dùng thư viện chuẩn Python, đọc `data/en/raw/wi+locness/` và ghi dưới `runs/en/bea19_audit/`. Kết quả gồm CSV thống kê, JSON chi tiết và mẫu edit/câu. Báo cáo đã lưu nằm ở `reports/en/bea19_audit/`. File JSON kết quả ghi kích thước và SHA-256 của từng file gốc. Không chỉnh sửa dữ liệu gốc.

Để hiểu các cảnh báo cụ thể (53 `userid` thiếu, trùng câu train/dev, edit dài, câu sau sửa rỗng), đọc [`audit/audit_report.md`](../../reports/en/bea19_audit/audit_report.md). Những câu trùng thường là lời chào hoặc câu mẫu; kiểm tra chúng khi phân tích kết quả, đừng tự xóa khỏi bản gốc.

## 7. Trích dẫn và chia sẻ

Theo README, công trình dùng W&I cần trích: Helen Yannakoudakis, Øistein E. Andersen, Ardeshir Geranpayeh, Ted Briscoe, Diane Nicholls (2018), *Developing an automated writing placement system for ESL learners*, *Applied Measurement in Education* 31(3), 251–267. Nghiên cứu dùng LOCNESS cần ghi công Centre for English Corpus Linguistics (CECL), Université catholique de Louvain. Chi tiết điều kiện sử dụng và phân phối nằm trong [`licence.wi.txt`](../../data/en/raw/wi+locness/licence.wi.txt) và [`license.locness.txt`](../../data/en/raw/wi+locness/license.locness.txt); không tải lại dữ liệu gốc lên kho công khai khi chưa kiểm tra điều khoản.
