# protonx_v14 — phân tích SELECT đầy đủ

Đã chạy và chấm 1.393 câu / 1.667 slot trên Tesla T4, ngày 13/12/2026.
Model/revision, tài liệu nguồn, prefix/tiền xử lý/generation và checksum giữ trong [manifest](manifest.json); [bản phân tích gốc](analysis.md) có đầy đủ 10 ca đúng và 10 ca sai với mọi tham chiếu.

P=0.833891; R=0.746851; F0.5=0.814897; F1=0.787975; TP/FP/FN=1245/248/422. Exact primary và đa ref đều 930/1.393; changed=1194/1.393, changed tokens=1194. [Report](select.report.json) giữ giá trị đầy đủ.

Model sửa đúng nhiều lỗi dấu/ký tự (10 ví dụ phía dưới) và đạt 930/1.393 câu exact. Còn 422 slot bỏ sót, 248 FP và 463 câu chưa exact. `vsec_00037` vẫn giữ “như cầu”; `vsec_00100`, `vsec_00101`, `vsec_00102` giữ cách đặt dấu “uỷ/khoá/Uỷ” thay vì “ủy/khóa/Ủy” theo gold. Ca `vsec_00082` cho thấy sai khác dấu phẩy có thể làm mất exact dù sửa được dấu thanh. Trên cùng T4, batch=1 và float32, cấu hình này có throughput cao nhất trong ba lượt đã đo và VRAM allocated thấp nhất; không suy ra tốc độ trên thiết bị khác. Phù hợp thử tiếp trên văn phong SELECT. Chưa có kiểm chứng riêng cho OCR/Telex, câu sạch, tên/số hoặc ngữ pháp nhiều câu. Cần đọc license v1.4-NC được lưu trong registry khi xác định cách sử dụng.

Cả 1393 câu có status ok; runtime error=0, quá dài=0, rỗng=0, chạm trần=0. Thời gian inference=597.446s, throughput=2.332 câu/s; p50=0.409s, p95=0.749s; peak allocated VRAM=268.08 MiB. Thời gian gồm tokenize/generate/decode, CUDA đồng bộ, loại warm-up/load; peak allocated không phải toàn bộ VRAM hệ thống.

## Nhóm có quy tắc đầy đủ

Đếm số slot từ `noise_slots`. Độ dài là số phần tử `text.split()` trên input gốc, không phải token model hay số từ tiếng Việt. Mỗi cặp nhóm phân hoạch đủ 1.393 câu; các cặp chồng nhau, không cộng ngang giữa hai cặp. Metrics mỗi nhóm cộng TP/FP/FN rồi tính micro. Đây là phân tích mô tả sau chạy, không dùng để thay cấu hình.

| Nhóm | N | Slot | TP/FP/FN | F0.5 | Exact đa ref/N |
|---|---:|---:|---|---:|---|
| one_slot | 1176 | 1176 | 908/176/268 | 0.8237 | 839/1176 |
| multiple_slots | 217 | 491 | 337/72/154 | 0.7922 | 91/217 |
| under_40_whitespace_tokens | 1028 | 1207 | 907/168/300 | 0.8235 | 701/1028 |
| at_least_40_whitespace_tokens | 365 | 460 | 338/80/122 | 0.7927 | 229/365 |

## Giải thích ví dụ

Lấy 5 câu exact đầu và 5 câu chưa exact đầu theo thứ tự snapshot. Chọn theo quy tắc này để xem ví dụ, không dùng chúng làm tỷ lệ toàn nhóm. `∅` được biểu diễn bằng chuỗi rỗng trong phép so token.

### Câu exact

- **vsec_00016:0** — Sửa token: "hoạc." → "hoạch.". Khớp tham chiếu, không có FP/FN.
  - Input: "Nhờ việc hoạt động theo nhóm, học sinh được rèn luyện các kỹ năng cần thiết như hợp tác, trình bày trước đám đông, kỹ năng lập kế hoạch, thực hiện kế hoạch và đánh giá kế hoạc."
  - Prediction: "Nhờ việc hoạt động theo nhóm, học sinh được rèn luyện các kỹ năng cần thiết như hợp tác, trình bày trước đám đông, kỹ năng lập kế hoạch, thực hiện kế hoạch và đánh giá kế hoạch."
  - Gold chính: "Nhờ việc hoạt động theo nhóm, học sinh được rèn luyện các kỹ năng cần thiết như hợp tác, trình bày trước đám đông, kỹ năng lập kế hoạch, thực hiện kế hoạch và đánh giá kế hoạch."
- **vsec_00017:0** — Sửa token: "tuyền" → "tuyển". Khớp tham chiếu, không có FP/FN.
  - Input: "Trong công tác tuyền dụng cán bộ làm công tác thẩm định dự án, báo cáo kinh tế kỹ thuật đầu tư đòi hỏi phải có trình độ chuyên môn nghiệp vụ theo quy định, cán bộ thẩm định phải có kinh nghiệm."
  - Prediction: "Trong công tác tuyển dụng cán bộ làm công tác thẩm định dự án, báo cáo kinh tế kỹ thuật đầu tư đòi hỏi phải có trình độ chuyên môn nghiệp vụ theo quy định, cán bộ thẩm định phải có kinh nghiệm."
  - Gold chính: "Trong công tác tuyển dụng cán bộ làm công tác thẩm định dự án, báo cáo kinh tế kỹ thuật đầu tư đòi hỏi phải có trình độ chuyên môn nghiệp vụ theo quy định, cán bộ thẩm định phải có kinh nghiệm."
- **vsec_00018:0** — Sửa token: "vân" → "vẫn". Khớp tham chiếu, không có FP/FN.
  - Input: "Nhưng trong nhiều lớp bồi dưỡng vân chưa chú ý đến các phương pháp tích cực."
  - Prediction: "Nhưng trong nhiều lớp bồi dưỡng vẫn chưa chú ý đến các phương pháp tích cực."
  - Gold chính: "Nhưng trong nhiều lớp bồi dưỡng vẫn chưa chú ý đến các phương pháp tích cực."
- **vsec_00036:0** — Sửa token: "dến" → "đến". Khớp tham chiếu, không có FP/FN.
  - Input: "Phấn đấu dến năm 2020, toàn tỉnh có 60% số xã có cơ sở hạ tầng kinh tế xã hội cơ bản đạt tiêu chí NTM."
  - Prediction: "Phấn đấu đến năm 2020, toàn tỉnh có 60% số xã có cơ sở hạ tầng kinh tế xã hội cơ bản đạt tiêu chí NTM."
  - Gold chính: "Phấn đấu đến năm 2020, toàn tỉnh có 60% số xã có cơ sở hạ tầng kinh tế xã hội cơ bản đạt tiêu chí NTM."
- **vsec_00038:0** — Sửa token: "lam" → "làm". Khớp tham chiếu, không có FP/FN.
  - Input: "Khi đầm lớp bê tông phía trên phải ăn sâu xuống lớp bê tông phía dưới khoảng 5-10 cm để lam cho 2 lớp bê tông liên kết với nhau."
  - Prediction: "Khi đầm lớp bê tông phía trên phải ăn sâu xuống lớp bê tông phía dưới khoảng 5-10 cm để làm cho 2 lớp bê tông liên kết với nhau."
  - Gold chính: "Khi đầm lớp bê tông phía trên phải ăn sâu xuống lớp bê tông phía dưới khoảng 5-10 cm để làm cho 2 lớp bê tông liên kết với nhau."
### Câu chưa exact

- **vsec_00037:0** — Output so input: không đổi token. Còn khác target chính: "như" → "nhu". TP/FP/FN=0/0/1; không khớp bất kỳ tham chiếu hợp lệ nào.
  - Input: "Các nhà kinh doanh báo chí sẽ đưa ra câu hỏi, liệu độc giả ở những vùng sâu, vùng xa chậm phát triển có nhu cầu mua báo hơn như cầu mua nhiều thứ thiết thực hơn."
  - Prediction: "Các nhà kinh doanh báo chí sẽ đưa ra câu hỏi, liệu độc giả ở những vùng sâu, vùng xa chậm phát triển có nhu cầu mua báo hơn như cầu mua nhiều thứ thiết thực hơn."
  - Gold chính: "Các nhà kinh doanh báo chí sẽ đưa ra câu hỏi, liệu độc giả ở những vùng sâu, vùng xa chậm phát triển có nhu cầu mua báo hơn nhu cầu mua nhiều thứ thiết thực hơn."
- **vsec_00082:0** — Output so input: "rang," → "ràng,". Còn khác target chính: "ràng," → "ràng". TP/FP/FN=0/1/1; không khớp bất kỳ tham chiếu hợp lệ nào.
  - Input: "Các tổ chức mà có các chức năng xác định, tư vấn giá đất và xác định giá rõ rang, cụ thể."
  - Prediction: "Các tổ chức mà có các chức năng xác định, tư vấn giá đất và xác định giá rõ ràng, cụ thể."
  - Gold chính: "Các tổ chức mà có các chức năng xác định, tư vấn giá đất và xác định giá rõ ràng cụ thể."
- **vsec_00100:0** — Output so input: không đổi token. Còn khác target chính: "uỷ" → "ủy". TP/FP/FN=0/0/1; không khớp bất kỳ tham chiếu hợp lệ nào.
  - Input: "Ngoài ra, Đảng uỷ Bộ Y tế cũng yêu cầu thành lập ban chỉ đạo cấp tỉnh, thành phố trực thuộc trung ương, Ban chỉ đạo các bệnh viện để đưa ra kế hoạch chi tiết, cụ thể phù hợp cho từng địa phương và từng điều kiện cụ thể của các bệnh viện."
  - Prediction: "Ngoài ra, Đảng uỷ Bộ Y tế cũng yêu cầu thành lập ban chỉ đạo cấp tỉnh, thành phố trực thuộc trung ương, Ban chỉ đạo các bệnh viện để đưa ra kế hoạch chi tiết, cụ thể phù hợp cho từng địa phương và từng điều kiện cụ thể của các bệnh viện."
  - Gold chính: "Ngoài ra, Đảng ủy Bộ Y tế cũng yêu cầu thành lập ban chỉ đạo cấp tỉnh, thành phố trực thuộc trung ương, Ban chỉ đạo các bệnh viện để đưa ra kế hoạch chi tiết, cụ thể phù hợp cho từng địa phương và từng điều kiện cụ thể của các bệnh viện."
- **vsec_00101:0** — Output so input: không đổi token. Còn khác target chính: "khoá" → "khóa". TP/FP/FN=0/0/1; không khớp bất kỳ tham chiếu hợp lệ nào.
  - Input: "Các đặc điểm về môi trường thể chế cấp địa phương bao gồm những chính sách ưu đãi về tài khoá như thuế, trợ cấp, ưu đãi về quy trình, thủ tục (Oman, 2000)."
  - Prediction: "Các đặc điểm về môi trường thể chế cấp địa phương bao gồm những chính sách ưu đãi về tài khoá như thuế, trợ cấp, ưu đãi về quy trình, thủ tục (Oman, 2000)."
  - Gold chính: "Các đặc điểm về môi trường thể chế cấp địa phương bao gồm những chính sách ưu đãi về tài khóa như thuế, trợ cấp, ưu đãi về quy trình, thủ tục (Oman, 2000)."
- **vsec_00102:0** — Output so input: không đổi token. Còn khác target chính: "Uỷ" → "Ủy". TP/FP/FN=0/0/1; không khớp bất kỳ tham chiếu hợp lệ nào.
  - Input: "Hiệp định về thành lập Uỷ ban hỗn hợp hợp tác kinh tế, kỹ thuật 18/9/1991."
  - Prediction: "Hiệp định về thành lập Uỷ ban hỗn hợp hợp tác kinh tế, kỹ thuật 18/9/1991."
  - Gold chính: "Hiệp định về thành lập Ủy ban hỗn hợp hợp tác kinh tế, kỹ thuật 18/9/1991."

## Giới hạn

SELECT chỉ có câu lỗi: `clean_change_rate=null`; change rate không đo sửa oan trên câu sạch. Chưa loại trừ overlap huấn luyện. Chưa gán nhãn đầy đủ OCR/Telex/ngữ cảnh/tên/số nên không có tỷ lệ riêng cho các loại này. Giữ nguyên punct_mode=keep và output gốc; không sửa tay để tăng điểm. FINAL chưa mở.
