# tungcan_vit5 — phân tích SELECT đầy đủ

Đã chạy và chấm 1.393 câu / 1.667 slot trên Tesla T4, ngày 13/12/2026.
Model/revision, tài liệu nguồn, prefix/tiền xử lý/generation và checksum giữ trong [manifest](manifest.json); [bản phân tích gốc](analysis.md) có đầy đủ 10 ca đúng và 10 ca sai với mọi tham chiếu.

P=0.061840; R=0.049190; F0.5=0.058815; F1=0.054795; TP/FP/FN=82/1244/1585. Exact primary và đa ref đều 38/1.393; changed=308/1.393, changed tokens=307. [Report](select.report.json) giữ giá trị đầy đủ.

Model có 38 câu exact, gồm các ca sửa “vê → về”, “hòi → hỏi”, “dộ → độ” trong ví dụ phía dưới. Tuy nhiên 1.085/1.393 câu giữ nguyên dù có lỗi; chỉ 82/1.667 slot được khớp và có 1.244 FP. Ở `vsec_00018`, model bỏ “Nhưng trong”, đổi “nhiều → Nhiều” nhưng không sửa “vân”; scorer tính 0/3/1. Ở `vsec_00065`, output bỏ phần cuối chứa mốc 03–07 và 05 năm, ảnh hưởng nội dung/số liệu. Đây là bằng chứng tại từng câu, không phải tỷ lệ đổi nghĩa toàn tập. Có 12 output chạm giới hạn sinh, đã giữ nguyên để chấm; không có fallback do quá dài hay lỗi nạp. Cấu hình này chưa phù hợp dùng trực tiếp cho snapshot VSEC này. Chưa đủ dữ liệu để kết luận khả năng ngữ pháp trên VLSP hoặc nguyên nhân chênh lệch miền; nếu thử cấu hình khác cần chốt bằng dev, không tối ưu theo SELECT.

Cả 1393 câu có status ok; runtime error=0, quá dài=0, rỗng=0, chạm trần=12. Thời gian inference=1009.208s, throughput=1.380 câu/s; p50=0.683s, p95=1.249s; peak allocated VRAM=945.86 MiB. Thời gian gồm tokenize/generate/decode, CUDA đồng bộ, loại warm-up/load; peak allocated không phải toàn bộ VRAM hệ thống.

## Nhóm có quy tắc đầy đủ

Đếm số slot từ `noise_slots`. Độ dài là số phần tử `text.split()` trên input gốc, không phải token model hay số từ tiếng Việt. Mỗi cặp nhóm phân hoạch đủ 1.393 câu; các cặp chồng nhau, không cộng ngang giữa hai cặp. Metrics mỗi nhóm cộng TP/FP/FN rồi tính micro. Đây là phân tích mô tả sau chạy, không dùng để thay cấu hình.

| Nhóm | N | Slot | TP/FP/FN | F0.5 | Exact đa ref/N |
|---|---:|---:|---|---:|---|
| one_slot | 1176 | 1176 | 46/985/1130 | 0.0434 | 38/1176 |
| multiple_slots | 217 | 491 | 36/259/455 | 0.1077 | 0/217 |
| under_40_whitespace_tokens | 1028 | 1207 | 54/464/1153 | 0.0823 | 31/1028 |
| at_least_40_whitespace_tokens | 365 | 460 | 28/780/432 | 0.0379 | 7/365 |

## Giải thích ví dụ

Lấy 5 câu exact đầu và 5 câu chưa exact đầu theo thứ tự snapshot. Chọn theo quy tắc này để xem ví dụ, không dùng chúng làm tỷ lệ toàn nhóm. `∅` được biểu diễn bằng chuỗi rỗng trong phép so token.

### Câu exact

- **vsec_00223:0** — Sửa token: "vê" → "về". Khớp tham chiếu, không có FP/FN.
  - Input: "Mở đầu: giới thiệu, đặt vấn đề và khái quát chung vê nội dung bài toán."
  - Prediction: "Mở đầu: giới thiệu, đặt vấn đề và khái quát chung về nội dung bài toán."
  - Gold chính: "Mở đầu: giới thiệu, đặt vấn đề và khái quát chung về nội dung bài toán."
- **vsec_00608:0** — Sửa token: "hòi" → "hỏi". Khớp tham chiếu, không có FP/FN.
  - Input: "Bài toán trên đòi hòi học sinh phải sử dụng kĩ năng suy luận để xác định được cần chứng minh cặp tam giác nào đồng dạng."
  - Prediction: "Bài toán trên đòi hỏi học sinh phải sử dụng kĩ năng suy luận để xác định được cần chứng minh cặp tam giác nào đồng dạng."
  - Gold chính: "Bài toán trên đòi hỏi học sinh phải sử dụng kĩ năng suy luận để xác định được cần chứng minh cặp tam giác nào đồng dạng."
- **vsec_00626:0** — Sửa token: "dộ" → "độ". Khớp tham chiếu, không có FP/FN.
  - Input: "Sau đó là việc thu thập dữ liệu cường dộ dòng điện chạy qua thiết bị điện."
  - Prediction: "Sau đó là việc thu thập dữ liệu cường độ dòng điện chạy qua thiết bị điện."
  - Gold chính: "Sau đó là việc thu thập dữ liệu cường độ dòng điện chạy qua thiết bị điện."
- **vsec_00687:0** — Sửa token: "tức" → "thức". Khớp tham chiếu, không có FP/FN.
  - Input: "Ngoài ra nhiều doanh nghiệp chọn phương tức quảng cáo trên truyền hình nhằm tiếp cận người tiêu dùng một cách nhanh chóng."
  - Prediction: "Ngoài ra nhiều doanh nghiệp chọn phương thức quảng cáo trên truyền hình nhằm tiếp cận người tiêu dùng một cách nhanh chóng."
  - Gold chính: "Ngoài ra nhiều doanh nghiệp chọn phương thức quảng cáo trên truyền hình nhằm tiếp cận người tiêu dùng một cách nhanh chóng."
- **vsec_00786:0** — Sửa token: "đối" → "đổi". Khớp tham chiếu, không có FP/FN.
  - Input: "Ô nhiễm môi trường là sự biến đối của các thành phần môi trường không phù hợp với quy chuẩn kỹ thuật môi trường môi trường và tiêu chuẩn môi trường gây ảnh hưởng xấu đến con người và sinh vật."
  - Prediction: "Ô nhiễm môi trường là sự biến đổi của các thành phần môi trường không phù hợp với quy chuẩn kỹ thuật môi trường môi trường và tiêu chuẩn môi trường gây ảnh hưởng xấu đến con người và sinh vật."
  - Gold chính: "Ô nhiễm môi trường là sự biến đổi của các thành phần môi trường không phù hợp với quy chuẩn kỹ thuật môi trường môi trường và tiêu chuẩn môi trường gây ảnh hưởng xấu đến con người và sinh vật."
### Câu chưa exact

- **vsec_00016:0** — Output so input: không đổi token. Còn khác target chính: "hoạc." → "hoạch.". TP/FP/FN=0/0/1; không khớp bất kỳ tham chiếu hợp lệ nào.
  - Input: "Nhờ việc hoạt động theo nhóm, học sinh được rèn luyện các kỹ năng cần thiết như hợp tác, trình bày trước đám đông, kỹ năng lập kế hoạch, thực hiện kế hoạch và đánh giá kế hoạc."
  - Prediction: "Nhờ việc hoạt động theo nhóm, học sinh được rèn luyện các kỹ năng cần thiết như hợp tác, trình bày trước đám đông, kỹ năng lập kế hoạch, thực hiện kế hoạch và đánh giá kế hoạc."
  - Gold chính: "Nhờ việc hoạt động theo nhóm, học sinh được rèn luyện các kỹ năng cần thiết như hợp tác, trình bày trước đám đông, kỹ năng lập kế hoạch, thực hiện kế hoạch và đánh giá kế hoạch."
- **vsec_00017:0** — Output so input: không đổi token. Còn khác target chính: "tuyền" → "tuyển". TP/FP/FN=0/0/1; không khớp bất kỳ tham chiếu hợp lệ nào.
  - Input: "Trong công tác tuyền dụng cán bộ làm công tác thẩm định dự án, báo cáo kinh tế kỹ thuật đầu tư đòi hỏi phải có trình độ chuyên môn nghiệp vụ theo quy định, cán bộ thẩm định phải có kinh nghiệm."
  - Prediction: "Trong công tác tuyền dụng cán bộ làm công tác thẩm định dự án, báo cáo kinh tế kỹ thuật đầu tư đòi hỏi phải có trình độ chuyên môn nghiệp vụ theo quy định, cán bộ thẩm định phải có kinh nghiệm."
  - Gold chính: "Trong công tác tuyển dụng cán bộ làm công tác thẩm định dự án, báo cáo kinh tế kỹ thuật đầu tư đòi hỏi phải có trình độ chuyên môn nghiệp vụ theo quy định, cán bộ thẩm định phải có kinh nghiệm."
- **vsec_00018:0** — Output so input: "Nhưng trong nhiều" → "Nhiều". Còn khác target chính: "Nhiều" → "Nhưng trong nhiều"; "vân" → "vẫn". TP/FP/FN=0/3/1; không khớp bất kỳ tham chiếu hợp lệ nào.
  - Input: "Nhưng trong nhiều lớp bồi dưỡng vân chưa chú ý đến các phương pháp tích cực."
  - Prediction: "Nhiều lớp bồi dưỡng vân chưa chú ý đến các phương pháp tích cực."
  - Gold chính: "Nhưng trong nhiều lớp bồi dưỡng vẫn chưa chú ý đến các phương pháp tích cực."
- **vsec_00036:0** — Output so input: không đổi token. Còn khác target chính: "dến" → "đến". TP/FP/FN=0/0/1; không khớp bất kỳ tham chiếu hợp lệ nào.
  - Input: "Phấn đấu dến năm 2020, toàn tỉnh có 60% số xã có cơ sở hạ tầng kinh tế xã hội cơ bản đạt tiêu chí NTM."
  - Prediction: "Phấn đấu dến năm 2020, toàn tỉnh có 60% số xã có cơ sở hạ tầng kinh tế xã hội cơ bản đạt tiêu chí NTM."
  - Gold chính: "Phấn đấu đến năm 2020, toàn tỉnh có 60% số xã có cơ sở hạ tầng kinh tế xã hội cơ bản đạt tiêu chí NTM."
- **vsec_00037:0** — Output so input: không đổi token. Còn khác target chính: "như" → "nhu". TP/FP/FN=0/0/1; không khớp bất kỳ tham chiếu hợp lệ nào.
  - Input: "Các nhà kinh doanh báo chí sẽ đưa ra câu hỏi, liệu độc giả ở những vùng sâu, vùng xa chậm phát triển có nhu cầu mua báo hơn như cầu mua nhiều thứ thiết thực hơn."
  - Prediction: "Các nhà kinh doanh báo chí sẽ đưa ra câu hỏi, liệu độc giả ở những vùng sâu, vùng xa chậm phát triển có nhu cầu mua báo hơn như cầu mua nhiều thứ thiết thực hơn."
  - Gold chính: "Các nhà kinh doanh báo chí sẽ đưa ra câu hỏi, liệu độc giả ở những vùng sâu, vùng xa chậm phát triển có nhu cầu mua báo hơn nhu cầu mua nhiều thứ thiết thực hơn."

## Giới hạn

SELECT chỉ có câu lỗi: `clean_change_rate=null`; change rate không đo sửa oan trên câu sạch. Chưa loại trừ overlap huấn luyện. Chưa gán nhãn đầy đủ OCR/Telex/ngữ cảnh/tên/số nên không có tỷ lệ riêng cho các loại này. Giữ nguyên punct_mode=keep và output gốc; không sửa tay để tăng điểm. FINAL chưa mở.
