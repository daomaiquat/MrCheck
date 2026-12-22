# Ba bảng thực nghiệm FINAL cho báo cáo tiếng Việt

Đánh giá trên split **FINAL đã khóa**, theo yêu cầu ngày **20/12/2026**. Các checkpoint, nguồn đề xuất, công thức luật, ngưỡng logistic/Qwen và scorer được khóa trước khi mở các bản ghi FINAL. **Không dùng FINAL để chọn lại cấu hình.** Chỉ điền số khi predictions đủ ID và đã lưu/checksum trước khi chấm; ô chờ không phải điểm 0.

Selection lock (tài liệu/artifact ngoài bản demo) · Kết quả và bằng chứng (tài liệu/artifact ngoài bản demo) · [Bảng SELECT/dev/Wiki comparison trước đó](bang_thuc_nghiem_select_20261220.md) · [Split lock](../../../data_vi/split_lock.json)

## Bảng 1. Chất lượng phát hiện lỗi trên VSEC FINAL

**Tập chấm:** cùng **4.670 câu VSEC FINAL**. Chấm span theo ranh giới ký tự BIO gốc; phép chèn được chấm riêng ở khe. NRL/ProtonX dùng căn chỉnh đầu vào với top-1 để suy ra vị trí sửa, không yêu cầu nội dung sửa đúng khi chấm detector.

| Phương pháp phát hiện | Span precision | Span recall | Span F1 |
| --- | ---: | ---: | ---: |
| Từ điển/quy tắc train | 41,75% | 32,92% | 36,82% |
| NRL top-1 → vùng thay đổi | 84,85% | 64,28% | 73,14% |
| ProtonX v1.4 top-1 → vùng thay đổi | 84,66% | 72,60% | 78,17% |
| **PhoBERT detector seed 7, ngưỡng 0,5** | 82,80% | 79,35% | 81,04% |

Baseline từ điển chỉ dùng từ điển target train và quy tắc âm tiết, chuẩn hóa NFC+casefold, bỏ token số/dấu câu; mỗi token bị đánh dấu là một span riêng. Các model dùng cùng aligner và scorer đã khóa.

Từ điển: span đúng/dự đoán/gold **1824/4369/5540**; gap đúng/gold **0/54**. PhoBERT: span đúng/dự đoán/gold **4396/5309/5540**; gap đúng/gold **0/54**. NRL: span đúng/dự đoán/gold **3561/4197/5540**; gap đúng/gold **0/54**. ProtonX: span đúng/dự đoán/gold **4022/4751/5540**; gap đúng/gold **0/54**.

## Bảng 2. Chất lượng sửa lỗi trên VSEC FINAL

**Tập chấm:** cùng **4.670 câu**, slot scorer `VsecScorer`, `punct_mode=keep`; exact là khớp token với đích chính. Nhánh cục bộ dùng score_v2, margin 0, beam ghép 16/top8. Hai blend giữ cùng proposal, beam nguồn, guard và giải xung đột. Luật giữ ngưỡng **1.0**, margin **0.1** đã chọn trên dev; logistic giữ ngưỡng **0.75**, margin **0.1**.

| Hệ sửa lỗi | FINAL: slot P / R / F0.5 | FINAL: exact câu |
| --- | ---: | ---: |
| Detector + quy tắc/copy | 55,79 / 42,20 / 52,41% | 1.974/4.670 |
| Detector + quy tắc/copy + MLM | 64,68 / 49,51 / 60,95% | 2.270/4.670 |
| NRL top-1 | 78,49 / 64,87 / 75,33% | 2.645/4.670 |
| TungCan ViT5 top-1 | Chưa chấm FINAL | Chưa chấm FINAL |
| ProtonX v1.4 top-1 | 82,55 / 73,07 / 80,46% | 3.047/4.670 |
| Blend cục bộ + ProtonX, chọn bằng luật | 94,90 / 51,19 / 81,05% | 2.319/4.670 |
| **Blend cục bộ + ProtonX + logistic full seed 7** | **94,59 / 55,34 / 82,84%** | **2.526/4.670** |

Thêm MLM tăng slot F0.5 từ **52,41% lên 60,95%** và exact từ **1.974 lên 2.270/4.670**. Trên cùng tập đề xuất blend, logistic tăng **1,78 điểm phần trăm F0.5** và **207 câu exact** so với luật. So với ProtonX top-1, logistic tăng **2,38 điểm phần trăm F0.5** nhờ precision cao hơn, với recall và exact thấp hơn. Chênh lệch F0.5 được tính trước khi làm tròn.

Cả **4.670/4.670** câu rời đều không đủ điều kiện gọi Qwen. TungCan nằm ngoài lượt chạy Bảng 2. Tỷ lệ đổi câu sạch được báo riêng trên dev. Kết quả và số đếm của hai blend (tài liệu/artifact ngoài bản demo) · [Bảng SELECT/dev](bang_thuc_nghiem_select_20261220.md)

## Bảng 3. Ngữ cảnh cấp đoạn trên Wiki FINAL

**Tập chấm:** cùng **1.912 đoạn Wiki FINAL**, **478 đoạn mỗi nhóm sạch/A/B/C**, từ các bài nguồn FINAL. Logistic, proposal, vị trí được hỏi và cặp KEEP/SỬA cố định; hai nhánh Qwen chỉ khác nội dung câu lân cận. Qwen3-1.7B giữ band **0.2**, gap logit **0.5**, trần **512 token**, BF16, thinking=false; không chọn lại từ FINAL.

| Cấu hình | Token P / R / F0.5 | Đoạn sạch bị đổi | Qwen gọi / áp sửa | p95 thời gian/đoạn |
| --- | ---: | ---: | ---: | ---: |
| Logistic từng câu → ghép đoạn, không Qwen | 95,75 / 63,01 / 86,73% | 13/478 | 0/0 | 8,834 s |
| Logistic + Qwen chỉ đọc câu đích | 95,73 / 63,11 / 86,76% | 13/478 | 339/6 | 40,231 s |
| **Logistic + Qwen đọc câu đích và câu lân cận** | 95,54 / 63,26 / 86,69% | 13/478 | 339/21 | 49,644 s |

Độ trễ gồm sinh proposal từ văn bản thô và chọn/ghép, warm-up và nạp model được loại khỏi phép đo. Phần sinh chung được đo một lần cho mỗi đầu vào rồi cộng thời gian chọn/xác minh thực đo của từng cấu hình; không dùng cache proposal giữa các đầu vào và không dùng riêng thời gian forward Qwen làm p95 toàn hệ.

**Thiết bị đo Bảng 3:** CPU, 4 threads, `torch 2.12.1+cu130`, `device=cpu` theo manifest; Qwen BF16. Các số p95 trên là độ trễ CPU của lượt chạy Kaggle này.

Trên Wiki FINAL, Qwen có lân cận so với chỉ đọc câu đích thêm **8 TP**, **7 FP**, exact **804 → 808/1.912**; F0.5 **86,7564% → 86,6940%** (giảm **0,0625 điểm phần trăm**). Cả ba cấu hình đổi **13/478** đoạn sạch (**2,72%**). Kết quả này chưa chứng minh lợi ích riêng của ngữ cảnh về F0.5; giữ cấu hình đã khóa.

**Trạng thái 22/12/2026.** Đã nhập output của cả ba bảng từ `New folder/`, gồm lượt full Bảng 2 cho blend chọn bằng luật và logistic. Các lượt full đã nhập đều chạy trên CPU ở Kaggle.

Đã đối chiếu SHA-256, kiểm ID và văn bản nguồn, chấm lại hai blend từ predictions VSEC và kiểm các số p95, Qwen và đổi đoạn sạch trên Wiki. Kết quả ba bảng được gộp từ báo cáo từng hệ thống theo selection lock gốc (`e41bc2dc…`). Biên bản kiểm tra nhập kết quả (tài liệu/artifact ngoài bản demo)
