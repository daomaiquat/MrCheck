# Kiến trúc FINAL cho nhánh tiếng Việt

Nhánh bàn giao sửa **chính tả tiếng Việt** trên đầu vào một hoặc nhiều câu. Hệ trả văn bản đã sửa và danh sách đề xuất ở offset của nguyên văn để người dùng có thể duyệt hoặc hoàn tác. Kiến trúc FINAL gồm hai nguồn đề xuất, logistic chọn edit và Qwen rà lại tối đa một phương án sát ngưỡng. Theo yêu cầu chấm FINAL ngày **20/12/2026**, các artifact và ngưỡng hiện có đã được khóa trước khi mở bản ghi FINAL; không hiệu chỉnh lại từ FINAL. Selection lock (tài liệu/artifact ngoài bản demo). Đã nhập và xác minh đủ ba bảng FINAL ngày 22/12/2026. Các lượt full đã nhập chạy CPU trên Kaggle. [Kết quả FINAL](bang_thuc_nghiem_bao_cao_tieng_viet.md).

## Luồng xử lý

```mermaid
flowchart TD
    Input["Văn bản gốc · tách câu và lưu offset"] --> Detector["PhoBERT detector · mở vùng và khe nghi lỗi"]
    Input --> ProtonX["ProtonX v1.4 · beam 4, giữ tối đa 3 đề xuất"]
    Detector --> Local["Quy tắc, copy và PhoBERT MLM"]
    ProtonX --> Align["Căn câu sinh với câu gốc thành nhóm edit"]
    Local --> Guard1["Gộp nhóm trùng và lọc Guard 1"]
    Align --> Guard1
    Guard1 --> Logistic["Đặc trưng ứng viên và logistic full seed 7"]
    Logistic --> Base["Chọn các nhóm tương thích · Guard 2"]
    Base --> Eligible{"Một đề xuất sát ngưỡng có câu lân cận?"}
    Eligible -->|"Có"| Qwen["Qwen3-1.7B · chấm KEEP và SỬA với tối đa 3 câu"]
    Eligible -->|"Không"| Output["Áp edit vào offset gốc · trả văn bản và issue"]
    Qwen -->|"SỬA đủ điểm và qua guard"| Output
    Qwen -->|"KEEP, quá ngân sách hoặc lỗi"| Output
```

| Bước | Thiết kế |
| --- | --- |
| **Giữ nguyên nguồn** | Chia câu theo ranh giới, lưu span `[start, end)` tính theo ký tự Unicode. Ngữ cảnh luôn lấy từ văn bản gốc. |
| **Đề xuất cục bộ** | Detector PhoBERT mở span và khe. Quy tắc, copy và MLM đề xuất thao tác ở các vùng đã mở. |
| **Đề xuất ProtonX** | Dùng các beam hoàn chỉnh, căn với câu gốc thành các nhóm edit. Beam có thể bổ sung vị trí detector chưa mở. |
| **Guard 1 và đặc trưng** | Gộp nhóm cùng phép sửa, giữ nguồn và thứ hạng. Guard lọc các thay đổi định dạng và vi phạm quy tắc bảo toàn nội dung. Logistic nhận đặc trưng detector, nguồn sinh, hình thức edit và điểm PhoBERT MLM của đề xuất. |
| **Bộ chọn logistic** | Chấm theo nhóm, xét ngưỡng, margin với nhóm cạnh tranh và xung đột span. Guard 2 kiểm cả câu sau khi ghép các nhóm đã chọn. Nếu nguồn sinh lỗi hoặc câu không qua Guard 2, tuyến logistic giữ câu gốc. |
| **Bộ xác minh Qwen** | Xét nhóm qua Guard 1 nhưng dưới ngưỡng logistic, có đúng một edit thay chuỗi chữ, tương thích với các sửa đã nhận và có câu lân cận. Trên cả đầu vào, chỉ chọn một đề xuất sát ngưỡng nhất. Dùng câu trước và câu sau trong cùng khối, dừng ở dòng trắng. |
| **Dựng đầu ra** | `A/KEEP` là kết quả logistic. `B/SỬA` thêm đúng edit được hỏi vào A. Guard 2 và kiểm ranh giới bảo vệ phương án B. Qwen chấm hai nhãn token đơn bằng một forward, tắt thinking. Hệ áp edit theo offset nguồn. Issue dùng `verbatim` để giữ dấu cách và ký tự ngoài span. |

[Mã sinh và chọn edit](../../../vi/spelling_e2e/edit_mvp.py) · [Mã xác minh Qwen](../../../vi/spelling_e2e/edit_qwen.py) · [API và issue](../../../api/vi_edit_mvp.py)

## Cấu hình đã khóa cho FINAL và trạng thái triển khai

| Thành phần | Cấu hình và bằng chứng |
| --- | --- |
| **Bản logistic đối chứng** | Artifact full seed 7. Ngưỡng `0,75`, margin cạnh tranh `0,10`. Logistic được fit từ proposal train, checkpoint của các nguồn đề xuất được giữ cố định trong phép fit. Checksum artifact trong lock (tài liệu/artifact ngoài bản demo) |
| **Qwen** | `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, BF16, hai nhãn A/B, prompt tối đa 512 token. Mỗi đầu vào có tối đa một lần gọi. |
| **Ngưỡng Qwen đã hiệu chỉnh** | Dải mở `0,20` ngay dưới ngưỡng logistic. Thêm edit khi `logit(B) − logit(A) ≥ 0,50` và phương án qua guard. Trên 956 đoạn Wiki calibration, Qwen được gọi 191 lần, thêm 19 edit, tăng 16 TP và 3 FP. F0.5 tăng từ 90,08% lên 90,19%, cả hai đổi 8/239 đoạn sạch. [Artifact hiệu chỉnh](../../../config/vi_edit_qwen.json) |
| **Backend đang phục vụ** | API và giao diện mặc định gửi `edit_qwen` tới `POST /api/check`. Backend dùng artifact full seed 7 ở `checkpoints/vi/edit_selector_full_seed7/` và đọc ngưỡng `0,20/0,50/512` từ cấu hình hiệu chỉnh. Backend kiểm checksum selector, model và prompt trước khi dùng Qwen. Startup nạp Qwen ở nền, trạng thái xem ở `GET /api/readiness`. Có thể trỏ `MRCHECK_EDIT_MVP_MODEL_DIR` đến artifact full seed 7 khi chạy từ thư mục khác. [API](../../../api/main.py) · [Cấu hình hiệu chỉnh được nạp khi chạy](../../../config/vi_edit_qwen.json) |
| **Khóa FINAL** | Đã lưu `final/20261220_v2_imported_20261221/selection_lock.json`: seed 7, artifact logistic, ngưỡng 0,75/0,10; Qwen 0,20/0,50/512; revision/hash model/tokenizer/prompt, code, guard, tài nguyên train và checksum split. Smoke ngoài FINAL đã kiểm hai nhánh cục bộ khớp kết quả dev cũ và blend/Qwen model thật chạy được. Không đổi checkpoint hay chọn lại ngưỡng trên FINAL. Runner FINAL (tài liệu/artifact ngoài bản demo) |

## Cơ chế cần chứng minh trong báo cáo

Với câu **“Tôi mở lọ mực trên kệ.”**, cùng hai phương án *mực / mật* có thể cho hai quyết định, tùy câu kế tiếp kể việc chấm ngòi bút hay việc pha một thìa với nước ấm. Đây là ví dụ kiểm cơ chế với tập ứng viên cố định. Qwen thật ở smoke UTF-8 giữ nguyên cả hai vế ở cấu hình thử nghiệm. Để quy phần cải thiện cho **ngữ cảnh lân cận**, cần so Qwen chỉ đọc câu đích với Qwen đọc thêm các câu lân cận trên đúng cùng vị trí và ứng viên. Nhật ký smoke và hiệu chỉnh (tài liệu/artifact ngoài bản demo) · [Danh mục bảng thực nghiệm](bang_thuc_nghiem_bao_cao_tieng_viet.md)

## Đường chấm FINAL

1. Dùng **Wiki comparison** để báo kết quả độc lập của cấu hình Qwen đã hiệu chỉnh. Giữ logistic full làm đối chứng và ghi riêng kết quả đối chứng có/không câu lân cận. Các trường hợp thiếu câu lân cận dùng quyết định logistic, gồm tuyến VSEC câu rời.
2. Lưu lock trước khi mở FINAL. Runner dự đoán chỉ đọc ID, văn bản và span đầu vào. Lưu prediction, issue, trace và hash trước khi runner chấm đọc gold. Kiểm đúng tập ID, offset, fallback và scorer.
3. Báo riêng **VSEC FINAL 4.670 câu** theo slot và **Wiki FINAL 1.912 đoạn** theo token, gồm 478 đoạn mỗi nhóm sạch/A/B/C. Dùng `punct_mode=keep` cho VSEC. Nếu đưa ViLexNorm vào phạm vi báo cáo, khóa trước cách chấm cho 1.045 câu FINAL của nguồn này và trình bày riêng. [Split lock](../../../data_vi/split_lock.json)

Ngữ pháp Việt trong ứng dụng chạy riêng qua [Gemini API](llm_grammar_api.md). Pipeline nghiên cứu grammar/semantic cũ được lưu ngoài cây final. Báo cáo LoRA NO-GO (tài liệu/artifact ngoài bản demo) được giữ làm bằng chứng lịch sử.
