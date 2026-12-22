# Nhật ký bàn giao code demo

## 2026-12-23

Bàn giao code final từ mốc main `8673725` bằng commit thường, giữ nguyên lịch sử và mọi file dữ liệu đã có. Phần thêm mới gồm frontend/backend, detector và proposal/merge/logistic/Qwen, code đối chiếu tiếng Anh, cấu hình runtime nhỏ và tài liệu final. Không thêm dataset, checkpoint, prediction, output hoặc file bí mật.

Kiểm tra: **561 test Python đạt, 2 skip**; frontend **33 test đạt**, build production thành công. Smoke offline với checkpoint cục bộ: API Việt trả 200, selector full seed 7 calibrated, không fallback nguồn; Qwen warmup thành công. API Anh trả 200 và sửa `I has a book.` thành `I have a book.`. Đây là smoke kỹ thuật, không đo/chọn lại cấu hình FINAL.

Hướng dẫn cài đặt ở README và `docs/DEMO.md`; trọng số cùng từ điển/manifest runtime gửi riêng. Các log smoke và môi trường kiểm tra giữ cục bộ ngoài Git. Bộ dependency frontend hiện khóa có 4 cảnh báo npm audit; chưa cập nhật dependency trong phạm vi bàn giao code.
