# Bản đồ code demo final

| Đường dẫn | Vai trò |
| --- | --- |
| `api/` | FastAPI, dispatcher, issue theo offset, nhập Word và ngữ pháp Gemini |
| `frontend/` | React/Vite: nhập văn bản, xử lý, duyệt hai bản và hoàn tác |
| `vi/spelling_e2e/` | Detector, rule/copy/MLM, merge/guard, logistic và Qwen |
| `vi/model_pool/`, `vi/model_pool_extra/runner.py` | Registry model và runner ProtonX |
| `vi/serving/` | GECToR Việt tương thích |
| `en/` | T5/DP và code margin/GECToR đối chiếu báo cáo |
| `common/` | Hợp đồng và các bộ tách/ghép/chọn dùng chung |
| `scripts/dev.py`, `scripts/run_api.py`, `start-dev.*` | Chạy frontend và backend |
| `scripts/vi/run_edit_mvp.py`, `vi/spelling_e2e/train_detector.py` | Code fit logistic và trainer detector để đọc cùng báo cáo |
| `docs/bao_cao/` | Dàn ý, kiến trúc, sơ đồ và bảng final |
| `docs/DEMO.md` | Cài đặt và checklist tài nguyên gửi riêng |
| `tests/` | Kiểm thử code, API, offset và dữ liệu cũ |

Giữ nguyên dữ liệu/lịch sử đã có ở mốc main cũ. Bản bàn giao mới không thêm dataset, prediction, checkpoint hay output. Các công cụ lịch sử đã có trên main vẫn thuộc lịch sử dự án; luồng demo theo README và docs/DEMO.md.
