# Bàn giao demo MrCheck

Pull code, cài phụ thuộc theo [README](../README.md), rồi nhận thêm bộ checkpoint/runtime riêng. Chép vào gốc repo, giữ nguyên mọi tokenizer, config và manifest trong thư mục model:

```text
checkpoints/vi/phobert-base/
checkpoints/vi/protonx-tc-v1.4/
checkpoints/vi/edit_selector_full_seed7/
checkpoints/vi/llm_selector/Qwen3-1.7B/
runs/vi/spelling_e2e/step3/seed7/checkpoint/
runs/vi/spelling_e2e/step3/seed7/manifest.json
runs/vi/spelling_e2e/h1_resources.json
runs/vi/spelling_e2e/h1_resources.manifest.json
```

Thư mục selector phải có `selector.json`, `manifest.json` và `calibration.json`; gửi nguyên artifact full seed 7. Bộ chạy không tự thay bằng selector smoke. Nếu đặt selector nơi khác, cấu hình `MRCHECK_EDIT_MVP_MODEL_DIR` trong `.env`.

| Cấu hình | Giá trị final |
| --- | --- |
| Selector | Full seed 7, threshold `0.75`, margin `0.10` |
| SHA-256 selector | `cd301f08572c41ac79f6b29218210eecaf8e48c47d235c3718620bc3ff00bf85` |
| Qwen | `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Policy | band `0.20`, logit gap `0.50`, tối đa `512` token |

Cấu hình hiệu chỉnh Qwen được nạp từ `config/vi_edit_qwen.json`. Đây là cấu hình runtime nhỏ; trọng số và từ điển train đầy đủ gửi ngoài Git.

Nhánh Anh cần:

```text
checkpoints/en/t5-base-grammar-correction/
checkpoints/en/gpt2/
```

Cài `en_core_web_sm` theo README. MiniLM `sentence-transformers/all-MiniLM-L6-v2` dùng cache Hugging Face và tải khi cần; lần chạy đầu nhánh Anh cần Internet nếu chưa có cache.

Chạy `start-dev.ps1`, mở frontend và kiểm tra văn bản. `GET /api/health` xác nhận server chạy; nó không xác nhận đủ checkpoint. Thiếu tài nguyên chính tả Việt trả 503 với thông báo kiểm tra checkpoint. Thiếu key Gemini chỉ ảnh hưởng nhánh ngữ pháp Việt.

Có thể dùng `start-dev.ps1 -Check` để kiểm phụ thuộc/cổng, `-NoPreload` khi chỉ xem UI, hoặc `-NoReload` để giữ backend ổn định lúc trình diễn. Không cần huấn luyện hoặc mở dữ liệu FINAL để chạy demo.

Để đọc code theo báo cáo: detector ở `vi/spelling_e2e/detector.py`; proposal/guard/logistic ở `edit_mvp.py`; Qwen ở `edit_qwen.py`; serving tại `api/vi_edit_mvp.py`; tách/ghép dùng offset nguồn trong `common/` và `api/text_diff.py`. Trainer detector và fit logistic được giữ dưới dạng code để đối chiếu phương pháp; tác vụ đo/huấn luyện cần môi trường và artifact riêng.
