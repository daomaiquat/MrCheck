# MrCheck — code và demo final

Repo chứa code sửa lỗi tiếng Việt/Anh, FastAPI, React và tài liệu báo cáo final.
Commit bàn giao chỉ thêm code, cấu hình và tài liệu; giữ nguyên dữ liệu và lịch sử đã có trên main.

- **Việt:** PhoBERT detector → rule/copy/MLM + ProtonX → gộp edit → logistic full seed 7 → Qwen xác minh → ghép đoạn.
- **Anh:** demo T5 + GPT-2 + embedding + NER + DP; mã margin/GECToR giữ để đối chiếu báo cáo.
- **Giao diện:** nhập văn bản/Word, xem hai bản, sửa tay, hoàn tác và xuất văn bản.

[Báo cáo final](docs/bao_cao/dan_y_bao_cao_final_acl.md) · [Ba bảng Việt FINAL](docs/bao_cao/vi/bang_thuc_nghiem_bao_cao_tieng_viet.md) · [Kết quả Anh](en/RESULTS_FINAL.md) · [Kiến trúc](docs/bao_cao/vi/kien_truc_final_tieng_viet.md)

## Chạy demo

Dùng Python 3.12 và Node.js 22. Từ gốc repo trên PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch -r requirements.txt
npm ci --prefix frontend
python -m spacy download en_core_web_sm
.\start-dev.ps1
```

Lệnh spaCy dành cho nhánh Anh. Frontend ở `http://localhost:5173`, API ở `http://127.0.0.1:8000`, Swagger ở `/docs`.
Có thể chạy riêng bằng `python -X utf8 -m scripts.run_api` và `npm run dev --prefix frontend`.

**Checkpoint và tài nguyên runtime được gửi riêng.** Chép đúng cấu trúc theo [hướng dẫn demo](docs/DEMO.md) trước khi kiểm tra văn bản. Demo suy luận dùng các tài nguyên này; corpus train và output thí nghiệm nằm ngoài phần bàn giao mới.

Copy `.env.example` thành `.env` và điền key riêng nếu dùng ngữ pháp Gemini. Thiếu key thì chính tả vẫn chạy, ngữ pháp hiển thị chưa khả dụng. Key chỉ nằm phía server.

API mặc định `vi_mode=edit_qwen`; `edit_logistic` là đối chứng không Qwen. `edit_llm_context`, `rerank8` và `gector` là lựa chọn riêng, không thay số đo FINAL. Lần đầu nạp model có thể chậm; model chạy CPU mặc định.

## Kiểm tra

```sh
python -m pip install -r requirements-dev.txt
python -X utf8 -m scripts.prepare_workspace
python -B -X utf8 -m pytest -q
npm test --prefix frontend
npm run build --prefix frontend
```

`prepare_workspace` dành cho test dữ liệu cũ và không nằm trên đường chạy demo. Test API/model dùng fixture nhỏ; checkpoint thật là tài nguyên ngoài Git.
