# MrCheck Frontend

Giao diện React + Vite nối API sửa lỗi thật của backend `api/`.
Trang chủ lấy bố cục từ HCI `MinimalHomepage`; màn kiểm tra thay cho
`MinimalReadingView`, dùng thiết kế chia đôi đã tích hợp trong `src/pages/FixResult.jsx`.
Màu nền và phông chữ theo HCI; màu đánh dấu lỗi theo mẫu Stitch.

## Chạy

Từ gốc repo, chạy FE và BE cùng lúc trên Windows:

```powershell
.\start-dev.ps1
```

Cũng có thể chạy `start-dev.cmd` hoặc `python -X utf8 -m scripts.dev`.
Script dùng môi trường Python đang kích hoạt; bản PowerShell ưu tiên `.venv`
trong repo nếu chưa kích hoạt môi trường nào. Nhấn `Ctrl+C` để dừng cả hai dịch vụ.

- `.\start-dev.ps1 -Install`: cài `requirements.txt` và chạy `npm ci` trước khi khởi động.
- `.\start-dev.ps1 -Check`: chỉ kiểm tra dependencies và hai cổng.
- `.\start-dev.ps1 -NoPreload`: bỏ nạp Qwen ở nền lúc khởi động, phù hợp khi chỉ xem UI.
- `.\start-dev.ps1 -NoReload`: tắt tự khởi động lại backend khi sửa code.

Bản Python nhận các cờ tương ứng `--install`, `--check`, `--no-preload`,
`--no-reload`. Script không tải checkpoint hoặc tái tạo dữ liệu.
`-Install` cài vào Python đang được chọn; nên tạo/kích hoạt virtualenv trước
khi dùng trên máy mới và cài PyTorch phù hợp thiết bị theo hướng dẫn repo.

Địa chỉ: frontend `http://127.0.0.1:5173`, API `http://127.0.0.1:8000`,
Swagger `http://127.0.0.1:8000/docs`. Nếu cổng đang bận, script báo lỗi và
không dừng tiến trình đang dùng cổng đó.
Đổi cổng bằng `.\start-dev.ps1 -BackendPort 8001 -FrontendPort 5174`
(Python: `--backend-port 8001 --frontend-port 5174`); proxy frontend tự trỏ
đúng backend được chọn.

Nếu muốn chạy riêng từng phần:

Terminal 1 — backend (từ gốc repo):

```bash
python -X utf8 -m scripts.run_api
```

Terminal 2 — frontend:

```bash
cd frontend
npm install
npm run dev
```

Mở `http://localhost:5173`. Vite proxy `/api/*` sang `http://127.0.0.1:8000`.

## Luồng màn hình

- `/` (Trang chủ): dán văn bản, tải tệp Word `.docx` hoặc chọn văn bản mẫu → bấm **Kiểm tra văn bản**. Ngôn ngữ
  vi/en do backend `/api/detect` xác định (có fallback phía client); văn bản
  chuyển sang trang kết quả qua navigation state và `sessionStorage`.
- `/processing` (Đang xử lý tài liệu): nhận diện ngôn ngữ và chạy hai nhánh kiểm
  tra đồng thời. Trạng thái từng bước cập nhật theo request thật; có thể quay
  lại văn bản để hủy hoặc thử lại khi cả hai nhánh lỗi.
- `/fix` (Trình sửa lỗi): nhận kết quả đã xử lý, không gọi lại API, hiển thị hai khung Bản gốc /
  Bản đã sửa, căn các đoạn cùng hàng trong một vùng cuộn. Nhấp từ ở bên nào
  cũng mở gợi ý: xem lý do, hoàn tác theo nhóm phụ thuộc hoặc sửa tay.
  Có lọc Chính tả/Ngữ pháp, chuyển gợi ý trước/sau, áp dụng từng gợi ý hoặc tất cả, hoàn tác tất cả,
  bật/tắt đánh dấu, sao chép và tải bản sạch `.txt`.
- Nút **Giao diện** ở thanh thao tác mở cửa sổ tùy chỉnh có xem trước trực tiếp;
  không còn sidebar ở cả hai bên. Cửa sổ giữ 6 theme và 6 phông của HCI, cỡ chữ, giãn dòng/chữ/từ,
  độ rộng trang. Cài đặt dùng chung và lưu ở `mrcheck_display` trong localStorage.
  Không ghép các chức năng đọc to, nhắc nhở, theo dõi mắt, tóm tắt, câu hỏi hay tài khoản.
- Popup sửa lỗi bám cạnh từ đã chọn, tự đổi vị trí để nằm trong màn hình; trên
  điện thoại mở dạng bảng ở dưới. Giữ UX HCI: không nhảy vị trí khi nhấp từ đang
  thấy, đóng bằng Escape/nhấp ngoài, trả focus về từ hoặc nút mở, Tab/Shift+Tab
  trong cửa sổ tùy chỉnh. Phần sửa tay chỉ mở khi bấm **Chỉnh sửa đề xuất**.
  `Alt+↑` / `Alt+↓` chuyển gợi ý; thông báo thao tác tự đóng và hiệu ứng tôn trọng
  cài đặt giảm chuyển động của thiết bị.

## API contract

`POST /api/check` với body `{"text": "...", "lang": "vi|en|null}`. Response
gồm `issues[]` — mỗi lỗi có `category`, `wrong`, `right`, `reason` và `span
[start, end)` theo chỉ số ký tự trong `original_text`. Chi tiết schema nằm ở
`api/schemas.py`; logic áp span tái dựng bản kết quả nằm ở `src/applyIssues.js`
(bản JS của `api/text_diff.apply_issues`).

API chỉ có `issues[].category`: `"spelling"` (Chính tả, đỏ) hoặc `"grammar"`
(Ngữ pháp, xanh dương). Không còn `tier` hay phân nhóm chắc chắn/nghi ngờ.
Response có `issue_counts: {all, spelling, grammar}`; danh sách `alternatives`
giữ các phương án xung đột, không cộng vào số issue đang hiển thị.

Với tiếng Việt, màn hình xử lý gọi `/api/check` cùng `vi_grammar: false` và
`/api/check/grammar` đồng thời, rồi chuyển sang bản sửa khi hai nhánh kết thúc. Backend hỗ
trợ `vi_grammar: true` (mặc định) để client khác lấy kết quả tổng hợp trong một
request. Cấu hình `GEMINI_API_KEY` ở `.env` gốc repo (copy `.env.example`) rồi
khởi động lại API. Không cấu hình key thì chính tả vẫn chạy; giao diện báo
ngữ pháp chưa được kiểm tra. Key không được đưa vào biến `VITE_`.

Các gợi ý không xung đột được áp dụng ngay trong lần mở kết quả đầu tiên. Người
dùng có thể hoàn tác từng chỗ hoặc tất cả. Lọc theo loại không thay đổi văn bản.
Hai cột Bản gốc/Bản đã sửa giữ vị trí; bản sửa cập nhật theo lựa chọn người dùng.
Các trạng thái thiếu key, lỗi API, timeout và kiểm tra một phần hiển thị riêng,
không được hiểu là văn bản không có lỗi. Gợi ý cùng vị trí nằm trong “Phương án
sửa khác”; chọn phương án thay thế giữ nguyên nhóm edit phụ thuộc.

Chi tiết: [Ngữ pháp tiếng Việt qua LLM API](../docs/bao_cao/vi/llm_grammar_api.md).

Phông Lexend, Merriweather và OpenDyslexic được chép cùng giấy phép từ các gói
`@fontsource` của HCI vào `public/fonts/`. Inter và Material Symbols nạp giống HCI
qua Google Fonts. Nhập tệp chỉ hỗ trợ Word `.docx`; không nhận `.doc`, PDF, ảnh hay `.txt`.

`POST /api/import/word`: multipart/form-data, trường `file` chứa `.docx` (tối đa
10 MB). Trả `{text, title, word_count}`; tên tài liệu lấy từ tên tệp. Văn bản giữ
nguyên Unicode, khoảng trắng trong run, tab, xuống dòng và thứ tự đoạn/bảng; không
giữ định dạng Word. Nhập tệp không chạy model. Tệp lỗi hoặc văn bản vượt 6.000 ký
tự trả 422; tệp quá lớn trả 413. Cài `requirements.txt` để có `python-multipart`.

## Ghi chú model

- Tiếng Anh: pipeline đầy đủ (T5 sinh ứng viên + GPT-2 chấm trôi chảy +
  MiniLM tương đồng + spaCy NER + tầng chọn).
- Tiếng Việt: luồng từ trang chủ giữ mặc định `edit_qwen` hiện có của MrCheck.
  Có thể đối chiếu qua URL `/fix?vi_mode=edit_logistic`, `rerank8` hoặc `gector`.
  `edit_llm_context` là biến thể Gemini, chưa có kết quả FINAL. Checkpoint và
  artifact logistic theo [hướng dẫn demo](../docs/DEMO.md).
  H1 chấm các câu trong top8 bằng Qwen3-1.7B local đã ghim,
  chưa hiệu chỉnh chất lượng. Thiếu model trả thông báo 503; không tự đổi model.
  Chuẩn bị model/tài nguyên theo [hướng dẫn H1](../docs/DEMO.md).
  API nhận `vi_mode: "edit_qwen" | "edit_logistic" | "edit_llm_context" | "rerank8" | "gector"`; issue H1 dùng
  `application: "verbatim"` để giữ chính xác khoảng trắng và offset Unicode.
  Backend mặc định CPU BF16, batch 1 và 4 threads, đọc model tại
  `checkpoints/vi/llm_selector/Qwen3-1.7B/` và kiểm checksum trước khi nạp.

Build production: `npm run build` (kết quả trong `dist/`).
