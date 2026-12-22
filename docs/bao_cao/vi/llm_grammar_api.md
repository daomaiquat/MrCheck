# Kiểm tra ngữ pháp tiếng Việt bằng LLM API

Nhánh phục vụ ứng dụng, bổ sung theo yêu cầu ngày 22/12/2026. Phần chính tả
tiếp tục dùng selector đã chọn. Pipeline ngữ pháp BARTpho và các báo cáo nghiên
cứu cũ vẫn được giữ để tái lập; số liệu cũ không đại diện cho nhánh LLM mới.

## Cấu hình

Cài dependencies trong `requirements.txt`. Từ gốc repo:

```powershell
Copy-Item .env.example .env
```

Điền key trong `.env` bằng trình soạn thảo:

```dotenv
GEMINI_API_KEY=your-key-here
MRCHECK_GRAMMAR_MODEL=gemini-3.5-flash-lite
MRCHECK_GRAMMAR_THINKING=MINIMAL
MRCHECK_GRAMMAR_DEADLINE=6
```

Chạy `python -X utf8 -m scripts.run_api` hoặc `start-dev.ps1`. Entry point tự
nạp `.env` ở gốc repo. Nhánh ngữ pháp cũng đọc trực tiếp file này mỗi request,
không phụ thuộc thư mục chạy lệnh hay entry point. Biến môi trường không rỗng
đã có trong tiến trình được ưu tiên hơn `.env`; nếu thay giá trị đã nạp vào
tiến trình từ lần khởi động thì khởi động lại backend để nhận giá trị mới. Không dùng tiền tố `VITE_`
cho key. `.env` được Git bỏ qua. Không cần key để chạy kiểm thử mock.

Model có thể đổi qua cấu hình. Nếu thử `gemini-3.8-flash`, đặt thinking `LOW`
vì model đó không hỗ trợ `MINIMAL`. Mặc định là cấu hình thử nghiệm, chưa có
kết luận chất lượng hoặc p95 trên tiếng Việt cho đến khi đo với key thật.

## Xét lại edit chính tả bằng ngữ cảnh

Giao diện dùng `vi_mode: "edit_llm_context"` cho tiếng Việt. PhoBERT detector, nguồn cục bộ và ProtonX vẫn tạo ứng viên. Logistic chọn kết quả ban đầu. Khi hai nguồn bất đồng hoặc điểm gần ngưỡng, Gemini đọc câu đích và câu lân cận cùng khối rồi trả ID của phương án đã có. Backend kiểm tra ID, ràng buộc và offset trước khi áp edit. Các nhóm edit phụ thuộc được giữ cùng nhau.

Chế độ dùng cấu hình Gemini ở trên cho bước xét lại chính tả. Nếu thiếu key, kết nối lỗi hoặc không nhận được lựa chọn hợp lệ, kết quả logistic được dùng tại các vị trí tương ứng. `meta.llm_review` cho biết số vị trí đủ điều kiện, số đã xét và số quyết định được thay đổi. Câu sạch không có vị trí cần xét sẽ dùng kết quả cục bộ. Để chỉ thử chính tả qua `POST /api/check`, gửi `{"lang":"vi","vi_mode":"edit_llm_context","vi_grammar":false,"text":"..."}`.

## API và giao diện

- Chỉ có hai `issues[].category`: `spelling` và `grammar`. Bỏ trường `tier`,
  nhóm `structure`, và suy diễn loại lỗi bằng số token thay đổi.
- `POST /api/check`: body cũ cộng `vi_grammar` mặc định `true`. Với tiếng Việt,
  chạy chính tả và ngữ pháp đồng thời. `corrected_text` là bản đề xuất dựng từ
  các issue không xung đột, không có nghĩa người dùng đã chấp nhận.
- `POST /api/check` với `vi_grammar: false`: chỉ gọi pipeline hiện có.
- `POST /api/check/grammar`: body `{"text": "...", "lang": "vi"}`; `lang`
  có thể bỏ để backend tự nhận diện. Trả `original_text`, `issues`, `meta`.
  Không nạp checkpoint chính tả. Tiếng Anh trả `not_applicable` và không gọi LLM.
- Frontend chuyển từ trang nhập sang `/processing`, nhận diện ngôn ngữ rồi
  gọi hai endpoint đồng thời với `vi_grammar: false` ở request đầu. Mỗi bước
  hiển thị trạng thái thực; khi hai nhánh kết thúc, chuyển kết quả có sẵn sang
  `/fix`, không gọi lại API. Các gợi ý không xung đột được áp dụng ngay lần đầu;
  người dùng có thể hoàn tác từng chỗ hoặc tất cả. Bộ lọc Chính tả/Ngữ pháp và
  hai cột Bản gốc/Bản đã sửa được giữ. Hủy xử lý trả lại nội dung đã nhập;
  nếu cả hai nhánh chưa kiểm tra được thì ở lại màn hình lỗi để thử lại.
- Gợi ý xung đột được giữ trong `alternatives` ở response tổng hợp, hoặc phần
  “Phương án sửa khác” trên UI. Không ghép hai edit cùng vị trí. Khi đổi phương
  án, giữ tính toàn vẹn các nhóm edit phụ thuộc của selector chính tả.
- `issue_counts` chỉ đếm `issues` đang hiển thị: `{all, spelling, grammar}`.

`meta.grammar` trong response tổng hợp, hoặc `meta` của endpoint ngữ pháp:

| Status | Ý nghĩa |
| --- | --- |
| `complete` | Mọi chunk đã nhận output đúng schema; gợi ý không phù hợp vẫn được lọc bỏ |
| `partial` | Có chunk hoàn tất nhưng vẫn còn chunk lỗi API, timeout hoặc output không hợp lệ |
| `unavailable` | Chưa có key, cấu hình lỗi, lỗi API hoặc output không hợp lệ |
| `timeout` | Hết hạn mà chưa có chunk hoàn tất |
| `disabled` | Request tổng hợp tắt nhánh ngữ pháp |
| `not_applicable` | Endpoint ngữ pháp nhận đầu vào tiếng Anh |

Có `model`, `elapsed_ms`, `chunks_total`, `chunks_checked`, `cache_hits`,
`rejected_edits`, `rejection_reasons`, `failure_reasons`, `conflict_count`. `complete` mô tả việc xử lý xong, không phải
chứng nhận văn bản hoàn toàn đúng. Không hiển thị “không có lỗi” khi chưa kiểm tra.

Lọc đề xuất không đồng nghĩa bỏ sót một chunk: nếu đã xử lý tất cả các chunk,
trạng thái vẫn là `complete` và thông báo nêu số đề xuất bị bỏ qua. Các bộ lọc
tên riêng, số liệu, phủ định, anchor và span được giữ nguyên. `rejection_reasons`
đếm nguyên nhân như `protected_numbers`, `source_quote_ambiguous`; không chứa
văn bản hay key. `failure_reasons` đếm theo chunk: `timeout`, `rate_limit`,
`auth_error`, `provider_error`, `transport_error`, `invalid_response`,
`output_truncated`, `blocked_response`. Khi chưa kiểm tra hết, thông báo nêu
số phần đã xử lý/tổng số và nguyên nhân cụ thể; không gộp chung thành “cần xác minh”.

## Độ trễ và kiểm tra đầu ra

`api/vi_grammar.py` gọi Gemini REST `generateContent`, structured JSON, một lượt
phát hiện và đề xuất sửa. Chia tối đa 6 câu hoặc khoảng 1.200 ký tự/chunk, có
ngữ cảnh hai phía, tối đa 3 request đồng thời mỗi lượt kiểm tra. Một câu dài
không bị cắt giữa chừng. Deadline mặc định 6 giây cho TOÀN BỘ nhánh, kể cả chờ
semaphore; hủy các request chưa xong và giữ kết quả chunk đã hoàn tất. Không
retry nối tiếp trên đường tương tác. Giới hạn output 2.048 token/chunk; output
bị cắt hoặc bị nhà cung cấp chặn được coi là chưa kiểm tra được.

Cache RAM tối đa 256 chunk, TTL 5 phút; key gồm model, thinking, phiên bản
prompt, ngữ cảnh, nguyên văn và danh tính API key. Không lưu tài liệu trên đĩa.
Không cache lỗi/timeout hoặc output có edit bị loại. Thay đổi ngữ cảnh sẽ làm
mất cache của chunk liên quan. Reload hoặc khởi động lại xóa cache.

LLM trả `sentence_id`, trích dẫn `before` nguyên văn duy nhất, `after`, loại
ngữ pháp và lý do ngắn. Backend tự xác định span Python `[start, end)` trên
văn bản gốc, không chuẩn hóa sau khi tính offset. Phép chèn dùng trích dẫn có
ngữ cảnh; backend bỏ phần không thay đổi và áp replacement theo `verbatim`.
Loại quote mơ hồ, sai sentence ID, edit chồng lấn, đổi ranh giới câu, đổi số,
đổi phủ định và đổi token viết hoa. Bộ bảo vệ tên riêng cố ý bảo thủ, có thể
bỏ qua sửa đúng ở đầu câu; các kiểm tra này không chứng minh bảo toàn ngữ nghĩa.
Lý do/đầu ra LLM không được thực thi; nội dung người dùng được gửi như dữ liệu.
Không đưa key, raw provider error body hoặc nội dung tài liệu vào thông báo lỗi.

## Kiểm chứng

```powershell
python -X utf8 -m pytest -q tests/test_api_contract.py tests/test_vi_grammar.py tests/test_word_import.py
cd frontend
node --test --experimental-test-isolation=none src/*.test.js
npm run build
```

Các kiểm thử API dùng HTTP mock, không gọi dịch vụ tính phí. Sau khi có key,
cần đo p50/p95 end-to-end, tỷ lệ sửa nhầm câu đúng, precision/recall và mức giữ
nguyên nghĩa trên bộ dev có người duyệt; không sử dụng FINAL để chỉnh prompt.
Ghi kết quả mới vào `progress.md` trước các công việc tiếp theo. Mục tiêu dự
kiến cho đoạn 300–800 ký tự là p50 ≤2 giây, p95 ≤5 giây ở nhánh ngữ pháp; chưa
đo và chưa cam kết SLA. Thời gian chính tả local được đo riêng.

Tài liệu nhà cung cấp đã đối chiếu:
[model](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite),
[generateContent](https://aistudio.google.com/api-reference/generate-content),
[thinking](https://aistudio.google.com/docs/thinking),
[structured outputs](https://aistudio.google.com/docs/structured-output).
