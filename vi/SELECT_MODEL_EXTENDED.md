# Mở rộng SELECT: model, beam oracle và probe

Người dùng yêu cầu mở rộng sau lượt ba model ngày 13/12/2026. Thí nghiệm
mới tách khỏi `vi/model_pool/` và các báo cáo lịch sử. FINAL giữ khóa.

Kế hoạch đã đóng băng trong `model_pool_extra/experiment_lock.json` và
`model_pool_extra/models.json` trước suy luận:

- Hai model thêm: BARTpho base correction và ProtonX legal, mỗi model một
  cấu hình main trên toàn bộ 1.393 ID SELECT.
- Cả năm model: beam 4, trả top-3, không sampling, seed 7, length penalty 1.
  Báo rank 0 như một cấu hình riêng; oracle exact-any-beam và hợp slot đúng
  là trần của pool, không phải điểm top-1 có thể triển khai.
- Cả năm model: cấu hình main trên bộ probe riêng gồm 24 câu sạch, 8 lỗi OCR
  mô phỏng, 8 chuỗi Telex thô và 8 đoạn hai câu có lỗi trật tự từ.
- Batch 1, float32; input không cắt; câu quá dài/lỗi/rỗng fallback câu gốc,
  giữ trong mẫu số. Dự đoán lưu hoàn chỉnh trước khi lệnh score mở gold.

## Model thêm và giả định

**BARTpho base.** Checkpoint
[`bmd1905/bartpho-syllable-base-vietnamese-correction`](https://huggingface.co/bmd1905/bartpho-syllable-base-vietnamese-correction/tree/8f0aa6fe8357e000ee039b3fa38dd2525ea94e4e),
revision `8f0aa6fe8357e000ee039b3fa38dd2525ea94e4e`. Repository không có model
card/khai báo license. Dùng BartphoTokenizer đúng dict/SentencePiece của
checkpoint, input trực tiếp không prefix. Giả định cố định: main beam 4,
input tối đa 512, output tối đa 256 token mới; đây không phải cấu hình được
tác giả khuyến nghị. Không tự suy ra corpus fine-tune từ tên người đăng.

**ProtonX legal.** Checkpoint
[`protonx-models/protonx-legal-tc`](https://huggingface.co/protonx-models/protonx-legal-tc/blob/2007b3f3e577dcbebf0e5c435bfe041584920cd1/README.md),
revision `2007b3f3e577dcbebf0e5c435bfe041584920cd1`. Theo Quick Usage: không
prefix, main beam 10, input/output 160 token. Card cũng nêu giới hạn khác ở
phần Training Details; chọn ví dụ inference cụ thể và ghi giới hạn thực.
Không dùng truncation hay vendor postprocessing. Tokenizer JSON công bố được
kiểm SHA; repo không có `spiece.model` nên không tuyên bố parity SentencePiece
như ba model cũ. Card ghi license v1.3-NC, bản đầy đủ nằm trong checkpoint.

## Probe và giới hạn

Tệp `data_vi/fixtures/model_pool_diagnostics_v1/` là bộ **tự soạn để kiểm
tra chức năng**, được khóa SHA trước suy luận; không phải mẫu ngẫu nhiên,
benchmark độc lập lớn hay dữ liệu OCR/keyboard thu thập ngoài thực tế.
Script tái tạo: `scripts/build_vi_model_diagnostics.py`; không chạy lại để
đổi lock của một lượt đã chạy.

OCR có nhầm hình dạng chữ, thiếu dấu, ký tự chữ-số và Unicode trông giống
nhau. Telex là chuỗi phím chưa qua IME, khác với teencode và lỗi gõ trong
văn bản đã có dấu. Ngữ pháp có hai câu liên quan, đưa chung vào model; chỉ
đo khớp tham chiếu cho lỗi trật tự từ, chưa chứng minh suy luận liên câu.
Một tham chiếu cố định có thể từ chối cách diễn đạt khác vẫn hợp lệ.

Câu sạch có 24 câu/đoạn tự soạn, gồm tên, số, giờ, mã và dấu câu. Báo số câu
bị đổi và exact/token-exact; không suy ra mức an toàn trên quần thể văn bản.
Các kết quả này không thay thế `clean_change_rate=null` của SELECT lỗi.

## Chạy và kiểm tra

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.package_vi_select_extended --output artifacts/vi_select_extended_v1.zip
```

Upload notebook cùng tên `.ipynb` lên Colab, chọn T4, chạy setup/upload ZIP,
chạy thí nghiệm rồi tải ZIP kết quả. Mỗi task có smoke 6 câu kiểm runtime,
sau đó full. Nếu một task lỗi, summary ghi lỗi và giữ artifact; không gán
điểm bằng 0. Các task khác vẫn tiếp tục.

[Notebook thực thi](https://colab.research.google.com/drive/1zX0ecxnalSRO3GtTbCYDePIiY5HTRI9X).
Bundle ban đầu: `831ce2f79be1f00cc9f65c4f944212f1b676038fcc8a547b6743eeaafe24252f`.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.verify_vi_select_extended <ket-qua.zip> --output runs/vi/extended_verified
.\.venv\Scripts\python.exe -X utf8 -m scripts.audit_vi_select_overlap --output runs/vi/select_overlap_audit
```

Nếu cần lấy lại reference public để audit trên máy mới:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-vi-audit.txt
.\.venv\Scripts\python.exe -X utf8 -m scripts.fetch_vi_overlap_references
```

`vi/data/select_overlap_sources_v1.json` ghim 7 tệp public, revision, URL và
SHA-256. Fetch chỉ tải dữ liệu, kiểm hash và không thực thi source nhận về.
Các tệp train của repo cần có riêng; nguồn thiếu được ghi rõ trong report.
Reference public đầy đủ vào khoảng 1,4 GB, không bao gồm weights.

Verifier không thực thi source trong ZIP. Nó kiểm model/source/output SHA,
đúng cấu hình/tập ID/text gốc, fallback và rank, rồi chấm lại toàn bộ rank 0,
oracle slot/exact và từng nhóm probe. Chỉ kết quả đã tải về và kiểm lại mới
được gọi là hoàn thành.

## Overlap

Quét input và primary target SELECT với các bản public NRL train/val, BMD
và các tệp train của repo, cùng những nguồn ProtonX dẫn tới: coung21,
GreenNode, legal documents và financial reports. Normalization: NFC, lowercase, Unicode word regex;
exact bỏ khác biệt dấu câu/khoảng trắng. N-gram là 8 token liên tiếp, chỉ là
cờ rà soát. Lưu ID, nguồn, số hàng đã quét và checksum, không đổi split lock.

Kiểm riêng cả câu trùng nguyên một field và câu chuẩn hóa từ 6 token trở
lên nằm bên trong field dài hơn. Chỉ đọc cột text của Parquet; HTML được
bỏ markup/style/script bằng parser, không chạy JavaScript. Match của những
tiêu đề/cụm hành chính ngắn phổ biến cần được diễn giải theo độ dài và ngữ
cảnh, không tự suy ra model đã học thuộc.

Card NRL nêu 545.000 cặp ở phần Training, trong khi tệp train public được
ghim có 459.478 dòng. Audit kiểm toàn bộ bản public đó, chưa xác nhận được
đó là toàn bộ dữ liệu đã dùng để train checkpoint. Các nguồn ProtonX công
khai là nguồn thô; không có toàn bộ công thức phối trộn/augmentation private.

Không có hit không chứng minh không nhiễm huấn luyện: corpus private, các
vòng continued training và base pretraining chưa được kiểm đầy đủ. Nguồn
train của repo cũng không đồng nghĩa nguồn train của checkpoint công khai.
