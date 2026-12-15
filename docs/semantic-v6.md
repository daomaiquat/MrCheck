# MrCheck • Thử nghiệm V6 chạy trên máy

## Câu hỏi báo cáo

Khi đã giới hạn chặt các kiểu sửa được phép, ta còn cần một lượt gọi Gemini để đề xuất những thay đổi đó không? V6 thử tạo trực tiếp các phương án sửa bằng Python. Phiên bản này dùng lại V4 và lớp kiểm tra của V5.6, không tự gửi văn bản ra ngoài. V5.6 vẫn sẵn có để đối chiếu.

## Kết quả chạy lại từ dự đoán đã lưu

| Cấu hình | Khớp hoàn toàn /128 | Precision | Recall | F1 | VGEC sạch bị đổi /100 | Wiki đổi /478 |
|---|---:|---:|---:|---:|---:|---:|
| V4 | 16 | 94,44% | 6,97% | 12,98% | 0 | 15 |
| V5.6 chỉ dùng luật có sẵn | 16 | 90,00% | 7,38% | 13,64% | 0 | 16 |
| V5.6 dùng đề xuất Gemini đã lưu và bộ lọc | 20 | 92,86% | 10,66% | 19,12% | 0 | Chưa đo ở phép so sánh này |
| V6 chạy local | 21 | 93,10% | 11,07% | 19,78% | 0 | 15 |

Các chỉ số theo chỉnh sửa tính trên 128 câu lỗi. 100 câu sạch được chấm riêng. V6 có 27 chỉnh sửa đúng, 2 sai và 217 bị bỏ sót. Tỷ lệ khớp câu là 16,41%. Wiki đo số đoạn có thay đổi, cần đọc từng đoạn để xác định thay đổi có gây hại hay không.

So với V4, V6 khớp thêm 5 câu, F1 tăng 6,80 điểm phần trăm và precision giảm 1,34 điểm. So với V5.6 có bộ lọc, 227/228 dự đoán giống nhau. Khác biệt duy nhất là vgec_00135, V6 bỏ “Trong” ở đầu cụm “Trong suốt quá trình ... đã chứng minh ...”. Một câu chưa đủ chứng minh khả năng khái quát tốt hơn. Một kết quả cũ cũng đạt 21 câu ở V5.6 trước kiểm tra ranh giới câu. Bản đó gộp hai câu ở vgec_00195, còn V6 vẫn chặn phép gộp.

## Cách hoạt động

1. V4 xử lý đoạn văn. V6 kế thừa luật local V5.6, kể cả ngoại lệ rút gọn từ lặp.
2. Nếu còn nguyên văn, tạo phương án theo từng nhóm ưu tiên. Ví dụ, “Vì sao xe dừng.” thành “Vì sao xe dừng?” và “Đề nghị các bạn cần gửi báo cáo.” thành “Đề nghị các bạn gửi báo cáo.”
3. Chỉ nhận một phương án hợp lệ duy nhất trong nhóm đang xét. Giới hạn khôi phục chủ ngữ, giữ lời khuyên, hạn chế sửa trích dẫn và bảo vệ đoạn chứa nguồn tham khảo trước thao tác bỏ dấu chấm.
4. Kiểm tra ranh giới câu, nội dung được bảo vệ và căn chỉnh trước khi cập nhật kết quả. Nếu không đạt, trả về kết quả ban đầu của pipeline.

Đây là các quy tắc có phạm vi hẹp. Chúng có thể nhận diện sai chủ ngữ hoặc câu hỏi gián tiếp. Chẳng hạn “Trong quá trình thử nghiệm thiết bị đã giúp giảm chi phí.” được giữ nguyên để bảo vệ chủ ngữ “thiết bị”, nhưng danh sách chủ ngữ được bảo vệ vẫn hữu hạn. Cần xem xét thủ công trước khi bật mặc định.

## Kiểm thử phát triển

| Bộ | V4 khớp | V6 khớp | V6 đổi câu sạch |
|---|---:|---:|---:|
| Diagnostic 80 | 23/28 | 27/28 | 0/52 |
| Probe 40 | 6/20 | 15/20 | 0/20 |

Đã dùng các bộ này để chẩn đoán và chỉnh luật. Ví dụ, thử nghiệm ban đầu xóa nhầm “là” trong “Chính điều tôi lo là cũng có thể xảy ra mất điện.” Bản hiện tại giới hạn phép xóa này ở luật local cũ. Không gộp các bộ thành một tỷ lệ chung. Tập decision đã được xem nhiều lần. Chưa có kết quả độc lập cho V6.

## Cách chạy

Từ thư mục gốc, sử dụng môi trường Python của V4. Chạy lại cần dữ liệu decision, paragraphs_tune và các tệp dưới runs/vi/semantic_audit gồm context_v4/wiki_trial.json, context_v52_decision/331b0c2e008a15cc/comparison_v52.json và context_v55/8dee36ef3e66cb29/full204.json. Hai bộ chẩn đoán là tùy chọn. Demo chỉ cần môi trường và trọng số V4 đã tải.

~~~powershell
$env:HF_HUB_OFFLINE="1"
python -m unittest discover -s tests -p "test_semantic_v6.py" -v
python -X utf8 -u -m vi.evaluation.v6_compare
python -X utf8 -u -m vi.evaluation.v6_compare --demo
python -X utf8 -u -m vi.evaluation.v6_compare --model
~~~

Demo kết thúc bằng Enter ở dòng trống. Lệnh cuối chạy lại toàn bộ 706 đầu vào bằng CPU. So sánh cột cpu với v6 và kiểm tra cpu_vs_replay trong runs/vi/semantic_audit/context_v6/cpu.json. Nếu khác 0, xem changes và báo cáo riêng số đo CPU. Tệp replay.json chỉ chứa kết quả chạy lại từ bộ nhớ đệm. Cả hai có văn bản nguồn, giữ nội bộ.

Để thử trong mã, dùng SemanticV6(pipeline_v4).process_paragraph(text) sau khi import SemanticV6 từ vi.semantic_v6. Không bọc lại pipeline đã dùng Gemini. Không thay đổi mặc định của dự án.

## Lời trình bày ngắn

“Nhóm thử dùng Gemini để tìm cách sửa những câu mà mô hình ban đầu bỏ qua. Sau khi phân tích các đề xuất được chấp nhận, em thấy nhiều thao tác có thể mô tả bằng quy tắc ngắn. Em thử tạo trực tiếp các phương án ấy trên máy rồi dùng lại bộ kiểm tra an toàn. Trên tập phát triển, bản này khớp 21 trong 128 câu lỗi và giữ nguyên 100 câu sạch. Lợi ích rõ nhất là chạy được khi API quá tải. Hạn chế lớn nhất vẫn là bỏ sót nhiều lỗi, nên em giữ tính năng ở chế độ tùy chọn và cần đánh giá thêm trên dữ liệu mới.”
