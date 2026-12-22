# Ba bảng thực nghiệm đưa vào báo cáo tiếng Việt

Báo cáo dùng đúng **ba bảng**: chất lượng phát hiện lỗi; chất lượng sửa lỗi và đóng góp của blend/logistic; lợi ích của ngữ cảnh cấp đoạn. Các số dưới đây lấy từ thực nghiệm đã lưu và các lượt đo local bổ sung ngày **20/12/2026**. **Chưa đo** là phép đối chứng còn thiếu. Dev, SELECT và Wiki comparison được ghi rõ theo từng cột; đây chưa phải kết quả FINAL.

## Bảng 1. Chất lượng detector so với các baseline phát hiện lỗi

**Câu hỏi:** Detector PhoBERT phát hiện vùng lỗi tốt đến đâu so với cách dò đơn giản và vị trí sửa do mô hình có sẵn đề xuất?

Nên so với **từ điển/quy tắc** làm baseline đơn giản, và **NRL, ProtonX suy ra vị trí lỗi từ đầu ra sửa câu** làm đối chứng mô hình có sẵn. Với NRL/ProtonX, căn câu đầu vào với câu dự đoán, lấy vị trí bị thay đổi làm dự đoán vùng lỗi. Khi chấm phát hiện, chỉ xét vị trí, không yêu cầu nội dung sửa đúng. Các hệ dùng cùng quy ước ranh giới, gộp span và scorer; thao tác chèn được chấm riêng ở khe.

**Tập chấm:** VSEC SELECT, cùng 1.393 câu. Báo precision, recall và F1 cho span; không dùng điểm sửa lỗi F0.5 của mô hình thay cho điểm detector.

| Phương pháp phát hiện | Span precision | Span recall | Span F1 |
| --- | ---: | ---: | ---: |
| Từ điển/quy tắc: đánh dấu âm tiết không hợp lệ hoặc ngoài từ điển train | 39,75% | 32,69% | 35,88% |
| NRL top-1 → căn chỉnh lấy vùng thay đổi | Chưa đo | Chưa đo | Chưa đo |
| ProtonX v1.4 top-1 → căn chỉnh lấy vùng thay đổi | Chưa đo | Chưa đo | Chưa đo |
| **PhoBERT detector của hệ, seed 7, ngưỡng 0,5** | **81,97%** | **79,64%** | **80,78%** |

Baseline từ điển chỉ dùng tài nguyên train; quy tắc và cách căn chỉnh được cố định trước khi chấm. Detector hiện có span F1 **85,21% trên dev**, còn đầu gap đạt recall **0/13 trên SELECT**. Nêu giới hạn này dưới bảng, không gộp với span F1. Các dòng NRL/ProtonX là khả năng định vị suy ra từ hành vi sửa câu, không phải detector được huấn luyện riêng.

Đo local ngày **20/12/2026**: baseline từ điển xét token chỉ gồm chữ, chuẩn hóa NFC và casefold để tra từ điển đích train; đánh dấu nếu ngoài từ điển **hoặc** không phân tích được cấu trúc âm tiết. Bỏ qua token số và dấu câu, giữ mỗi token bị đánh dấu thành một span riêng (BIO B/B khi liền kề), không dự đoán khe. Có **541** span đúng trong **1.361** span dự đoán / **1.655** span gold; gap recall **0/13**. Kết quả local (tài liệu/artifact ngoài bản demo).

Nguồn detector SELECT (tài liệu/artifact ngoài bản demo) · Nhật ký detector (tài liệu/artifact ngoài bản demo)

## Bảng 2. Chất lượng sửa lỗi: nhánh cục bộ, mô hình có sẵn, blend và logistic

**Câu hỏi:** Thêm MLM giúp bao nhiêu? Kết hợp hai nguồn có hơn từng nguồn riêng không? Logistic có cải thiện so với cách chọn bằng luật trên cùng tập đề xuất không?

**Nhánh cục bộ** là detector + quy tắc/copy, có hoặc không có MLM. **Blend** là hợp các nhóm edit từ nhánh cục bộ có MLM và ProtonX, gồm cả đề xuất ProtonX ngoài vùng detector mở. Hai dòng blend dùng cùng đề xuất, beam, guard và cách giải xung đột; chỉ thay cách chấm/chọn nhóm edit. Dòng chọn bằng luật cần một thứ tự ưu tiên hoặc công thức điểm được xác định trên dev, không dùng gold của tập đánh giá để chọn edit.

| Hệ sửa lỗi | Dev: slot F0.5 | SELECT: slot P / R / F0.5 | SELECT: exact câu | Dev: câu sạch bị đổi |
| --- | ---: | ---: | ---: | ---: |
| Detector + quy tắc/copy | 52,01% | 56,31 / 42,29 / 52,81% | 586/1.393 | 5/43 |
| Detector + quy tắc/copy + MLM | 61,74% | 66,69 / 50,69 / 62,73% | 704/1.393 | 5/43 |
| NRL top-1 | 76,89% | 78,95 / 65,93 / 75,95% | 803/1.393 | 14/43 |
| TungCan ViT5 top-1 | Chưa đo | 6,18 / 4,92 / 5,88% | 38/1.393 | Chưa đo |
| ProtonX v1.4 top-1 | 80,14% | 83,39 / 74,69 / 81,49% | **930/1.393** | 13/43 |
| Blend cục bộ + ProtonX, chọn bằng luật, không logistic | 80,57% | 94,22 / 53,81 / 81,92% | 735/1.393 | 1/43 |
| **Blend cục bộ + ProtonX + logistic full seed 7** | **82,36%** | **94,77 / 58,67 / 84,38%** | 800/1.393 | **1/43** |

Dev chấm slot trên **465 câu VSEC**; cột sạch dùng **43 câu sạch** trong cùng dev E2E 898 câu. SELECT gồm **1.393 câu lỗi, 1.667 slot**, không có câu sạch. Chỉ so các dòng trong cùng cột. Khi hoàn thiện báo cáo, điền các dòng còn thiếu trên đúng những ID này; không lấy số từ split khác thay vào.

Hai nhánh cục bộ được chạy mới trên toàn bộ SELECT tại local ngày **20/12/2026**, CPU float32, seed 7, 4 threads; detector/ngưỡng và cách chọn `score_v2`, margin 0, beam ghép 16/top8 giữ như lượt dev. Không dùng BMD/ProtonX. TP/FP/FN khi bỏ MLM là **705/547/962**, khi có MLM là **845/422/822**; cả hai không fallback. Report SELECT bỏ MLM (tài liệu/artifact ngoài bản demo) · Report SELECT có MLM (tài liệu/artifact ngoài bản demo) · Manifest cấu hình (tài liệu/artifact ngoài bản demo).

Ba checkpoint có sẵn đã được đánh giá là `nrl-ai/vn-spell-correction-base`, `TungCan/vit5-vi-correction-VLSP2026-UNETI` và `protonx-models/protonx-tc-v1.4`. Ghi revision và cấu hình giải mã đã khóa trong phần thiết lập; điểm chỉ đại diện cho các cấu hình đã chạy. Theo registry đã lưu, ProtonX dùng giấy phép riêng v1.4-NC, nên gọi chung là **mô hình có checkpoint công khai** thay vì khẳng định tất cả đều có giấy phép open-source.

Đối chứng luật đo local ngày **20/12/2026** replay đúng các nhóm edit đã lưu của full selector, giữ cùng beam nguồn, guard và thuật toán giải xung đột. Điểm nhóm = `0,5 × max(hỗ trợ hạng nguồn) + 0,35 × (số họ nguồn − 1) + 0,5 × (1 − khoảng cách ký tự) − 0,15 × số edit − 0,65 × cờ spacing`; hỗ trợ hạng = `1/(1+rank)`. Công thức cố định trước khi chấm; ngưỡng được chọn trên 465 câu VSEC dev với ngân sách đổi câu sạch ≤5%, từ lưới `0; 0,25; 0,5; 0,75; 1; 1,25; 1,5`. Chọn ngưỡng **1,0**, margin **0,10** giữ như full logistic. Ngưỡng khác nhau vì hai cách chấm có thang điểm khác nhau. SELECT có TP/FP/FN **897/55/770**, không fallback. Chọn luật trên dev (tài liệu/artifact ngoài bản demo) · Chấm SELECT và replay kiểm chứng logistic (tài liệu/artifact ngoài bản demo).

**Nhận xét hiện có:** Thêm MLM tăng dev F0.5 **9,73 điểm phần trăm**, vẫn đổi 5/43 câu sạch; trên SELECT tăng F0.5 **9,92 điểm** và exact **118 câu**. Blend + logistic đạt SELECT F0.5 cao hơn ProtonX **2,89 điểm**, với precision cao hơn và recall thấp hơn; ProtonX vẫn có exact câu cao hơn. So với blend chọn bằng luật đã đo, logistic tăng SELECT F0.5 **2,46 điểm**, exact tăng **65 câu**, và cùng đổi **1/43** câu sạch trên dev. Đây là so sánh với công thức luật cụ thể ở trên; chưa kiểm định ý nghĩa thống kê.

[Nhánh cục bộ và đối chứng dev](../dan_y_bao_cao_final_acl.md#32-bảng-chính-đã-có-trên-cùng-dev) · Ba mô hình trên SELECT (tài liệu/artifact ngoài bản demo) · Logistic và SELECT (tài liệu/artifact ngoài bản demo) · Logistic trên dev (tài liệu/artifact ngoài bản demo) · [Registry checkpoint](../../../vi/model_pool/models.json)

## Bảng 3. Lợi ích của tầng xử lý theo đoạn và ngữ cảnh lân cận

**Câu hỏi:** Sau logistic, đọc thêm câu trước/sau có giúp quyết định sửa chính xác hơn, giữ đoạn sạch tốt hơn, và tốn thêm bao nhiêu thời gian?

Cần phân biệt hai vai trò: **ghép lại các câu theo offset gốc** giúp bảo toàn văn bản, khoảng trắng và vị trí issue; **dùng ngữ cảnh lân cận để xác minh edit** mới là phần có thể cải thiện chất lượng sửa lỗi. Ghép chuỗi đơn thuần không cung cấp thêm bằng chứng ngữ nghĩa. Trong kiến trúc hiện tại, Qwen nhận hai phương án KEEP/SỬA của câu đích và tối đa hai câu lân cận từ văn bản gốc, xét tối đa một edit sát ngưỡng trên mỗi đầu vào.

**Tập chấm:** Wiki comparison, cùng **956 đoạn**, trong đó **239 đoạn sạch**. Cố định logistic, tập đề xuất, vị trí được hỏi, cặp KEEP/SỬA, prompt và ngưỡng; hai dòng Qwen chỉ khác việc có đưa câu lân cận vào prompt. Giữ cùng danh sách vị trí đủ điều kiện khi bỏ ngữ cảnh để tránh thay đổi cả router.

| Cấu hình xử lý cùng các đoạn | Token P / R / F0.5 | Đoạn sạch bị đổi | Qwen gọi / áp sửa | p95 thời gian/đoạn |
| --- | ---: | ---: | ---: | ---: |
| Logistic từng câu → ghép lại đoạn, không Qwen | 96,19 / 62,36 / 86,77% | 6/239 | 0/0 | Chưa đo |
| Logistic + Qwen chỉ đọc câu đích → ghép lại đoạn | 96,14 / 62,51 / 86,80% | 6/239 | 174/5 | Chưa đo |
| **Logistic + Qwen đọc câu đích và câu lân cận → ghép lại đoạn** | **95,99 / 62,73 / 86,79%** | **6/239** | **174/14** | Chưa đo |

So dòng 2 với dòng 1 để đo tác dụng của tầng Qwen; so dòng 3 với dòng 2 để đo **đóng góp riêng của ngữ cảnh lân cận**. Đo độ trễ từ văn bản thô trên cùng thiết bị, sau warm-up, cùng phạm vi nạp model. Kiểm bảo toàn offset và ký tự ngoài edit thuộc phần kiểm thử triển khai, không cần thêm bảng thực nghiệm.

Hai dòng Qwen đã đo local ngày **20/12/2026** trên đủ **956 đoạn Wiki comparison**. Dùng Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, BF16 CPU, 4 threads, seed 7, thinking=false; logistic threshold/margin **0,75/0,10**. Giữ chính sách từ Wiki calibration: dải sát ngưỡng **0,20**, margin logit **0,50**, trần **512 token**. Router chạy một lần để cố định **174 vị trí và cặp KEEP/SỬA**; nhánh bỏ ngữ cảnh chỉ thay hai trường `previous`/`following` bằng chuỗi rỗng, không đổi prompt hệ thống, router hoặc ngưỡng. Cả hai chấm đủ 174 lượt, không vượt trần token. Predictions được lưu trước khi chấm; logistic replay khớp kết quả đã lưu. Report và checksum (tài liệu/artifact ngoài bản demo) · Vị trí/cặp phương án cố định (tài liệu/artifact ngoài bản demo).

TP/FP/FN lần lượt: logistic **1.665/66/1.005**; Qwen chỉ câu đích **1.669/67/1.001**; Qwen có lân cận **1.675/70/995**. So với chỉ câu đích, thêm ngữ cảnh tăng **6 TP và 3 FP**, F0.5 giảm từ **86,8005% xuống 86,7876%** (khoảng **0,013 điểm phần trăm**); exact đoạn tăng **367 → 368/956**, cùng đổi **6/239** đoạn sạch. **Chưa chứng minh ngữ cảnh lân cận cải thiện riêng F0.5** trên tập này; recall tăng đi kèm precision giảm, và chưa kiểm định ý nghĩa thống kê.

Kết quả **Wiki calibration** trước đó: thêm Qwen làm F0.5 tăng **90,08% → 90,19%**, thêm **16 TP và 3 FP**, cùng đổi **8/239** đoạn sạch; gọi 191/956 đoạn và áp 19 sửa. Đây là tập chọn ngưỡng; không đưa các số calibration này vào dòng Wiki comparison.

Logistic trên Wiki comparison (tài liệu/artifact ngoài bản demo) · Hiệu chỉnh Qwen (tài liệu/artifact ngoài bản demo) · [Cơ chế cấp đoạn](kien_truc_final_tieng_viet.md)

Các bảng dữ liệu, độ phủ ứng viên, quét ngưỡng và trace không tách thành bảng chính trong tài liệu này. Phần thiết lập nêu split, checkpoint, scorer và ngưỡng bằng văn bản. Khi có đánh giá FINAL, giữ ba bố cục trên và ghi rõ kết quả khóa; không chọn lại cấu hình từ FINAL.

**Các ô còn thiếu sau lượt local:** Điểm span NRL/ProtonX cần full predictions; workspace hiện chỉ còn các file smoke 6 câu bên cạnh báo cáo GPU đầy đủ, không còn archive/full predictions ở đường dẫn bàn giao cũ. Lượt khảo sát CPU mới được dừng ở 65 câu NRL và 33 câu ProtonX, dự báo lần lượt khoảng 68 và 61 phút khi chạy đồng thời với các phép đo khác; không dùng điểm của mẫu này thay cho 1.393 câu. TungCan chưa có checkpoint local để đo dev. Gói Kaggle cho ba đối chứng model (tài liệu/artifact ngoài bản demo) · Notebook một cell (tài liệu/artifact ngoài bản demo) · Nhật ký ngân sách inference (tài liệu/artifact ngoài bản demo).

Các ô p95 vẫn cần đo **toàn bộ 956 đoạn từ văn bản thô**, gồm detector, sinh đề xuất, chấm MLM, logistic và Qwen nếu có; replay đề xuất lưu sẵn không thay thế được phép đo này. Smoke CPU đã lưu trước đó mất khoảng **52 giây cho 6 đoạn** chỉ ở bước sinh đề xuất, nên full có thể vượt một giờ và cần chạy Kaggle. Không điền p95 từ mẫu nhỏ hoặc từ riêng forward Qwen. Manifest smoke sinh đề xuất (tài liệu/artifact ngoài bản demo).

Tái lập các phép đo nhanh: `python -X utf8 -m scripts.vi.measure_report_local quick`; hai lượt nhánh cục bộ dùng `scripts.vi.run_paragraph_selector build --mode score_v2 --limit 0 --device cpu --no-bmd` trên `select.inputs.jsonl`, thêm `--no-mlm` cho ablation; chấm bằng `scripts.vi.measure_report_local summarize`. Đối chứng ngữ cảnh: `python -X utf8 -m scripts.vi.measure_report_local qwen` (dùng lại score cache nếu có). Các report và manifest nằm tại `runs/vi/report_local_20261220/`; nhật ký ghi trong `progress.md`. Kiểm tra hoàn tất: **24 test đạt**, **16/16 checksum benchmark** khớp, gói Kaggle kiểm **161 file** và smoke ProtonX `--limit 1` thành công. Bằng chứng kiểm tra (tài liệu/artifact ngoài bản demo).
