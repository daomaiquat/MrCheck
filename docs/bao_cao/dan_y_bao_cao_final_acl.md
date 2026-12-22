# Dàn ý báo cáo cuối kỳ theo cấu trúc ACL

**Tiêu đề tiếng Việt đề xuất**<br>
Từ lựa chọn câu đến lựa chọn phép sửa trong sửa ngữ pháp tiếng Anh và chính tả tiếng Việt

**Proposed English title**<br>
From Sentence Selection to Constrained Editing in English Grammar and Vietnamese Spelling Correction

**Luận điểm.** Một mô hình sinh câu có thể đề xuất phép sửa đúng, đồng thời có thể thay đổi những phần văn bản vốn đã đúng. Thực nghiệm tiếng Anh đặt câu hỏi về việc chọn giữa câu sinh và câu gốc. Nhánh tiếng Việt mở rộng câu hỏi đó xuống cấp phép sửa, bằng cách kết hợp một nguồn sinh câu với một nguồn đề xuất cục bộ do detector định vị. Phép đối chứng cuối đo tác động của câu lân cận khi hệ thống cần quyết định có áp thêm một edit hay không.

**Khung trình bày.** Mạch đề xuất dành 1 trang cho Abstract và Introduction, 0,75 trang cho Related Work, 1,75 trang cho Method, 1 trang cho Experimental Setup, 2,5 trang cho Results, 0,75 trang cho Analysis và 0,25 trang cho Conclusion. Dùng mẫu ACL long paper, tối đa 8 trang nội dung chính. Abstract viết một đoạn tối đa 200 từ. Đặt `Limitations` sau Conclusion và trước References. [ACLPUB](https://acl-org.github.io/ACLPUB/formatting.html) · [ACL Rolling Review](https://aclrollingreview.org/cfp)

## Abstract

- Mở bằng bài toán cân bằng giữa sửa lỗi và bảo toàn văn bản đúng. Trên phần FINAL tách từ W&I+LOCNESS dev, bộ chọn ứng viên có margin đạt ERRANT F0.5 cấp đoạn **0,4504**, so với **0,4312** của T5 top-1.
- Dẫn sang chính tả tiếng Việt bằng bài toán chọn ở cấp edit. Hai nguồn ứng viên gồm các edit cục bộ từ detector PhoBERT, quy tắc, copy và MLM, cùng các edit căn chỉnh từ câu do ProtonX sinh.
- Báo hai kết quả trên VSEC FINAL. Thêm MLM nâng slot F0.5 của nguồn cục bộ từ **52,41% lên 60,95%**. Hệ gộp hai nguồn với bộ chọn logistic đạt **82,84%**, so với **81,05%** của bộ chọn theo luật trên cùng pool và **80,46%** của ProtonX top-1.
- Kết bằng phép đối chứng trên Wiki FINAL. Đọc câu lân cận làm tăng nhẹ recall, giảm nhẹ token F0.5 và tăng p95 độ trễ so với chỉ đọc câu đích. [Anh FINAL](../../en/RESULTS_FINAL.md) · [Việt FINAL](vi/bang_thuc_nghiem_bao_cao_tieng_viet.md)

## 1. Introduction — Giới thiệu

1. **Đặt vấn đề qua thực nghiệm tiếng Anh.** Trình bày T5 top-1 như một baseline sinh câu, rồi đặt câu hỏi liệu bộ chọn có phương án giữ câu gốc có cải thiện kết quả hay không. GECToR cung cấp một đối chứng gắn nhãn sửa tại chỗ.
2. **Chuyển sang tiếng Việt từ các checkpoint seq2seq có sẵn.** NRL và ProtonX đạt slot F0.5 lần lượt **75,33%** và **80,46%** trên VSEC FINAL. Trên tập chẩn đoán gồm **43 câu sạch của dev**, hai hệ thay đổi lần lượt **14/43** và **13/43** câu. Dùng hai quan sát này để nêu động lực kiểm soát phạm vi sửa. [VSEC FINAL](vi/bang_thuc_nghiem_bao_cao_tieng_viet.md) · [Đối chứng câu sạch trên dev](vi/bang_thuc_nghiem_select_20261220.md)
3. **Đề xuất hai nguồn chỉnh sửa.** Detector và MLM tạo một nguồn cục bộ có ràng buộc vị trí. Nhánh seq2seq bổ sung các phép sửa ở những vị trí detector có thể bỏ sót. Căn cả hai nguồn về cùng biểu diễn edit để bộ chọn có thể kết hợp các phép sửa tương thích.
4. **Mở rộng đến đầu vào đa câu.** Dựng lại đoạn theo offset gốc và kiểm tra riêng việc dùng câu lân cận để phân xử một edit sát ngưỡng.

**Đoạn chuyển Anh–Việt đề xuất**

> Trên dữ liệu tiếng Anh, cấu hình xếp hạng lại các câu ứng viên với phương án giữ câu gốc đạt F0.5 cao hơn T5 top-1. Thực nghiệm này đặt ra câu hỏi ở mức chi tiết hơn cho chính tả tiếng Việt. Khi một câu sinh chứa cả thay đổi hữu ích và thay đổi không cần thiết, hệ thống có thể chọn riêng từng phép sửa nào? Chúng tôi đưa đầu ra của mô hình sinh câu và các đề xuất có ràng buộc vị trí về cùng một biểu diễn edit để đánh giá câu hỏi này.

| Câu hỏi nghiên cứu | Phép so trong bài |
| --- | --- |
| **RQ1.** Bộ chọn có phương án giữ nguyên ảnh hưởng thế nào đến kết quả sửa ngữ pháp tiếng Anh? | So T5 top-1 với cấu hình chỉ dùng margin ở mức câu và bộ chọn đầy đủ ở mức đoạn. DP và GECToR cung cấp các đối chứng bổ sung (§5.1). |
| **RQ2.** Detector định vị lỗi đến đâu và MLM đóng góp gì cho nguồn cục bộ tiếng Việt? | So detector với baseline định vị. Giữ cấu hình cục bộ và bật/tắt MLM (§5.2–5.3). |
| **RQ3.** Hai nguồn bổ sung ứng viên cho nhau ra sao, và việc chọn edit ảnh hưởng thế nào đến đầu ra? | Phân tích độ phủ proposal theo nguồn trên dev. So ProtonX top-1 với hệ kết hợp trên FINAL và đối chiếu luật với logistic trên cùng pool (§5.3, §6). |
| **RQ4.** Câu lân cận ảnh hưởng thế nào đến quyết định sửa và độ trễ? | So hai biến thể Qwen trên cùng vị trí và cặp KEEP/SỬA (§5.4). |

## 2. Related Work — Nghiên cứu liên quan

- **Sinh câu và chọn ứng viên.** Giới thiệu seq2seq cho bài toán sửa văn bản, T5 và cách xếp hạng lại ứng viên. Nêu rõ mô hình, tác vụ và revision của các checkpoint dùng trong thí nghiệm. [T5](https://www.jmlr.org/papers/v21/20-074.html) · [Registry checkpoint tiếng Việt](../../vi/model_pool/models.json)
- **Sửa tại chỗ và định vị lỗi.** Trình bày GECToR như hướng gắn nhãn thao tác. Đặt PhoBERT làm encoder nền cho detector tiếng Việt, rồi mô tả phần fine-tune cho nhãn BIO và khe chèn ở §3.3. [GECToR](https://aclanthology.org/2020.bea-1.16/) · [PhoBERT](https://aclanthology.org/2020.findings-emnlp.92/)
- **Đánh giá và ngữ cảnh đa câu.** Giới thiệu W&I+LOCNESS và ERRANT cho nhánh Anh. Dùng nghiên cứu cấp tài liệu làm cơ sở cho câu hỏi về thông tin ngoài câu đích. [BEA-2019](https://aclanthology.org/W19-4406/) · [ERRANT](https://aclanthology.org/P17-1074/) · [Document-level GEC](https://aclanthology.org/2021.bea-1.8/)

## 3. Method — Phương pháp

### 3.1. English GEC — Từ sinh câu đến chọn đầu ra

- Run A giữ nguyên đầu vào để kiểm bất biến tách–ghép. Run B chọn T5 top-1 cho từng câu. Run C xét các phương án trong beam và dùng margin so với câu gốc, với tín hiệu log-prob T5, độ trôi chảy GPT-2 và lọc multiset. Ghi trọng số đã khóa và điều kiện giữ nguyên trong phụ lục.
- Trình bày DP như đối chứng chọn ứng viên có ràng buộc trên đoạn và GECToR như đối chứng gắn nhãn. Dùng LoRA để phân tích bổ sung tác động của fine-tuning T5 theo từng đơn vị đầu vào. [Phương pháp và cấu hình nhánh Anh](../../en/README_EN.md) · [Run B/C](../../en/RESULTS_FINAL.md)

### 3.2. Vietnamese seq2seq baselines — Các mô hình sinh câu tiếng Việt

- Dùng NRL và ProtonX v1.4 làm đối chứng top-1 trên VSEC FINAL. TungCan ViT5 có kết quả bổ trợ trên SELECT. Mô tả đầu vào, cấu hình giải mã và cách căn câu sinh với câu nguồn. Ở phép đo detector, vùng thay đổi của NRL và ProtonX được dùng như vị trí lỗi suy ra từ đầu ra.
- Giải thích vì sao số câu sạch bị thay đổi là một chỉ số cần báo bên cạnh F0.5 và số câu khớp đích. [Thực nghiệm FINAL](vi/bang_thuc_nghiem_bao_cao_tieng_viet.md) · [Đối chứng SELECT/dev](vi/bang_thuc_nghiem_select_20261220.md)

### 3.3. Detector-guided local correction — Đề xuất cục bộ bằng detector và MLM

- PhoBERT fine-tune có đầu BIO xác định vùng ký tự nghi lỗi và đầu gap xác định khe chèn. Chiếu dự đoán về offset gốc. Cấu hình báo cáo dùng seed 7 và ngưỡng 0,5.
- Quy tắc và copy tạo đề xuất tại vị trí detector mở. PhoBERT MLM bổ sung phương án dựa vào ngữ cảnh câu. Phép ablation giữ detector, quy tắc, copy, `score_v2`, margin 0 và beam ghép 16/top-8. Biến thay đổi là việc sử dụng MLM.
- **Hình 1.** Chỉ rõ hai đầu BIO/gap và cách chiếu đầu ra về vị trí trên nguyên văn. [Sơ đồ detector PhoBERT](vi/so_do_detector_phobert.svg)

### 3.4. Hybrid candidate generation and constrained edit selection — Hợp nhất hai nguồn và chọn edit

- ProtonX v1.4 chạy beam 4, giữ tối đa ba đề xuất. Căn mỗi câu sinh với câu nguồn thành nhóm edit và giữ các thao tác phụ thuộc trong cùng nhóm. Edit từ ProtonX có thể nằm ngoài vùng detector mở.
- Gộp nhóm trùng, lưu nguồn và thứ hạng. Guard 1 lọc đề xuất theo ràng buộc. Bộ chọn logistic dùng đặc trưng detector, nguồn/hạng, hình thức edit và tín hiệu MLM. Chọn các nhóm tương thích theo ngưỡng, margin và điều kiện xung đột. Guard 2 kiểm đầu ra sau khi áp edit.
- Đối chứng luật và logistic sử dụng cùng tập đề xuất, beam, guard và cách giải xung đột. Bộ luật có ngưỡng **1,0**, logistic full seed 7 có ngưỡng **0,75**, và cả hai dùng margin **0,10**. [Kiến trúc FINAL](vi/kien_truc_final_tieng_viet.md) · [Thiết kế đối chứng luật/logistic](vi/bang_thuc_nghiem_select_20261220.md)

### 3.5. Paragraph reconstruction and contextual verification — Dựng lại đoạn và xác minh bằng ngữ cảnh

- Tách câu có lưu offset. Áp các edit đã chọn lên nguyên văn để giữ khoảng trắng, ký tự xuống dòng và văn bản ngoài span. Trả đoạn đã sửa cùng danh sách edit dùng cho duyệt và hoàn tác.
- Qwen3-1.7B xét tối đa một edit đủ điều kiện sát ngưỡng trên mỗi đầu vào. A/KEEP giữ đầu ra logistic. B/SỬA bổ sung đúng edit đang được hỏi. Nhánh có ngữ cảnh đọc thêm tối đa câu liền trước và liền sau từ văn bản nguồn. Áp B khi đủ chênh logit và qua guard.
- Cả ba cấu hình trên Wiki dùng cùng bước dựng lại đoạn. Hai cấu hình Qwen giữ cùng vị trí, cặp phương án, router và ngưỡng. **Hình 2** thể hiện hai nguồn đề xuất, bộ chọn và đường xác minh trước khi ghép đoạn. [Sơ đồ kiến trúc FINAL](vi/so_do_kien_truc_final_tieng_viet.svg) · [Thiết lập Wiki FINAL](vi/bang_thuc_nghiem_bao_cao_tieng_viet.md#bảng-3-ngữ-cảnh-cấp-đoạn-trên-wiki-final)

## 4. Experimental Setup — Thiết lập thực nghiệm

| Tập đánh giá | Quy mô và vai trò | Thước đo |
| --- | --- | --- |
| Anh · W&I+LOCNESS v2.1 | Tách dev theo bài luận, phân tầng A/B/C/N, seed 13. TUNE có 783 đoạn. FINAL nội bộ có 175 bài, 810 đoạn và 2.163 câu. | ERRANT P/R/F0.5 cấp câu hoặc đoạn, đoạn sạch bị thay đổi, bootstrap cặp đôi theo bài. |
| Việt · VSEC FINAL | 4.670 câu. Gold của bài toán định vị có 5.540 span và 54 khe. | Span P/R/F1 theo ranh giới ký tự, gap recall riêng, slot P/R/F0.5 và số câu khớp đích. |
| Việt · VSEC SELECT và dev | SELECT có 1.393 câu lỗi và 1.667 slot. Dev có 465 câu VSEC và tập chẩn đoán 43 câu sạch. | Chất lượng sửa trên SELECT, độ phủ ứng viên trên dev và số câu sạch bị đổi. |
| Việt · Wiki FINAL | 1.912 đoạn, gồm 478 đoạn cho mỗi nhóm sạch/A/B/C. | Token P/R/F0.5, số đoạn khớp đích và đoạn sạch bị đổi, số lượt Qwen, p95 CPU. |

- **Giao thức Anh.** Ghi rõ FINAL nội bộ được giữ lại từ dev. Bản test BEA có 4.477 câu nguồn và thiếu gold tại workspace. Dùng cấu hình khóa từ TUNE và báo cáo FINAL cho các phép so chính. Audit dữ liệu Anh (tài liệu/artifact ngoài bản demo) · [Cấu hình DP](../../en/dp.locked.json) · [Anh FINAL](../../en/README_EN.md)
- **Giao thức Việt.** Nêu vai trò của train, dev, SELECT, Wiki calibration/comparison và FINAL. VSEC sử dụng `VsecScorer` với `punct_mode=keep`. Khớp đích cấp câu được tính theo đáp án chính sau token hóa. Ghi seed, checkpoint, scorer, cấu hình khóa, checksum, phạm vi thiết bị và số ID đã chấm. Split lock (tài liệu/artifact ngoài bản demo) · [Bằng chứng các lượt FINAL](vi/bang_thuc_nghiem_bao_cao_tieng_viet.md)

## 5. Results — Kết quả

Số bảng dưới đây theo thứ tự xuất hiện trong bài. Bảng 2–4 của bài tương ứng với Bảng 1–3 trong tài liệu thực nghiệm tiếng Việt.

### 5.1. Bảng 1 — Kiểm soát đầu ra sinh trên tiếng Anh

- Mở với T5 top-1 và T5 + bộ chọn đầy đủ trên **810 đoạn FINAL nội bộ**. F0.5 tăng từ **0,4312 lên 0,4504**. Chênh lệch là **+0,0192**, với khoảng tin cậy bootstrap 95% từ **0,0101 đến 0,0292**. Hai hệ thay đổi lần lượt **102/187** và **100/187** đoạn sạch.
- Dùng ablation ở mức câu để mô tả phần đóng góp của margin. T5 top-1 đạt **0,4120**. Giới hạn lựa chọn giữa top-1 và câu gốc bằng margin cho **0,4159**. Bộ chọn đầy đủ trên cùng tập câu đạt **0,4303**.
- GECToR đạt **0,5751** và đổi **9/187** đoạn sạch, với lưu ý về checkpoint gốc ở Limitations. Với DP, so trên cùng pool ứng viên. F0.5 giảm **0,4359 → 0,3899**. Từ các đối chứng này, chuyển sang câu hỏi nên chấp nhận từng phép sửa nào trong nhánh Việt. [Run B/C](../../en/RESULTS_FINAL.md) · [Báo cáo các đối chứng](../../en/README_EN.md) · Bootstrap theo bài (tài liệu/artifact ngoài bản demo)

### 5.2. Bảng 2 — Chất lượng seq2seq và khả năng định vị lỗi tiếng Việt

- **Động lực.** Nhắc lại NRL và ProtonX đạt **75,33%** và **80,46%** slot F0.5 trên VSEC FINAL. Trên 43 câu sạch của dev, NRL đổi **14/43**, ProtonX đổi **13/43**, còn nguồn cục bộ có MLM đổi **5/43**. Đặt hai quan sát cạnh nhau với split và mẫu số tương ứng. [VSEC FINAL](vi/bang_thuc_nghiem_bao_cao_tieng_viet.md#bảng-2-chất-lượng-sửa-lỗi-trên-vsec-final) · [Đối chứng dev](vi/bang_thuc_nghiem_select_20261220.md)
- **Định vị.** Trên VSEC FINAL, span F1 của từ điển/quy tắc, NRL, ProtonX và detector PhoBERT lần lượt là **36,82%**, **73,14%**, **78,17%** và **81,04%**. PhoBERT có recall **79,35%**, so với **72,60%** của ProtonX. Báo riêng **0/54 khe gold** được khớp ở cả bốn cấu hình. [Bảng phát hiện lỗi](vi/bang_thuc_nghiem_bao_cao_tieng_viet.md#bảng-1-chất-lượng-phát-hiện-lỗi-trên-vsec-final)

### 5.3. Bảng 3 — Đóng góp của MLM và hệ kết hợp trên VSEC FINAL

- **Ablation MLM.** Nguồn cục bộ tăng slot F0.5 **52,41% → 60,95%** và số câu khớp đích **1.974 → 2.270/4.670** khi thêm MLM.
- **Luật và logistic trên cùng tập đề xuất.** Bộ luật đạt P/R/F0.5 **94,90/51,19/81,05%** và **2.319/4.670** câu khớp đích. Logistic đạt **94,59/55,34/82,84%** và **2.526/4.670** câu khớp đích. Chênh lệch F0.5 là **+1,78 điểm phần trăm** theo số chưa làm tròn.
- **So với nguồn sinh đơn lẻ.** Logistic đạt F0.5 cao hơn ProtonX top-1 **2,38 điểm phần trăm**. Precision tăng từ **82,55% lên 94,59%**, recall giảm từ **73,07% xuống 55,34%** và số câu khớp đích giảm từ **3.047 xuống 2.526/4.670**. Đối chiếu này phản ánh hiệu quả của cấu hình kết hợp hoàn chỉnh. Phép so luật–logistic trên cùng pool mới cô lập việc thay bộ chọn.
- Dùng SELECT làm kết quả bổ trợ và trình bày đổi câu sạch ở cột dev riêng. TungCan có số trên SELECT và chưa được chấm trên FINAL. [Bảng sửa lỗi FINAL](vi/bang_thuc_nghiem_bao_cao_tieng_viet.md#bảng-2-chất-lượng-sửa-lỗi-trên-vsec-final) · [Bảng SELECT/dev](vi/bang_thuc_nghiem_select_20261220.md)

### 5.4. Bảng 4 — Giá trị của câu lân cận trên Wiki FINAL

| Cấu hình | Token F0.5 | Đoạn sạch bị đổi | Qwen gọi / áp sửa | p95 CPU/đoạn |
| --- | ---: | ---: | ---: | ---: |
| Logistic từng câu rồi ghép đoạn | 86,73% | 13/478 | 0/0 | 8,834 s |
| Thêm Qwen chỉ đọc câu đích | 86,76% | 13/478 | 339/6 | 40,231 s |
| Thêm Qwen đọc câu đích và câu lân cận | 86,69% | 13/478 | 339/21 | 49,644 s |

- So hai dòng Qwen để đo riêng thông tin từ câu liền kề. Thêm lân cận cho **8 TP và 7 FP** bổ sung, tăng số đoạn khớp đích từ **804 lên 808/1.912**, và giảm F0.5 khoảng **0,06 điểm phần trăm**. Báo trọng tâm là sự đánh đổi giữa recall, precision và chi phí suy luận ở cấu hình đã khóa.
- Trong bảng bài báo, thêm P/R và ghi phạm vi đo p95. Lượt chạy CPU Kaggle dùng 4 threads, loại thời gian nạp model và warm-up. Đưa thiết lập Qwen gồm dải 0,20, chênh logit 0,50, trần 512 token, BF16 và thinking tắt vào phụ lục. [Bảng Wiki FINAL](vi/bang_thuc_nghiem_bao_cao_tieng_viet.md#bảng-3-ngữ-cảnh-cấp-đoạn-trên-wiki-final)

## 6. Analysis — Phân tích

- **Độ bổ trợ của hai nguồn.** Trên 465 câu VSEC dev, audit sau Guard 1 ghi nhận ProtonX phủ **455 slot**, còn hợp các họ đề xuất phủ **483/555 slot**. Nêu rõ đây là số đo độ phủ của ít nhất một nhóm edit đúng cho từng slot. Các slot được phủ có thể thuộc các nhóm xung đột. Khi phân tích theo hướng bổ trợ, dùng các ca có trace cho edit chỉ một nguồn đưa ra và ghi rõ xuất xứ ứng viên.
- **Khoảng cách từ đề xuất đến đầu ra.** Trên cùng dev, pool phủ **494/555 slot** trước Guard 1 và **483/555** sau Guard 1. Hệ cuối sửa đúng **297/555 slot**. Phân tích các ca mất ứng viên, giữ edit dưới ngưỡng và lựa chọn xung đột dựa trên trace. Nhật ký audit VSEC dev (tài liệu/artifact ngoài bản demo)
- **Đơn vị quyết định của hai nhánh.** Đối chiếu chọn giữa các câu ứng viên ở nhánh Anh với chọn nhóm edit ở nhánh Việt. Tổng hợp theo câu hỏi bảo toàn văn bản. Các điểm F0.5 được diễn giải trong từng benchmark, với bộ chấm và đơn vị đánh giá tương ứng.
- **Phân tích định tính.** Chọn ca seq2seq làm đổi câu sạch, ca MLM bổ sung edit đúng, ca ProtonX đề xuất ngoài vùng detector và hai ca Qwen đổi quyết định theo hướng tăng TP hoặc FP. Mỗi ví dụ có ID, đầu vào, đáp án, nguồn đề xuất và quyết định cuối.

## 7. Conclusion — Kết luận

- Trên tiếng Anh, bộ chọn ứng viên có margin cải thiện T5 trên FINAL nội bộ. Trên tiếng Việt, nguồn cục bộ thêm MLM cải thiện chất lượng sửa, còn hệ kết hợp với logistic nâng slot F0.5 so với bộ luật và ProtonX top-1 trên VSEC FINAL.
- Nhắc lại đánh đổi chính. Hệ kết hợp tăng precision với recall và số câu khớp đích thấp hơn ProtonX top-1. Xác minh bằng câu lân cận tăng nhẹ recall trên Wiki với độ trễ cao hơn và F0.5 giảm nhẹ. Kết luận trong phạm vi các benchmark đã chấm.

## Limitations

- GECToR dùng checkpoint gốc được chọn trên BEA-2019 dev, tập bao gồm các bài thuộc FINAL nội bộ. Audit ghi nhận 67 câu nguồn trùng train/dev sau chuẩn hóa. [Hạn chế nhánh Anh](../../en/README_EN.md) · Audit dữ liệu (tài liệu/artifact ngoài bản demo)
- Tiếng Việt tập trung vào chính tả. Mẫu chẩn đoán câu sạch trên dev gồm 43 câu. Đánh giá khe chèn có 54 khe gold và TungCan chưa được chấm trên VSEC FINAL. Chênh lệch giữa các cấu hình Việt được trình bày dưới dạng mô tả.
- Phép đo ngữ cảnh dùng Wiki với bốn nhóm dữ liệu đã định. Các số độ trễ đại diện cho thiết bị CPU của lượt chạy Kaggle. [Việt FINAL](vi/bang_thuc_nghiem_bao_cao_tieng_viet.md)

## Ethical Considerations

- Báo nguồn và quyền sử dụng dữ liệu/checkpoint. Thảo luận rủi ro thay đổi tên riêng, số liệu và nội dung người dùng muốn giữ. Giải thích khả năng duyệt và hoàn tác qua danh sách edit. Với bản nộp review, áp dụng mẫu ACL, yêu cầu ẩn danh và Responsible NLP Checklist. [Responsible NLP Checklist](https://aclrollingreview.org/responsibleNLPresearch/) · Audit dữ liệu Anh (tài liệu/artifact ngoài bản demo) · [Registry mô hình Việt](../../vi/model_pool/models.json)

## References

- Trích dẫn các công trình về T5, GECToR, PhoBERT, BEA-2019, ERRANT, sửa lỗi cấp tài liệu và Qwen3. Hoàn thiện metadata nguồn VSEC/Wiki và checkpoint sử dụng từ tài liệu gốc. [T5](https://www.jmlr.org/papers/v21/20-074.html) · [GECToR](https://aclanthology.org/2020.bea-1.16/) · [PhoBERT](https://aclanthology.org/2020.findings-emnlp.92/) · [BEA-2019](https://aclanthology.org/W19-4406/) · [ERRANT](https://aclanthology.org/P17-1074/) · [Document-level GEC](https://aclanthology.org/2021.bea-1.8/) · [Qwen3](https://arxiv.org/abs/2505.09388)
- Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel và Aubrey M. Brueckner (2026), *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. Công cụ hỗ trợ lập dàn ý. [arXiv:2609.00065](https://arxiv.org/abs/2609.00065)

## Appendix — Phụ lục

- **A. Tái lập.** Split và cách chia, phiên bản scorer, revision, seed, thiết bị, selection lock, checksum và đường dẫn predictions.
- **B. Phương pháp.** Chi tiết margin/DP, mã hóa BIO/gap, `EditOp`/`EditGroup`, công thức luật, đặc trưng logistic, guard và prompt Qwen A/B.
- **C. Kết quả mở rộng.** Audit, sweep, ablation và oracle tiếng Anh, kết quả SELECT/dev, số đếm theo loại lỗi và ví dụ có trace. Giữ các phép so trả lời RQ trong thân bài.
