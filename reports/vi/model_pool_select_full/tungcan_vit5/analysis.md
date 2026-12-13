# TungCan/vit5-vi-correction-VLSP2026-UNETI — full SELECT

Source: https://huggingface.co/TungCan/vit5-vi-correction-VLSP2026-UNETI/blob/65961a5b2c95300aa486cee074427c90e6fca58e/README.md
Revision: `65961a5b2c95300aa486cee074427c90e6fca58e`; license: MIT.

## Configuration and measured results

N=1393; TP/FP/FN=82/1244/1585; P=0.061840; R=0.049190; F0.5=0.058815; F1=0.054795.
Primary exact=38/1393; multi-reference exact=38/1393; changed=308/1393.
Device=cuda, dtype=float32, batch=1, seed=7; generation/preprocessing limits are frozen in manifest.json. Status counts: {'ok': 1393, 'too_long': 0, 'empty': 0, 'runtime_error': 0, 'hit_output_cap': 12}.
Inference seconds=1009.208; throughput=1.380 sentences/s. Latency includes tokenize/generate/decode and excludes warm-up/model loading.

## Evidence and limits

Success examples are exact multi-reference outputs; failure examples are all other outputs. First ten in snapshot order are shown for each group; these examples are not group-level statistics.
Clean-change rate is not measured when the snapshot contains no clean sentences. Training-data overlap has not been ruled out. SELECT results do not establish quality on OCR, teencode, document layouts or multi-sentence grammar without representative labelled data.

## Successful examples (10 shown)

- ID `vsec_00223:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Mở đầu: giới thiệu, đặt vấn đề và khái quát chung vê nội dung bài toán."
  - Prediction: "Mở đầu: giới thiệu, đặt vấn đề và khái quát chung về nội dung bài toán."
  - Primary target: "Mở đầu: giới thiệu, đặt vấn đề và khái quát chung về nội dung bài toán."
  - References: [{"pos": [50, 52], "type": "spell", "level": "vsec", "template": "syllable", "gold": "về"}]
- ID `vsec_00608:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Bài toán trên đòi hòi học sinh phải sử dụng kĩ năng suy luận để xác định được cần chứng minh cặp tam giác nào đồng dạng."
  - Prediction: "Bài toán trên đòi hỏi học sinh phải sử dụng kĩ năng suy luận để xác định được cần chứng minh cặp tam giác nào đồng dạng."
  - Primary target: "Bài toán trên đòi hỏi học sinh phải sử dụng kĩ năng suy luận để xác định được cần chứng minh cặp tam giác nào đồng dạng."
  - References: [{"pos": [18, 21], "type": "spell", "level": "vsec", "template": "syllable", "gold": "hỏi"}]
- ID `vsec_00626:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Sau đó là việc thu thập dữ liệu cường dộ dòng điện chạy qua thiết bị điện."
  - Prediction: "Sau đó là việc thu thập dữ liệu cường độ dòng điện chạy qua thiết bị điện."
  - Primary target: "Sau đó là việc thu thập dữ liệu cường độ dòng điện chạy qua thiết bị điện."
  - References: [{"pos": [38, 40], "type": "spell", "level": "vsec", "template": "syllable", "gold": "độ"}]
- ID `vsec_00687:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Ngoài ra nhiều doanh nghiệp chọn phương tức quảng cáo trên truyền hình nhằm tiếp cận người tiêu dùng một cách nhanh chóng."
  - Prediction: "Ngoài ra nhiều doanh nghiệp chọn phương thức quảng cáo trên truyền hình nhằm tiếp cận người tiêu dùng một cách nhanh chóng."
  - Primary target: "Ngoài ra nhiều doanh nghiệp chọn phương thức quảng cáo trên truyền hình nhằm tiếp cận người tiêu dùng một cách nhanh chóng."
  - References: [{"pos": [40, 43], "type": "spell", "level": "vsec", "template": "syllable", "gold": "thức"}]
- ID `vsec_00786:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Ô nhiễm môi trường là sự biến đối của các thành phần môi trường không phù hợp với quy chuẩn kỹ thuật môi trường môi trường và tiêu chuẩn môi trường gây ảnh hưởng xấu đến con người và sinh vật."
  - Prediction: "Ô nhiễm môi trường là sự biến đổi của các thành phần môi trường không phù hợp với quy chuẩn kỹ thuật môi trường môi trường và tiêu chuẩn môi trường gây ảnh hưởng xấu đến con người và sinh vật."
  - Primary target: "Ô nhiễm môi trường là sự biến đổi của các thành phần môi trường không phù hợp với quy chuẩn kỹ thuật môi trường môi trường và tiêu chuẩn môi trường gây ảnh hưởng xấu đến con người và sinh vật."
  - References: [{"pos": [30, 33], "type": "spell", "level": "vsec", "template": "syllable", "gold": "đổi"}]
- ID `vsec_01079:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Dịch vụ có các đặc trưng phân biệt sovới các loại hàng hóa khác."
  - Prediction: "Dịch vụ có các đặc trưng phân biệt so với các loại hàng hóa khác."
  - Primary target: "Dịch vụ có các đặc trưng phân biệt so với các loại hàng hóa khác."
  - References: [{"pos": [35, 40], "type": "spell", "level": "vsec", "template": "syllable", "gold": "so với"}]
- ID `vsec_01125:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Mọi số liệu được sử dụng đã được trích dẫn đày đủ trong danh mục tài liệu tham khảo."
  - Prediction: "Mọi số liệu được sử dụng đã được trích dẫn đầy đủ trong danh mục tài liệu tham khảo."
  - Primary target: "Mọi số liệu được sử dụng đã được trích dẫn đầy đủ trong danh mục tài liệu tham khảo."
  - References: [{"pos": [43, 46], "type": "spell", "level": "vsec", "template": "syllable", "gold": "đầy"}]
- ID `vsec_01145:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Do đó, bài nghiên cứu kết luận rằng ở một mức độ nào đó thì các kết quả của lý thuyết trật tự phân hạng cùng với vấn đề bất cân xứng thông tin chỉ có thế giải thích được một phần hành vi tài trợ vốn của các doanh nghiệp Trung Quốc."
  - Prediction: "Do đó, bài nghiên cứu kết luận rằng ở một mức độ nào đó thì các kết quả của lý thuyết trật tự phân hạng cùng với vấn đề bất cân xứng thông tin chỉ có thể giải thích được một phần hành vi tài trợ vốn của các doanh nghiệp Trung Quốc."
  - Primary target: "Do đó, bài nghiên cứu kết luận rằng ở một mức độ nào đó thì các kết quả của lý thuyết trật tự phân hạng cùng với vấn đề bất cân xứng thông tin chỉ có thể giải thích được một phần hành vi tài trợ vốn của các doanh nghiệp Trung Quốc."
  - References: [{"pos": [150, 153], "type": "spell", "level": "vsec", "template": "syllable", "gold": "thể"}]
- ID `vsec_01150:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Căn cứ vào nghị định số 46/2017/NĐ-CP ngày 21/04/2017 của Chính Phủ về việc quy định về điều kiện đầu tư và hoạt đông trong lĩnh vực giáo dục."
  - Prediction: "Căn cứ vào nghị định số 46/2017/NĐ-CP ngày 21/04/2017 của Chính Phủ về việc quy định về điều kiện đầu tư và hoạt động trong lĩnh vực giáo dục."
  - Primary target: "Căn cứ vào nghị định số 46/2017/NĐ-CP ngày 21/04/2017 của Chính Phủ về việc quy định về điều kiện đầu tư và hoạt động trong lĩnh vực giáo dục."
  - References: [{"pos": [113, 117], "type": "spell", "level": "vsec", "template": "syllable", "gold": "động"}]
- ID `vsec_01239:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Mặc dụ nhiều ngành sản xuất thiết yếu vẫn hoạt động nhưng nhiều nhà máy đóng cửa cũng gây áp lực trong khâu tiêu thụ cho các doanh nghiệp sản xuất và kinh doanh nhựa."
  - Prediction: "Mặc dù nhiều ngành sản xuất thiết yếu vẫn hoạt động nhưng nhiều nhà máy đóng cửa cũng gây áp lực trong khâu tiêu thụ cho các doanh nghiệp sản xuất và kinh doanh nhựa."
  - Primary target: "Mặc dù nhiều ngành sản xuất thiết yếu vẫn hoạt động nhưng nhiều nhà máy đóng cửa cũng gây áp lực trong khâu tiêu thụ cho các doanh nghiệp sản xuất và kinh doanh nhựa."
  - References: [{"pos": [4, 6], "type": "spell", "level": "vsec", "template": "syllable", "gold": "dù"}]

## Failure examples (10 shown)

- ID `vsec_00016:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Nhờ việc hoạt động theo nhóm, học sinh được rèn luyện các kỹ năng cần thiết như hợp tác, trình bày trước đám đông, kỹ năng lập kế hoạch, thực hiện kế hoạch và đánh giá kế hoạc."
  - Prediction: "Nhờ việc hoạt động theo nhóm, học sinh được rèn luyện các kỹ năng cần thiết như hợp tác, trình bày trước đám đông, kỹ năng lập kế hoạch, thực hiện kế hoạch và đánh giá kế hoạc."
  - Primary target: "Nhờ việc hoạt động theo nhóm, học sinh được rèn luyện các kỹ năng cần thiết như hợp tác, trình bày trước đám đông, kỹ năng lập kế hoạch, thực hiện kế hoạch và đánh giá kế hoạch."
  - References: [{"pos": [171, 176], "type": "spell", "level": "vsec", "template": "syllable", "gold": "hoạch."}]
- ID `vsec_00017:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Trong công tác tuyền dụng cán bộ làm công tác thẩm định dự án, báo cáo kinh tế kỹ thuật đầu tư đòi hỏi phải có trình độ chuyên môn nghiệp vụ theo quy định, cán bộ thẩm định phải có kinh nghiệm."
  - Prediction: "Trong công tác tuyền dụng cán bộ làm công tác thẩm định dự án, báo cáo kinh tế kỹ thuật đầu tư đòi hỏi phải có trình độ chuyên môn nghiệp vụ theo quy định, cán bộ thẩm định phải có kinh nghiệm."
  - Primary target: "Trong công tác tuyển dụng cán bộ làm công tác thẩm định dự án, báo cáo kinh tế kỹ thuật đầu tư đòi hỏi phải có trình độ chuyên môn nghiệp vụ theo quy định, cán bộ thẩm định phải có kinh nghiệm."
  - References: [{"pos": [15, 20], "type": "spell", "level": "vsec", "template": "syllable", "gold": "tuyển"}]
- ID `vsec_00018:0`; TP/FP/FN=0/3/1; status=ok
  - Input: "Nhưng trong nhiều lớp bồi dưỡng vân chưa chú ý đến các phương pháp tích cực."
  - Prediction: "Nhiều lớp bồi dưỡng vân chưa chú ý đến các phương pháp tích cực."
  - Primary target: "Nhưng trong nhiều lớp bồi dưỡng vẫn chưa chú ý đến các phương pháp tích cực."
  - References: [{"pos": [32, 35], "type": "spell", "level": "vsec", "template": "syllable", "gold": "vẫn"}]
- ID `vsec_00036:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Phấn đấu dến năm 2020, toàn tỉnh có 60% số xã có cơ sở hạ tầng kinh tế xã hội cơ bản đạt tiêu chí NTM."
  - Prediction: "Phấn đấu dến năm 2020, toàn tỉnh có 60% số xã có cơ sở hạ tầng kinh tế xã hội cơ bản đạt tiêu chí NTM."
  - Primary target: "Phấn đấu đến năm 2020, toàn tỉnh có 60% số xã có cơ sở hạ tầng kinh tế xã hội cơ bản đạt tiêu chí NTM."
  - References: [{"pos": [9, 12], "type": "spell", "level": "vsec", "template": "syllable", "gold": "đến"}]
- ID `vsec_00037:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Các nhà kinh doanh báo chí sẽ đưa ra câu hỏi, liệu độc giả ở những vùng sâu, vùng xa chậm phát triển có nhu cầu mua báo hơn như cầu mua nhiều thứ thiết thực hơn."
  - Prediction: "Các nhà kinh doanh báo chí sẽ đưa ra câu hỏi, liệu độc giả ở những vùng sâu, vùng xa chậm phát triển có nhu cầu mua báo hơn như cầu mua nhiều thứ thiết thực hơn."
  - Primary target: "Các nhà kinh doanh báo chí sẽ đưa ra câu hỏi, liệu độc giả ở những vùng sâu, vùng xa chậm phát triển có nhu cầu mua báo hơn nhu cầu mua nhiều thứ thiết thực hơn."
  - References: [{"pos": [124, 127], "type": "spell", "level": "vsec", "template": "syllable", "gold": "nhu"}]
- ID `vsec_00038:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Khi đầm lớp bê tông phía trên phải ăn sâu xuống lớp bê tông phía dưới khoảng 5-10 cm để lam cho 2 lớp bê tông liên kết với nhau."
  - Prediction: "Khi đầm lớp bê tông phía trên phải ăn sâu xuống lớp bê tông phía dưới khoảng 5-10 cm để lam cho 2 lớp bê tông liên kết với nhau."
  - Primary target: "Khi đầm lớp bê tông phía trên phải ăn sâu xuống lớp bê tông phía dưới khoảng 5-10 cm để làm cho 2 lớp bê tông liên kết với nhau."
  - References: [{"pos": [88, 91], "type": "spell", "level": "vsec", "template": "syllable", "gold": "làm"}]
- ID `vsec_00055:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Bản chất của hoạt động SMM: Quá trình trao đổi nội dung giữa hương hiệu và khách hàng trong đó thương hiệu chủ động tạo ra cuộc đối thoại một cách có mục đích chứ không phải là người quyết định nội dung cho cuộc hội thoại đó."
  - Prediction: "Bản chất của hoạt động SMM: Quá trình trao đổi nội dung giữa hương hiệu và khách hàng trong đó thương hiệu chủ động tạo ra cuộc đối thoại một cách có mục đích chứ không phải là người quyết định nội dung cho cuộc hội thoại đó."
  - Primary target: "Bản chất của hoạt động SMM: Quá trình trao đổi nội dung giữa thương hiệu và khách hàng trong đó thương hiệu chủ động tạo ra cuộc đối thoại một cách có mục đích chứ không phải là người quyết định nội dung cho cuộc hội thoại đó."
  - References: [{"pos": [61, 66], "type": "spell", "level": "vsec", "template": "syllable", "gold": "thương"}]
- ID `vsec_00060:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Đồng thời, doanh nghiệp cố gắng đàm phán đê có lợi nhất cho phía mình trong mọi tình huống."
  - Prediction: "Đồng thời, doanh nghiệp cố gắng đàm phán đê có lợi nhất cho phía mình trong mọi tình huống."
  - Primary target: "Đồng thời, doanh nghiệp cố gắng đàm phán để có lợi nhất cho phía mình trong mọi tình huống."
  - References: [{"pos": [41, 43], "type": "spell", "level": "vsec", "template": "syllable", "gold": "để"}]
- ID `vsec_00065:0`; TP/FP/FN=0/16/1; status=ok
  - Input: "Đối với công ty trách nhiệm hữu hạn một thành viên có chủ sở hữu là tổ chức, sẽ có Hội đồng thành viên, chủ sở hữu sẽ bổ nhiệm các vị trị thành viên Hội đồng thành viên miễn nhiệm từ 03 đến 07 năm với nhiệm kì không được quá 05 năm."
  - Prediction: "Đối với công ty trách nhiệm hữu hạn một thành viên có chủ sở hữu là tổ chức, sẽ có Hội đồng thành viên, chủ sở hữu sẽ bổ nhiệm các vị trị thành viên Hội đồng thành viên."
  - Primary target: "Đối với công ty trách nhiệm hữu hạn một thành viên có chủ sở hữu là tổ chức, sẽ có Hội đồng thành viên, chủ sở hữu sẽ bổ nhiệm các vị trí thành viên Hội đồng thành viên miễn nhiệm từ 03 đến 07 năm với nhiệm kì không được quá 05 năm."
  - References: [{"pos": [134, 137], "type": "spell", "level": "vsec", "template": "syllable", "gold": "trí"}]
- ID `vsec_00080:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Để cho ra mọt dòng sữa nguyên chất tươi ngon TH đã luôn tiếp cận sản xuất theo chuỗi đồng cỏ sạch, trang trại sạch, cho đến ly sữa sạch."
  - Prediction: "Để cho ra mọt dòng sữa nguyên chất tươi ngon TH đã luôn tiếp cận sản xuất theo chuỗi đồng cỏ sạch, trang trại sạch, cho đến ly sữa sạch."
  - Primary target: "Để cho ra một dòng sữa nguyên chất tươi ngon TH đã luôn tiếp cận sản xuất theo chuỗi đồng cỏ sạch, trang trại sạch, cho đến ly sữa sạch."
  - References: [{"pos": [10, 13], "type": "spell", "level": "vsec", "template": "syllable", "gold": "một"}]

## Interpretation

This full SELECT run measures the frozen top-1 configuration. Per-sentence outputs and references support further review; semantic preservation and training overlap require separate audits.
