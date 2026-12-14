# nrl-ai/vn-spell-correction-base — full SELECT

Source: https://huggingface.co/nrl-ai/vn-spell-correction-base/blob/ba1e57fc3bacdfb22bfa20b19db7182a6d1b0b6b/README.md
Revision: `ba1e57fc3bacdfb22bfa20b19db7182a6d1b0b6b`; license: Apache-2.0.

## Configuration and measured results

N=1393; TP/FP/FN=1099/293/568; P=0.789511; R=0.659268; F0.5=0.759502; F1=0.718535.
Primary exact=803/1393; multi-reference exact=803/1393; changed=1081/1393.
Device=cuda, dtype=float32, batch=1, seed=7; generation/preprocessing limits are frozen in manifest.json. Status counts: {'ok': 1393, 'too_long': 0, 'empty': 0, 'runtime_error': 0, 'hit_output_cap': 0}.
Inference seconds=877.023; throughput=1.588 sentences/s. Latency includes tokenize/generate/decode and excludes warm-up/model loading.

## Evidence and limits

Success examples are exact multi-reference outputs; failure examples are all other outputs. First ten in snapshot order are shown for each group; these examples are not group-level statistics.
Clean-change rate is not measured when the snapshot contains no clean sentences. Training-data overlap has not been ruled out. SELECT results do not establish quality on OCR, teencode, document layouts or multi-sentence grammar without representative labelled data.

## Successful examples (10 shown)

- ID `vsec_00016:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Nhờ việc hoạt động theo nhóm, học sinh được rèn luyện các kỹ năng cần thiết như hợp tác, trình bày trước đám đông, kỹ năng lập kế hoạch, thực hiện kế hoạch và đánh giá kế hoạc."
  - Prediction: "Nhờ việc hoạt động theo nhóm, học sinh được rèn luyện các kỹ năng cần thiết như hợp tác, trình bày trước đám đông, kỹ năng lập kế hoạch, thực hiện kế hoạch và đánh giá kế hoạch."
  - Primary target: "Nhờ việc hoạt động theo nhóm, học sinh được rèn luyện các kỹ năng cần thiết như hợp tác, trình bày trước đám đông, kỹ năng lập kế hoạch, thực hiện kế hoạch và đánh giá kế hoạch."
  - References: [{"pos": [171, 176], "type": "spell", "level": "vsec", "template": "syllable", "gold": "hoạch."}]
- ID `vsec_00017:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Trong công tác tuyền dụng cán bộ làm công tác thẩm định dự án, báo cáo kinh tế kỹ thuật đầu tư đòi hỏi phải có trình độ chuyên môn nghiệp vụ theo quy định, cán bộ thẩm định phải có kinh nghiệm."
  - Prediction: "Trong công tác tuyển dụng cán bộ làm công tác thẩm định dự án, báo cáo kinh tế kỹ thuật đầu tư đòi hỏi phải có trình độ chuyên môn nghiệp vụ theo quy định, cán bộ thẩm định phải có kinh nghiệm."
  - Primary target: "Trong công tác tuyển dụng cán bộ làm công tác thẩm định dự án, báo cáo kinh tế kỹ thuật đầu tư đòi hỏi phải có trình độ chuyên môn nghiệp vụ theo quy định, cán bộ thẩm định phải có kinh nghiệm."
  - References: [{"pos": [15, 20], "type": "spell", "level": "vsec", "template": "syllable", "gold": "tuyển"}]
- ID `vsec_00018:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Nhưng trong nhiều lớp bồi dưỡng vân chưa chú ý đến các phương pháp tích cực."
  - Prediction: "Nhưng trong nhiều lớp bồi dưỡng vẫn chưa chú ý đến các phương pháp tích cực."
  - Primary target: "Nhưng trong nhiều lớp bồi dưỡng vẫn chưa chú ý đến các phương pháp tích cực."
  - References: [{"pos": [32, 35], "type": "spell", "level": "vsec", "template": "syllable", "gold": "vẫn"}]
- ID `vsec_00036:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Phấn đấu dến năm 2020, toàn tỉnh có 60% số xã có cơ sở hạ tầng kinh tế xã hội cơ bản đạt tiêu chí NTM."
  - Prediction: "Phấn đấu đến năm 2020, toàn tỉnh có 60% số xã có cơ sở hạ tầng kinh tế xã hội cơ bản đạt tiêu chí NTM."
  - Primary target: "Phấn đấu đến năm 2020, toàn tỉnh có 60% số xã có cơ sở hạ tầng kinh tế xã hội cơ bản đạt tiêu chí NTM."
  - References: [{"pos": [9, 12], "type": "spell", "level": "vsec", "template": "syllable", "gold": "đến"}]
- ID `vsec_00038:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Khi đầm lớp bê tông phía trên phải ăn sâu xuống lớp bê tông phía dưới khoảng 5-10 cm để lam cho 2 lớp bê tông liên kết với nhau."
  - Prediction: "Khi đầm lớp bê tông phía trên phải ăn sâu xuống lớp bê tông phía dưới khoảng 5-10 cm để làm cho 2 lớp bê tông liên kết với nhau."
  - Primary target: "Khi đầm lớp bê tông phía trên phải ăn sâu xuống lớp bê tông phía dưới khoảng 5-10 cm để làm cho 2 lớp bê tông liên kết với nhau."
  - References: [{"pos": [88, 91], "type": "spell", "level": "vsec", "template": "syllable", "gold": "làm"}]
- ID `vsec_00060:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Đồng thời, doanh nghiệp cố gắng đàm phán đê có lợi nhất cho phía mình trong mọi tình huống."
  - Prediction: "Đồng thời, doanh nghiệp cố gắng đàm phán để có lợi nhất cho phía mình trong mọi tình huống."
  - Primary target: "Đồng thời, doanh nghiệp cố gắng đàm phán để có lợi nhất cho phía mình trong mọi tình huống."
  - References: [{"pos": [41, 43], "type": "spell", "level": "vsec", "template": "syllable", "gold": "để"}]
- ID `vsec_00080:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Để cho ra mọt dòng sữa nguyên chất tươi ngon TH đã luôn tiếp cận sản xuất theo chuỗi đồng cỏ sạch, trang trại sạch, cho đến ly sữa sạch."
  - Prediction: "Để cho ra một dòng sữa nguyên chất tươi ngon TH đã luôn tiếp cận sản xuất theo chuỗi đồng cỏ sạch, trang trại sạch, cho đến ly sữa sạch."
  - Primary target: "Để cho ra một dòng sữa nguyên chất tươi ngon TH đã luôn tiếp cận sản xuất theo chuỗi đồng cỏ sạch, trang trại sạch, cho đến ly sữa sạch."
  - References: [{"pos": [10, 13], "type": "spell", "level": "vsec", "template": "syllable", "gold": "một"}]
- ID `vsec_00081:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Bản đồ các hệ thông tiêu thụ dầu Diesel Oil."
  - Prediction: "Bản đồ các hệ thống tiêu thụ dầu Diesel Oil."
  - Primary target: "Bản đồ các hệ thống tiêu thụ dầu Diesel Oil."
  - References: [{"pos": [14, 19], "type": "spell", "level": "vsec", "template": "syllable", "gold": "thống"}]
- ID `vsec_00124:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Đây là một thương hiệu mới với một thị trương mới đầy tiềm năng."
  - Prediction: "Đây là một thương hiệu mới với một thị trường mới đầy tiềm năng."
  - Primary target: "Đây là một thương hiệu mới với một thị trường mới đầy tiềm năng."
  - References: [{"pos": [39, 45], "type": "spell", "level": "vsec", "template": "syllable", "gold": "trường"}]
- ID `vsec_00125:0`; TP/FP/FN=1/0/0; status=ok
  - Input: "Khiếu nại về việc chưa sử đụng được dịch vụ 24 đơn, chiếm 9,20%."
  - Prediction: "Khiếu nại về việc chưa sử dụng được dịch vụ 24 đơn, chiếm 9,20%."
  - Primary target: "Khiếu nại về việc chưa sử dụng được dịch vụ 24 đơn, chiếm 9,20%."
  - References: [{"pos": [26, 30], "type": "spell", "level": "vsec", "template": "syllable", "gold": "dụng"}]

## Failure examples (10 shown)

- ID `vsec_00037:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Các nhà kinh doanh báo chí sẽ đưa ra câu hỏi, liệu độc giả ở những vùng sâu, vùng xa chậm phát triển có nhu cầu mua báo hơn như cầu mua nhiều thứ thiết thực hơn."
  - Prediction: "Các nhà kinh doanh báo chí sẽ đưa ra câu hỏi, liệu độc giả ở những vùng sâu, vùng xa chậm phát triển có nhu cầu mua báo hơn như cầu mua nhiều thứ thiết thực hơn."
  - Primary target: "Các nhà kinh doanh báo chí sẽ đưa ra câu hỏi, liệu độc giả ở những vùng sâu, vùng xa chậm phát triển có nhu cầu mua báo hơn nhu cầu mua nhiều thứ thiết thực hơn."
  - References: [{"pos": [124, 127], "type": "spell", "level": "vsec", "template": "syllable", "gold": "nhu"}]
- ID `vsec_00055:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Bản chất của hoạt động SMM: Quá trình trao đổi nội dung giữa hương hiệu và khách hàng trong đó thương hiệu chủ động tạo ra cuộc đối thoại một cách có mục đích chứ không phải là người quyết định nội dung cho cuộc hội thoại đó."
  - Prediction: "Bản chất của hoạt động SMM: Quá trình trao đổi nội dung giữa hương hiệu và khách hàng trong đó thương hiệu chủ động tạo ra cuộc đối thoại một cách có mục đích chứ không phải là người quyết định nội dung cho cuộc hội thoại đó."
  - Primary target: "Bản chất của hoạt động SMM: Quá trình trao đổi nội dung giữa thương hiệu và khách hàng trong đó thương hiệu chủ động tạo ra cuộc đối thoại một cách có mục đích chứ không phải là người quyết định nội dung cho cuộc hội thoại đó."
  - References: [{"pos": [61, 66], "type": "spell", "level": "vsec", "template": "syllable", "gold": "thương"}]
- ID `vsec_00065:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Đối với công ty trách nhiệm hữu hạn một thành viên có chủ sở hữu là tổ chức, sẽ có Hội đồng thành viên, chủ sở hữu sẽ bổ nhiệm các vị trị thành viên Hội đồng thành viên miễn nhiệm từ 03 đến 07 năm với nhiệm kì không được quá 05 năm."
  - Prediction: "Đối với công ty trách nhiệm hữu hạn một thành viên có chủ sở hữu là tổ chức, sẽ có Hội đồng thành viên, chủ sở hữu sẽ bổ nhiệm các vị trị thành viên Hội đồng thành viên miễn nhiệm từ 03 đến 07 năm với nhiệm kì không được quá 05 năm."
  - Primary target: "Đối với công ty trách nhiệm hữu hạn một thành viên có chủ sở hữu là tổ chức, sẽ có Hội đồng thành viên, chủ sở hữu sẽ bổ nhiệm các vị trí thành viên Hội đồng thành viên miễn nhiệm từ 03 đến 07 năm với nhiệm kì không được quá 05 năm."
  - References: [{"pos": [134, 137], "type": "spell", "level": "vsec", "template": "syllable", "gold": "trí"}]
- ID `vsec_00082:0`; TP/FP/FN=0/1/1; status=ok
  - Input: "Các tổ chức mà có các chức năng xác định, tư vấn giá đất và xác định giá rõ rang, cụ thể."
  - Prediction: "Các tổ chức mà có các chức năng xác định, tư vấn giá đất và xác định giá rõ ràng, cụ thể."
  - Primary target: "Các tổ chức mà có các chức năng xác định, tư vấn giá đất và xác định giá rõ ràng cụ thể."
  - References: [{"pos": [76, 81], "type": "spell", "level": "vsec", "template": "syllable", "gold": "ràng"}]
- ID `vsec_00100:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Ngoài ra, Đảng uỷ Bộ Y tế cũng yêu cầu thành lập ban chỉ đạo cấp tỉnh, thành phố trực thuộc trung ương, Ban chỉ đạo các bệnh viện để đưa ra kế hoạch chi tiết, cụ thể phù hợp cho từng địa phương và từng điều kiện cụ thể của các bệnh viện."
  - Prediction: "Ngoài ra, Đảng uỷ Bộ Y tế cũng yêu cầu thành lập ban chỉ đạo cấp tỉnh, thành phố trực thuộc trung ương, Ban chỉ đạo các bệnh viện để đưa ra kế hoạch chi tiết, cụ thể phù hợp cho từng địa phương và từng điều kiện cụ thể của các bệnh viện."
  - Primary target: "Ngoài ra, Đảng ủy Bộ Y tế cũng yêu cầu thành lập ban chỉ đạo cấp tỉnh, thành phố trực thuộc trung ương, Ban chỉ đạo các bệnh viện để đưa ra kế hoạch chi tiết, cụ thể phù hợp cho từng địa phương và từng điều kiện cụ thể của các bệnh viện."
  - References: [{"pos": [15, 17], "type": "spell", "level": "vsec", "template": "syllable", "gold": "ủy"}]
- ID `vsec_00101:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Các đặc điểm về môi trường thể chế cấp địa phương bao gồm những chính sách ưu đãi về tài khoá như thuế, trợ cấp, ưu đãi về quy trình, thủ tục (Oman, 2000)."
  - Prediction: "Các đặc điểm về môi trường thể chế cấp địa phương bao gồm những chính sách ưu đãi về tài khoá như thuế, trợ cấp, ưu đãi về quy trình, thủ tục (Oman, 2000)."
  - Primary target: "Các đặc điểm về môi trường thể chế cấp địa phương bao gồm những chính sách ưu đãi về tài khóa như thuế, trợ cấp, ưu đãi về quy trình, thủ tục (Oman, 2000)."
  - References: [{"pos": [89, 93], "type": "spell", "level": "vsec", "template": "syllable", "gold": "khóa"}]
- ID `vsec_00102:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Hiệp định về thành lập Uỷ ban hỗn hợp hợp tác kinh tế, kỹ thuật 18/9/1991."
  - Prediction: "Hiệp định về thành lập Uỷ ban hỗn hợp hợp tác kinh tế, kỹ thuật 18/9/1991."
  - Primary target: "Hiệp định về thành lập Ủy ban hỗn hợp hợp tác kinh tế, kỹ thuật 18/9/1991."
  - References: [{"pos": [23, 25], "type": "spell", "level": "vsec", "template": "syllable", "gold": "Ủy"}]
- ID `vsec_00123:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Đến khi kết thức quá trình thì tất cả các nút trên mạng đều sẽ tìm ra được bước truyền kế tiếp tối ưu đến tất cả mọi đích, và tổng chi phí tốt nhất nhờ vào thuật toán phân phối tối ưu."
  - Prediction: "Đến khi kết thức quá trình thì tất cả các nút trên mạng đều sẽ tìm ra được bước truyền kế tiếp tối ưu đến tất cả mọi đích, và tổng chi phí tốt nhất nhờ vào thuật toán phân phối tối ưu."
  - Primary target: "Đến khi kết thúc quá trình thì tất cả các nút trên mạng đều sẽ tìm ra được bước truyền kế tiếp tối ưu đến tất cả mọi đích, và tổng chi phí tốt nhất nhờ vào thuật toán phân phối tối ưu."
  - References: [{"pos": [12, 16], "type": "spell", "level": "vsec", "template": "syllable", "gold": "thúc"}]
- ID `vsec_00171:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Dường nhiên liệu bị rò rỉ."
  - Prediction: "Dường nhiên liệu bị rò rỉ."
  - Primary target: "Dường như nhiên liệu bị rò rỉ."
  - References: [{"pos": [0, 5], "type": "spell", "level": "vsec", "template": "syllable", "gold": "Dường như"}]
- ID `vsec_00186:0`; TP/FP/FN=0/0/1; status=ok
  - Input: "Tấn công chiếm quyền root (U2R) là dạng tấn công mà kể tấn công cố gắng truy cập vào máy tính nạn nhân như một người dùng bình thường bằng các kỹ thuật khác nhau như dò tìm mật khẩu, tấn công từ điển."
  - Prediction: "Tấn công chiếm quyền root (U2R) là dạng tấn công mà kể tấn công cố gắng truy cập vào máy tính nạn nhân như một người dùng bình thường bằng các kỹ thuật khác nhau như dò tìm mật khẩu, tấn công từ điển."
  - Primary target: "Tấn công chiếm quyền root (U2R) là dạng tấn công mà kẻ tấn công cố gắng truy cập vào máy tính nạn nhân như một người dùng bình thường bằng các kỹ thuật khác nhau như dò tìm mật khẩu, tấn công từ điển."
  - References: [{"pos": [52, 54], "type": "spell", "level": "vsec", "template": "syllable", "gold": "kẻ"}]

## Interpretation

This full SELECT run measures the frozen top-1 configuration. Per-sentence outputs and references support further review; semantic preservation and training overlap require separate audits.
