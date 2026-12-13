# TungCan/vit5-vi-correction-VLSP2026-UNETI — smoke SELECT

Source: https://huggingface.co/TungCan/vit5-vi-correction-VLSP2026-UNETI/blob/65961a5b2c95300aa486cee074427c90e6fca58e/README.md
Revision: `65961a5b2c95300aa486cee074427c90e6fca58e`; license: MIT.

## Configuration and measured results

N=6; TP/FP/FN=0/3/6; P=0.000000; R=0.000000; F0.5=0.000000; F1=0.000000.
Primary exact=0/6; multi-reference exact=0/6; changed=1/6.
Device=cpu, dtype=float32, batch=1, seed=7; generation/preprocessing limits are frozen in manifest.json. Status counts: {'ok': 6, 'too_long': 0, 'empty': 0, 'runtime_error': 0, 'hit_output_cap': 0}.
Inference seconds=23.004; throughput=0.261 sentences/s. Latency includes tokenize/generate/decode and excludes warm-up/model loading.

## Evidence and limits

Success examples are exact multi-reference outputs; failure examples are all other outputs. First ten in snapshot order are shown for each group; these examples are not group-level statistics.
Clean-change rate is not measured when the snapshot contains no clean sentences. Training-data overlap has not been ruled out. SELECT results do not establish quality on OCR, teencode, document layouts or multi-sentence grammar without representative labelled data.

## Successful examples (0 shown)

No examples in this run.

## Failure examples (6 shown)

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

## Interpretation

This is a six-input integration smoke, not a full SELECT benchmark. There is not enough evidence to rank models or conclude strengths by error category.
