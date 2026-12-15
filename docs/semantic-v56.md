# MrCheck · Thử nghiệm ngữ nghĩa tiếng Việt V5.6

V5.6 là lớp xử lý tùy chọn bọc quanh VietnamesePipeline. Mặc định ứng dụng vẫn chạy như trước. Chỉ bật dịch vụ bên ngoài khi người dùng có quyền gửi văn bản đến Google và đã kiểm tra hạn mức của dự án. Chưa phê duyệt bật mặc định.

## Dùng tại máy

Chạy từ thư mục gốc trong môi trường Python của MrCheck đã có trọng số, adapter LoRA, tệp handoff và tài nguyên tiếng Việt của Stanza. Bản thử dùng CPU, Python 3.13 và Stanza 1.15.1. Các tệp mô hình và báo cáo thử nghiệm được quản lý riêng.

```python
from vi.pipeline import VietnamesePipeline, BartphoGrammarGenerator
from vi.syntax_trial import load_parser
from vi.semantic_v56 import SemanticV56

generator = BartphoGrammarGenerator(device="cpu", local_files_only=True)
v4 = VietnamesePipeline(generator, semantic_trial=True, protect_terms=True,
                        structure_trial=True, syntax_parser=load_parser())
pipe = SemanticV56(v4)
result = pipe.process_paragraph("Chuyến phà sẽ sẽ rời bến lúc 6 giờ.")
print(result["corrected_text"])
```

Không có provider thì lớp V5.6 chỉ áp dụng quy tắc tại máy. Nếu V4 đã sửa, ưu tiên kết quả đó, trừ một trường hợp rút gọn từ lặp. Lớp cuối kiểm tra ranh giới câu, thuật ngữ và ngữ cảnh trước khi cập nhật các trường chosen và gen_source.

## Bật Gemini cho văn bản được phép chia sẻ

```python
from getpass import getpass
from vi.v56_gemini import GeminiProvider

provider = GeminiProvider(getpass("Gemini key: ").strip(), max_calls=3, timeout=20)
pipe = SemanticV56(v4, provider)
```

- Mỗi đối tượng provider có ngân sách riêng. Một đoạn có thể đi qua hai giai đoạn context và pair. Tạo lại đối tượng sẽ đặt lại ngân sách và bộ nhớ đệm. Chỉ dùng một luồng cho mỗi đối tượng.
- Chỉ gửi toàn bộ đoạn khi bộ chọn có khả năng nhận đề xuất. Mỗi yêu cầu chỉ gửi một đoạn. Kết quả được giữ trong bộ nhớ phiên. Không ghi khóa vào mã, log hay Git.
- Dịch vụ dùng gemini-3.5-flash-lite. Khi quá thời gian, hết ngân sách, gặp HTTP 403, 429, 503 hoặc phản hồi sai định dạng, lớp bọc giữ đầu ra nền. Không tự động thử lại. Không có cơ chế xác nhận Free Tier trong mã. HF_HUB_OFFLINE chỉ ảnh hưởng Hugging Face.
- Việc gọi trực tiếp dùng prompt theo đoạn. Điểm từ dự đoán cũ theo nhóm cần được kiểm chứng lại cho cấu hình này.

## Kiểm thử

```powershell
python -m unittest discover -s tests -p "test_v56_gemini.py" -v
python -m unittest discover -s tests -p "test_semantic_v56.py" -v
python -m unittest discover -s tests -p "test_semantic_trial.py" -v
python -m unittest discover -s tests -p "test_grammar_step0.py" -v
```

Kiểm thử kết nối tùy chọn trên ba câu mẫu cần Tkinter, model local, Stanza và xác nhận quyền gửi. Lệnh có thể gọi Gemini tối đa ba lần.

```powershell
$env:HF_HUB_OFFLINE="1"
python -X utf8 -u -m vi.evaluation.v56_check --smoke
```

## Chấm lại ngoại tuyến

Cần data_vi/vgec_probe_decision.jsonl và data_vi/paragraphs_tune.jsonl cùng các báo cáo dưới runs/vi/semantic_audit/ sau đây.

- context_v4/wiki_trial.json
- context_v52_decision/331b0c2e008a15cc/comparison_v52.json
- context_v55/8dee36ef3e66cb29/full204.json

```powershell
python -X utf8 -u -m vi.evaluation.v56_replay
python -X utf8 -u -m vi.evaluation.v56_check
```

Kết quả nằm trong context_v56/boundary_check.json và context_v56/routing.json. Trên máy mới cần cung cấp đúng các báo cáo này trước khi chấm lại. Bộ test đơn vị không cần các báo cáo.

| Cấu hình | Khớp trên 128 câu lỗi | Precision | Recall | F1 | Thay đổi trên 100 câu sạch |
|---|---:|---:|---:|---:|---:|
| V4 | 16 | 94,44% | 6,97% | 12,98% | 0 |
| Chấm lại trước kiểm tra ranh giới | 21 | 93,10% | 11,07% | 19,78% | 0 |
| Chấm lại có kiểm tra ranh giới | 20 | 92,86% | 10,66% | 19,12% | 0 |

Bộ kiểm tra chặn đề xuất ghép hai câu ở vgec_00195. Trên Wiki tune, 16/478 đoạn thay đổi (3,35%), tăng một đoạn so với V4 do rút dấu chấm kép cuối dòng nguồn. Bộ định tuyến không chọn đoạn Wiki nào để gửi. Trên VGEC, chín lượt định tuyến tái tạo lựa chọn từ cache. Đây là số lượt đủ điều kiện trong phép thử ngoại tuyến.

Thử trên máy phát triển đạt 30/30 test trong bốn nhóm. Lượt thử kết nối dùng hai yêu cầu, sửa dấu hỏi và bỏ từ “cần” thừa, giữ nguyên câu có “nên nhớ” tại máy. Chưa đo chất lượng gọi trực tiếp trên toàn bộ VGEC. Tập decision đã tham gia phát triển quy tắc. Cần kiểm chứng trên dữ liệu độc lập trước khi quyết định triển khai.
