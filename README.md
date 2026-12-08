# MrCheck

MrCheck là dự án sửa chính tả và ngữ pháp cho đoạn văn tiếng Việt và tiếng Anh. Hai nhánh dùng chung hợp đồng JSONL, bộ tách và ghép câu, cùng tầng chọn phương án sửa.

## Chạy thử trên CPU

Từ gốc repo, dùng Python 3.12 trong môi trường ảo đã kích hoạt. Các lệnh này dùng fixture có sẵn trong repo.

```sh
python -m pip install -r requirements-week1.txt
python -X utf8 -m pytest -q tests/test_vi_data.py tests/test_gector_tags.py
python -X utf8 -m scripts.run_experiment --run A --input data/vi/fixtures/demo_paragraphs.jsonl --output runs/vi/quickstart
```

Run A kiểm tra tách và ghép câu giữ nguyên đoạn đầu vào. Xem kết quả và manifest tại `runs/vi/quickstart/`.

## Cấu trúc repo

| Đường dẫn | Nội dung |
| --- | --- |
| `api/`, `common/` | Điểm vào API, hợp đồng JSONL, tách ghép câu và chọn ứng viên |
| `vi/`, `en/` | Mã xử lý, sinh ứng viên và đánh giá theo ngôn ngữ. Trainer tiếng Việt ở `vi/finetune/`. |
| `scripts/`, `tests/` | Lệnh chạy và kiểm thử. Công cụ phụ theo ngôn ngữ ở `scripts/vi/` và `scripts/en/`. |
| `data/vi/` | `raw/` và `snapshots/` chứa nguồn, `benchmarks/` chứa tập chấm và khóa, `training/` chứa cặp câu, `generated/` chứa tag và bản dựng |
| `data/en/` | `raw/wi+locness/` chứa dữ liệu gốc và giấy phép, `processed/` chứa các bộ TUNE/FINAL và đáp án |
| `checkpoints/<lang>/` | Trọng số đã tải về hoặc chọn để tái sử dụng, cùng tokenizer và manifest. Git bỏ qua. |
| `runs/<lang>/`, `reports/<lang>/` | Kết quả chạy mới nằm ở `runs/`. Các bảng và đầu ra đã chọn để chia sẻ nằm ở `reports/`. |
| `artifacts/`, `local/` | Gói demo bàn giao và workspace cá nhân. Git bỏ qua cả hai. |
| `docs/` | Hướng dẫn kỹ thuật và bàn giao theo ngôn ngữ |

**GECToR tiếng Việt.** Trainer ở `vi/finetune/train_gector.py`, cặp câu ở `data/vi/training/spelling_model/` và checkpoint đã chọn ở `checkpoints/vi/gector_followup/keep_0p5/model.pt`. Gói chạy riêng nằm ở `artifacts/vi/demo_handoff/`. [Chạy GECToR qua CLI](docs/vi/spelling_model_architecture.md#chạy-gector-qua-cli)

**Pipeline tiếng Anh.** `scripts.build_paragraphs` dựng dữ liệu vào `data/en/processed/`. Các lệnh `scripts.generate_candidates`, `scripts.run_selection` và `scripts.evaluate` dùng đầu ra mặc định ở `runs/en/baseline/`. Kết quả TUNE lưu sẵn ở `reports/en/baseline/`. Có thể đọc bản lưu bằng `python -m scripts.evaluate --prediction-dir reports/en/baseline`. [Dữ liệu và giấy phép](docs/en/data_guide.md)

- [Bản đồ module và đường dẫn đã chuyển](STRUCTURE.md) · [Kế hoạch và hợp đồng JSONL](plan_v2.md)
- [Luồng dữ liệu tiếng Việt](docs/vi/data_processing.md) · [Bàn giao tuần 1](docs/vi/week1.md)
- [Việc tiếp theo](docs/next_step.md) · [Nhật ký thí nghiệm](progress.md)
