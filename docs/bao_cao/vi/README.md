# Nhánh tiếng Việt — bản final

Hệ chính tả final dùng **PhoBERT detector → rule/copy/MLM + ProtonX → gộp edit → logistic full seed 7 → Qwen xác minh → ghép đoạn theo offset gốc**.

- [Kiến trúc và cấu hình](kien_truc_final_tieng_viet.md).
- [Ba bảng kết quả FINAL](bang_thuc_nghiem_bao_cao_tieng_viet.md): detector, sửa lỗi và đối chứng ngữ cảnh.
- [Sơ đồ detector](so_do_detector_phobert.svg) và [sơ đồ toàn hệ](so_do_kien_truc_final_tieng_viet.svg).
- [Dàn ý báo cáo](../dan_y_bao_cao_final_acl.md).
- [Ngữ pháp qua API](llm_grammar_api.md): phần mở rộng ứng dụng, tách khỏi số đo chính tả FINAL.
- [Kết quả SELECT/dev lịch sử](bang_thuc_nghiem_select_20261220.md) và nhật ký (tài liệu/artifact ngoài bản demo).

Mã nằm ở `vi/spelling_e2e/`, serving tại `api/vi_edit_mvp.py`. API và giao diện mặc định `edit_qwen`; `edit_logistic` là đối chứng không Qwen. `edit_llm_context` dùng Gemini, chưa có đánh giá FINAL. H1 `rerank8` và GECToR `gector` chỉ bật khi chọn rõ.

[Cài đặt và checkpoint](../../../README.md) · [Bản đồ repo](../../../STRUCTURE.md) · Bản kê dọn (tài liệu/artifact ngoài bản demo)

Chuẩn bị dữ liệu bằng `python -X utf8 -m scripts.prepare_workspace`, rồi `python -X utf8 -m vi.spelling_e2e.prepare_data`. Trainer detector là `vi.spelling_e2e.train_detector`, fit logistic tại `scripts.vi.run_edit_mvp`/`scripts.vi.run_edit_full`. Dùng train cập nhật trọng số, dev chọn checkpoint, calibration/SELECT chọn ngưỡng; giữ nguyên lock FINAL. Tác vụ dài đóng bundle Kaggle, chỉ chạy smoke giới hạn ở local.

Thiết kế GECToR lịch sử (tài liệu/artifact ngoài bản demo) mô tả baseline gắn nhãn khác với PhoBERT span/gap detector final. Các kế hoạch H1 và hướng cũ ở `docs/khac/` là tài liệu lịch sử.
