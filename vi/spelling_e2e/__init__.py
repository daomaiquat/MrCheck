"""Kiến trúc sửa chính tả tiếng Việt end-to-end.

Theo docs/vi/ke_hoach_chinh_ta_end_to_end.md: detector đánh dấu vùng/khe nghi
lỗi, các nguồn (rule, copy, MLM, bmd1905) đề xuất edit chuỗi, pool câu ứng viên
được ghép từ edit, bộ chọn trả ID và chương trình áp đúng edit đã lưu.
"""
