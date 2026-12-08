# Hướng điền từ + sửa từ lỗi: sinh ứng viên ngoài từ điển nhãn

Cập nhật 2026-12-05. Tài liệu thiết kế để đọc lại trước khi làm: mở rộng nguồn ứng viên cho hai loại slot **sai** (thay từ) và **thiếu** (điền từ), đo bằng CPU trước khi đụng tới huấn luyện. [Kế hoạch chung](../../plan_v2.md) · [Kiến trúc GECToR tiếng Việt](spelling_model_architecture.md) · [progress.md](../../progress.md)

Tài liệu này **không còn phụ thuộc lượt GPU đối chứng bmd1905-v2**. Theo quyết định ngân sách 2026-12-08, lượt Kaggle 105.000 bước trên bmd1905-v2 **đã hủy**; trần OOV 14,99% đo trên CPU (mục 1) vẫn là tham chiếu, không chờ `sacrebleu_test.json`. Ưu tiên dồn vào hoàn thiện model chính tả GECToR (tầng chọn + bucket B + FINAL).

## 1. Vì sao làm: nút thắt đã đo, không phải phỏng đoán

Bốn nhóm slot bỏ sót trên VSEC SELECT (checkpoint `keep_0p5` epoch 8, decoder khóa, 1.185 FN trong 1.667 slot gold, `runs/vi/gector_select_diagnosis/select_error_analysis.json`):

| Nhóm | Tỷ lệ FN | Nếu gỡ hết (+recall) | Gỡ bằng |
|---|---:|---:|---|
| A · gold ngoài từ điển nhãn | 12,6% | +8,9 | tầng sinh ứng viên (tài liệu này) |
| B · detect < 0,2 | 36,5% | +25,9 | dữ liệu nhiễu, phải train lại |
| C · phát hiện nhưng chọn sai thẻ | 43,9% | +31,2 | xếp hạng trong pool nhỏ (tài liệu này) |
| D · gold top-1 nhưng p < 0,1 | 6,8% | +4,9 | ngưỡng/tầng chọn |

Số bổ sung quyết định thiết kế:

- **Trần oracle pool hiện tại 55,25%** (top-5 non-KEEP vòng 0) so với recall thực 28,91%: encoder đã thấy lỗi ở hơn nửa slot, tầng quyết định vứt thông tin đi (`vi/evaluation/topk_pool_eval.py`). Pool này bị chặn bởi top-5 **trong từ điển nhãn**.
- **Cặp chưa gặp: recall 5,39%** so với đã gặp 47,78% — yếu tố cấu trúc, gỡ bằng nhiễu tổng hợp theo quy tắc (đã sinh 8.753 cặp, chờ lượt train 2 seed).
- **Trần OOV trên test bmd1905-v2** (đo 2026-12-05, luồng teacher của `prepare.py`, ghi trong `progress.md`): 2.933/19.571 dòng cần sửa (14,99%) có ≥1 nhãn gold ngoài từ điển 116.557; phân loại 3.833 nhãn thiếu: **53,5% chưa gặp ở đâu** (danh từ riêng, từ nước ngoài), **38,8% là biến thể gắn dấu câu** của token đã có trong từ điển, 5,8% có trong nguồn khác hoa/thường, 1,9% có sẵn trong nguồn.
- **Kiến trúc tag đã biểu diễn đủ hai phép sửa** (kiểm chứng `edit_rounds`):
  - tách từ ghép: `sinhviên → sinh viên` = vòng 1 `REPLACE_sinh` + vòng 2 `APPEND_viên`;
  - thiếu âm tiết: `thỏa → thỏa mãn` = `APPEND_mãn`;
  - `REPLACE` không bao giờ chứa khoảng trắng (0/87.821 nhãn) nhưng không cần: tách ghép đi qua `REPLACE` + `APPEND` nhiều vòng.
  Nút thắt thật là **ứng viên** (bị khoá trong từ điển nhãn học từ train), **detect** (bucket B) và **xếp hạng** (softmax phẳng 116k lớp), không phải khả năng biểu diễn.

## 2. Thiết kế: ba tầng, giữ nguyên tầng 1 và 3 đã có kế hoạch

```
câu vào → [Tầng 1] GECToR detect + tag (giữ nguyên, precision đã tốt)
        → [Tầng 2] sinh ứng viên KHÔNG phụ thuộc từ điển nhãn
        → [Tầng 3] tầng chọn hợp nhất w1·z(model) + z(PLL) — plan_v2.md mục I.6
```

Tầng 2 sinh ứng viên, tách theo hai phép sửa:

### 2.1 Sửa từ sai (slot sai)

| Nguồn ứng viên | Cơ chế | Tư liệu sẵn có |
|---|---|---|
| Bảng nhầm lẫn từ thống kê | ứng viên theo quy tắc cặp sai→đúng, không cần gặp cặp trong train | 1.855 cặp trên 901 âm tiết, sinh bởi `vi/data/vsec_style_noise.py` từ train 60% VSEC TUNE |
| Biến âm tiết trên kho đóng | permutation dấu thanh + dấu phụ, hoa/thường, edit distance ≤ 2 với âm tiết nguồn, lọc qua kho âm tiết hợp lệ (~17k) | kho âm tiết dựng từ vocab PhoBERT + từ điển tiếng Việt; nhánh CSC tiếng Trung là tiền lệ gần nhất (ứng viên theo phát âm + xếp hạng MLM) |
| Copy nguồn | đúng ký tự hoặc khác hoa/thường | gỡ 1,9% + 5,8% trong OOV test bmd |

### 2.2 Điền từ thiếu (slot thiếu)

| Nguồn ứng viên | Cơ chế | Ghi chú |
|---|---|---|
| MLM PhoBERT mask-tại-slot | slot sai: mask token nguồn, lấy top-k khác chính nó; slot thiếu: mask token kế sau vị trí chèn, lấy top-k làm ứng viên chèn | ứng viên nằm trên toàn vocab PhoBERT 64k, **không** bị khoá trong từ điển nhãn — gỡ trực tiếp nhóm "unseen thật" 53,5% |
| N-gram tiếp nối | hậu tố thường gặp của tiền ngữ cảnh, từ corpus lớn | máy n-gram có sẵn `vi/data/ngram_overlap.py` |

MLM mạnh với tiếng Việt ở nhóm này vì hư từ ("đã", "được", "của") và âm tiết ghép ("thỏa [?] của mọi người") dễ đoán theo ngữ cảnh.

Tầng 3 chấm **mọi ứng viên từ mọi nguồn + KEEP** bằng `w1·z(model) + z(PLL)` rồi argmax. Hạ tầng chọn từ plan I.6 xuống mức slot: cùng công thức, khác đơn vị chấm.

## 3. Bước 1 cần làm trước tiên: đo lại trần oracle (CPU, không train)

Mở rộng `vi/evaluation/topk_pool_eval.py`, **không đổi checkpoint hay decoder khóa**:

1. Giữ nguyên bộ khóa: checkpoint `checkpoints/vi/gector_followup/keep_0p5/model.pt`, decoder `non_keep`, detect 0,2, tag 0,1, tối đa 5 vòng, SELECT theo `selection_lock.json`.
2. Thêm nguồn pool: (a) MLM top-k tại slot (k ∈ {5, 10, 20}), (b) confusion top-k từ bảng 1.855 cặp + biến thể dấu trên kho âm tiết, (c) copy nguồn chuẩn hóa hoa/thường.
3. Đo: trần oracle hợp nhất (gold nằm trong pool mới, bỏ mọi cổng) theo từng nguồn và hợp lại; so với 55,25% hiện tại.
4. Ràng buộc: chỉ dùng TUNE/SELECT; **FINAL nguyên trạng**; không đụng các lượt VSEC đã khóa.

**Tiêu chí quyết định:**

| Trần oracle mới | Quyết định |
|---|---|
| ≥ 70% | triển khai tầng chọn PLL theo I.6, đo recall/F₁ thực + câu sạch bị sửa trên SELECT |
| 60–70% | xét thêm nguồn (n-gram, mở k) trước khi làm tầng chọn |
| < 60% | hướng ứng viên không đủ của ăn — dừng, dồn lượt train nhiễu cho bucket B |

## 4. Bước 2 (nếu đạt): ghép tầng chọn

- Chấm pool bằng `w1·z(model) + z(PLL)`; quét `w1` và ngưỡng trên SELECT, giữ guardrail bmd1905 và câu sạch wiki như lượt khóa.
- Cảnh báo của plan_v2.md I.7: **PLL và GECToR cùng nền PhoBERT → tín hiệu đếm hai lần**; chạy ablation bỏ PLL và ablation đổi LM chấm PLL (BARTpho teacher-forced), báo điểm theo từng nguồn.

## 5. Bước 3: bucket B và cặp chưa gặp phải train

Tầng 2/3 không gỡ được detect (bucket B, +25,9) và unseen (5,39%): hai lượt train với nhiễu VSEC theo 2 seed đã thiết kế trong `progress.md` (8.753 cặp nhiễu, vocab 3.613, 26.783 mẫu vòng) vẫn là việc phải làm. Thứ tự hợp lý: đo trần (bước 1) → nếu đạt thì ghép tầng chọn và train nhiễu song song, vì hai việc gỡ hai bucket khác nhau.

## 6. Không làm

- **Phình từ điển nhãn bằng corpus ngoài**: đầu labeling tăng tuyến tính theo số nhãn (hiện 768 × 116.557 ≈ 89,6 triệu tham số), softmax loãng hơn, calibration hỏng, mua được dải dài danh từ riêng.
- **Train seq2seq mới từ đầu** cho vai trò này: bmd1905 đã là đối chứng sẵn; nếu cần sinh tự do, hướng đúng là tag-then-generate (tagger xử lý phần lớn, slot OOV chuyển cho generator nhỏ) — chỉ mở khi tầng 2/3 hết dư địa.
- **Đổi checkpoint, decoder hoặc SELECT đã khóa** giữa lượt đo — mọi so sánh mất nghĩa.

## 7. Ghi chú: lượt đối chứng bmd1905-v2 đã hủy

Theo quyết định ngân sách 2026-12-08, **không chạy** lượt GPU 105.000 bước trên bmd1905-v2, nên sẽ không có `sacrebleu_test.json`. Các số đo CPU của lượt chuẩn bị vẫn giữ làm tham chiếu: trần OOV 14,99% và phân loại nhãn thiếu (mục 1). bmd1905 giữ vai zero-shot đã đo (baseline + nguồn ứng viên). Không chờ kết quả Kaggle; tiếp tục thẳng theo thứ tự: đo/ghép tầng chọn (mục 4), song song train nhiễu 2 seed cho bucket B (mục 5), rồi khóa cấu hình và chấm VSEC FINAL một lần.
