# Đối chứng GECToR với bmd1905-v2

| Phần | Cấu hình |
|---|---|
| Train | Toàn bộ 339.993 dòng `train.csv`, revision `44476b93567061c440e952a69405de2631f4afe1` |
| Test | Toàn bộ 20.000 dòng `test.csv` ở cùng revision |
| Tiền xử lý chung | Tokenizer BARTpho, giới hạn 512 token cho đầu vào và tham chiếu như notebook gốc |
| GECToR | Khởi tạo từ PhoBERT-base, hai đầu detect/tag mới, 105.000 bước cập nhật cố định |
| So sánh | bmd1905-v2 đã công bố ở revision `a3d3423` và GECToR sau đủ số bước. Cùng thứ tự câu test, cùng tham chiếu, SacreBLEU corpus |

Baseline dùng giải mã greedy với giới hạn 20 token tính cả token mở đầu của decoder. Đây là cấu hình mặc định của Transformers 4.38.2 mà checkpoint ghi lại. Bước chuyển token BARTpho về văn bản áp dụng cùng quy tắc khoảng trắng của phiên bản đó. Báo cáo lưu tham số sinh và chữ ký SacreBLEU. [Notebook tháng 4/2024 của tác giả](https://github.com/bmd1905/vietnamese-correction/blob/e849182245bd7a20ceec330fa7b31e8ac41f496d/train_v2.ipynb) · [Cấu hình checkpoint](https://huggingface.co/bmd1905/vietnamese-correction-v2/blob/a3d342348d39d87622aa58aabd07de38ade8c17b/config.json)

GECToR dùng một vị trí ở đầu câu để học chèn từ và chia câu dài thành các cửa sổ PhoBERT 128 subword. Mỗi dòng train vẫn có ít nhất một mẫu nhãn, kể cả dòng lặp và dòng giữ nguyên. Bộ chuẩn bị kiểm tra rằng áp các nhãn sẽ dựng lại đích đã qua tokenizer BARTpho. Số lần chia cửa sổ, cắt subword của một token quá dài và dùng căn chỉnh dự phòng nằm trong manifest.

Trainer chỉ đọc tập train. Số bước cố định từ trước và bộ giải mã GECToR dùng argmax của hai đầu trong tối đa 5 vòng. Hai model cùng được chấm ở cuối bằng test gốc. Các lượt VSEC của dự án dùng đường chạy riêng.

## Chạy trên Kaggle GPU

Trong notebook đã đóng gói, đính kèm ZIP qua một input riêng tư, bật Internet và chọn GPU. Notebook nạp đúng dữ liệu, chuẩn bị cửa sổ train, lưu checkpoint định kỳ và chấm hai model khi đủ 105.000 bước.

Nếu một phiên chưa đủ số bước, notebook lưu checkpoint gồm trọng số, optimizer và scheduler rồi dừng có kiểm soát. Lưu output của phiên đó trên Kaggle rồi đính kèm làm input cho lần chạy tiếp theo. Giữ cùng loại GPU và các cài đặt trong notebook để khớp manifest.

Đầu ra cuối là `/kaggle/working/bmd1905_v2_shared/sacrebleu_test.json`. Notebook và gói ZIP bàn giao nằm trong `local/kaggle/gector/bmd1905_v2/`. Dữ liệu đã xử lý ở máy này nằm trong `runs/vi/bmd1905_v2_shared/`.
