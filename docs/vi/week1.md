# Bàn giao tuần 1 — tiếng Việt

Branch `feat/vi-week1-complete` bắt đầu từ `origin/feat/vi-data-week1`, commit
`06c8f76`. Các phép đo dưới đây chạy trên CPU ngày 01/12/2026. Không dùng LLM.

## Phần đã thực hiện

| Yêu cầu | Triển khai và bằng chứng |
|---|---|
| Schema dùng chung I.3 | `common/schema.py`: paragraph, candidate, selection; manifest ở `common/manifest.py`. `vi.data` giữ API cũ bằng re-export. |
| Tách–ghép và ca biên | Splitter trả offset ký tự, giữ newline trong câu; merger giữ nguyên ký tự ngoài span; kiểm tra câu lặp, câu rỗng, số câu và thứ tự. |
| Run A | `scripts/run_experiment.py --run A`; 8.308 đoạn / 15.693 câu TUNE giữ nguyên byte, tất cả bất biến qua. Bộ demo hai đoạn / 12 câu cũng qua. |
| Nhiễu chính tả và ngữ pháp | Giữ bộ sinh A/B/C và G1–G5 của branch gốc; thêm entry point dựng dữ liệu, snapshot nguồn, hash và bộ kiểm tra chia tập. |
| Probe zero-shot | 20 ví dụ độc lập, bốn câu mỗi khuôn; bmd1905 giữ nguyên 20/20, khớp một tham chiếu 0/20 sau chuẩn hóa đầu ra. |
| Jitter SBERT và FastText | Mỗi backend 500 cặp sạch/nhiễu, cùng danh sách, lấy câu sạch duy nhất từ Wikipedia TUNE; ghi phân bố theo A/B/C và nhiễu cosine với câu hàng xóm. |
| Tái lập | Revision checkpoint/tokenizer cố định, hash dữ liệu/trọng số, seed, tham số beam, phiên bản thư viện và hash mã nguồn trong manifest. |
| CI | 40 test qua trên cả Python 3.12 và 3.14; workflow CPU chạy test và run A trên fixture, không tải mô hình. |

`selection.jsonl` dùng trường `selections`, một mục cho mỗi `sent_id` từ 0 theo thứ tự.
`train` chỉ dùng nội bộ để chuẩn bị huấn luyện; `validate_exchange()` chỉ nhận
`tune`/`final` theo I.3. File FINAL chỉ được dựng/kiểm tra dữ liệu; chưa chạy mô
hình hoặc chọn ngưỡng trên FINAL.

Theo STRUCTURE.md/I.9, thay đổi `common/` và chi tiết tên trường schema **đang chờ
người nhánh tiếng Anh review chéo**. Chưa coi việc review này đã hoàn thành.

## Kết quả chẩn đoán

| Đại lượng trên 500 cặp | SBERT | FastText cc.vi.300 |
|---|---:|---:|
| Cosine sạch/nhiễu trung bình | 0,963100 | 0,986486 |
| Trung bình `1 − cosine(sạch, nhiễu)` | 0,036900 | 0,013514 |
| P95 của `1 − cosine(sạch, nhiễu)` | 0,104837 | 0,044340 |
| P95 độ lệch tuyệt đối cosine với hàng xóm | 0,064268 | 0,040096 |

SBERT không cắt token ở 1.500 đầu vào (sạch/nhiễu/hàng xóm), giới hạn 256 token.
FastText lấy trung bình vector âm tiết viết thường, có subword cho OOV; đây là
lựa chọn token hóa được khai báo, không phải UETsegmenter như corpus train gốc.
Không suy luận chất lượng sửa lỗi hay ưu thế mô hình từ bảng jitter.

`λ = 0`: AUC xếp hạng ứng viên và so tín hiệu gain với sàn nhiễu thuộc tuần 3.
Kết quả probe chỉ áp dụng cho 20 ví dụ này, không chứng minh checkpoint không
bao giờ sửa được ngữ pháp. Probe là chẩn đoán riêng, không làm train/tune hoặc
chọn siêu tham số; ví dụ G4/G5 trong probe không được nhập vào dữ liệu train/tune.

FastText binary khoảng 7,2 GB, đọc bằng mmap để phù hợp máy 8 GB RAM. Bộ đọc
đã so vector với `fasttext-wheel==0.9.2` trên 10 token IV/OOV/Unicode của mô hình
nhỏ huấn luyện riêng: sai lệch tuyệt đối tối đa 0 trong lần kiểm tra đã lưu.
Mô hình nhỏ này chỉ kiểm bộ đọc; số liệu jitter dùng cc.vi.300 chính thức.

## Dữ liệu và các giới hạn còn lại

`data/vi/benchmarks/split_lock.json` và báo cáo overlap của branch gốc được giữ nguyên.
Lock được track trong Git; báo cáo overlap đầy đủ chỉ giữ ở máy, bản tổng hợp
không chứa danh sách ID nằm ở `reports/vi/week1/legacy_overlap.json`.
Do file đầy đủ của lần chạy cũ không được commit, không tuyên bố khôi phục đúng
hash cũ. Bộ mới là snapshot độc lập ở `data/vi/generated/week1_release/`, có lock
riêng `data/vi/snapshots/week1_split_lock.json`, seed 42 và Wikipedia chia theo bài.

| Nguồn | TRAIN | TUNE | FINAL |
|---|---:|---:|---:|
| VSEC | — | 4.671 | 4.670 |
| ViLexNorm | — | 1.050 | 1.045 |
| Wikipedia sạch | 612 | 589 | 599 |
| Chính tả A | 612 | 589 | 599 |
| Chính tả B | 612 | 589 | 598 |
| Chính tả C | 612 | 589 | 599 |
| Ngữ pháp G1–G3 | 233 | 231 | 233 |
| Ngữ pháp hold-out G4/G5 | — | — | 178 |

Tổng 19.510 bản ghi, hash/chia bài/cách ly hold-out đều được kiểm tra.
Một đoạn FINAL không sinh được nhiễu B nên bị bỏ ở điều kiện B, không gán nhãn
đoạn không có lỗi thành đoạn nhiễu.

Mục tiêu dự kiến ≥400 đoạn/điều kiện/split **chưa đạt ở ngữ pháp**. Đây là số lượng
thực của snapshot tuần 1, không nhân bản đoạn để đủ chỉ tiêu. Trước khi khóa
FINAL tuần 2 cần bổ sung nguồn hoặc thống nhất giảm quy mô dựa trên số này.

Đã quét đầy đủ hai corpus tham chiếu: bmd1905 359.993 cặp, nrl-ai 459.478 cặp
train + 5.000 cặp val. Trong 1.800 đoạn Wikipedia, 815 đoạn có ít nhất một
8-gram trùng, gồm 273 đoạn khớp nguyên văn một câu/đoạn tham chiếu. Riêng TUNE:
260/589 đoạn bị gắn cờ, 89 khớp nguyên văn. Audit không tự sửa lock. Không dùng
snapshot chưa loại trùng này để tuyên bố kết quả ngoài miền; cần lọc hoặc phân
tầng trước bảng chính. Các cặp jitter chỉ là phép đo độ ổn định, chưa là đánh
giá khái quát hóa.

Nguồn VSEC public đang dùng chỉ có `is_correct` và các đáp án, không có nhãn
loại lỗi; loader gốc chia tầng theo **số lỗi**. Đáp án đa tham chiếu còn trong
raw VSEC và `load_vsec_entries().multi_ref_slots`; JSONL trao đổi chứa một gold.
Tuần đánh giá cần dùng các đáp án thay thế, không chỉ gold đầu tiên.

Snapshot Wikipedia giữ title/article ID và nội dung chính xác, kèm ghi công
CC-BY-SA-4.0. Không có revision từng bài hay mốc train chắc chắn của checkpoint,
nên không tuyên bố nguồn nằm sau thời điểm train. Hash gzip cố định nội dung.

## Điều chỉnh có căn cứ trong plan

- `vgec-forge` tại `952a9c1dd56e3234b8334c5fa31493e6e2d5e9b8` dùng Qwen làm
  generator/verifier, theo [README tại revision đã kiểm tra](https://github.com/nguyenbbt/vgec-forge/blob/952a9c1dd56e3234b8334c5fa31493e6e2d5e9b8/README.md).
  Vì trái I.1.1, không chạy tool này hoặc nhập dữ liệu LLM của nó; dùng quy tắc
  G1–G5 cục bộ. Adapter định dạng cũ vẫn tồn tại để tương thích.
- V.4.5 được sửa từ precision trên FINAL sang **TUNE** cho quyết định go/no-go,
  thống nhất với I.8. Quyết định cuối tuần 2 chưa được thực hiện ở tuần 1.
- Các mẫu quy tắc ngữ pháp có thể tạo biến thể vẫn chấp nhận được trong tiếng
  Việt; số đo tổng hợp phải ghi giới hạn này. Không coi ví dụ `đã ... rồi` hay
  `Dù ... nhưng` tự thân luôn sai. Thẩm định thủ công thuộc giai đoạn sau.

## Chạy lại

Dùng CPython có các package đã ghim. Máy hiện tại đã chạy ML bằng Python 3.14;
manifest lưu môi trường thực tế. Trong PowerShell có thể đặt `$pythonWeek1`
thành đường dẫn interpreter tương ứng; các lệnh dưới đây dùng `python` để gọn.

```powershell
python -m pip install -r requirements-week1.txt
python -m pytest -q
python -m scripts.vi.download_week1_data
python -m scripts.build_paragraphs --wiki-input data/vi/snapshots/wiki_week1.jsonl.gz --vsec data/vi/raw/VSEC.jsonl --vilexnorm data/vi/raw/vilexnorm --output data/vi/generated/rebuild
python -m scripts.vi.verify_week1_data --data-dir data/vi/generated/rebuild
python -m scripts.run_experiment --run A --input data/vi/generated/rebuild/paragraphs_tune.jsonl --output runs/vi/rebuild_A
```

Downloader dùng revision và SHA-256 trong `data/vi/snapshots/week1_sources.json`; không
dùng HEAD mới khi đã có lock. Builder từ chối ghi đè thư mục dữ liệu không rỗng.
File JSONL sinh mới dùng LF để hash nhất quán giữa Windows và Linux.
Đã dựng lại độc lập từ snapshot: lock và toàn bộ hash JSONL giống hệt bản bàn giao.

```powershell
python -m pip install -r requirements-week1-ml.txt
python -m scripts.vi.download_week1_assets
python -m vi.evaluation.zero_shot_probe --model-path checkpoints/vi/bmd1905--vietnamese-correction-v2 --revision a3d342348d39d87622aa58aabd07de38ade8c17b --local-files-only
python -m vi.evaluation.gain_precheck --input data/vi/generated/rebuild/paragraphs_tune.jsonl --output runs/vi/rebuild_jitter_sbert --backend sbert --model-path checkpoints/vi/keepitreal--vietnamese-sbert --revision a9467ef2ef47caa6448edeabfd8e5e5ce0fa2a23 --local-files-only
python -m scripts.vi.download_fasttext
python -m vi.evaluation.gain_precheck --input data/vi/generated/rebuild/paragraphs_tune.jsonl --output runs/vi/rebuild_jitter_fasttext --backend fasttext --model-path checkpoints/vi/fasttext/cc.vi.300.bin
python -m scripts.vi.audit_week1_overlap --input data/vi/generated/rebuild/paragraphs_tune.jsonl --output runs/vi/rebuild_overlap
```

FastText chính thức: [nguồn và license CC-BY-SA-3.0](https://fasttext.cc/docs/en/crawl-vectors.html).
Tệp nén tải 4,5 GB; checkpoint/binary/raw và JSONL lớn ở workspace, không commit.
Kiểm parity tùy chọn dùng Python có `fasttext-wheel==0.9.2`, `numpy==2.2.6` rồi chạy
`python -m scripts.vi.check_fasttext_reader`. Các số liệu báo cáo không dùng giả lập.

Kết quả đọc được ở `runs/vi/week1_probe/`, `week1_jitter_sbert/`,
`week1_jitter_fasttext/`, `week1_A_full_tune/`, `week1_A_demo/`,
`week1_data_validation/`, `week1_overlap_all/` và `week1_overlap_tune/`.

`runs/` là đầu ra sinh tự động, được gitignore. Bằng chứng gọn được commit ở
`reports/vi/week1/`: số tổng hợp/theo mức của jitter, báo cáo kiểm trùng không
chứa danh sách ID dài, toàn bộ probe 20 câu và các manifest. `index.json` ghi
hash của cả nguồn đầy đủ lẫn bản xuất, kèm tên trường đã lược bỏ. Code, test,
fixture, lock và snapshot nguồn nhỏ vẫn được track.

Sau khi có đủ kết quả ở các đường dẫn chuẩn, xuất lại bằng:

```powershell
python -m scripts.vi.export_week1_reports
```
