"""Offline paired diagnostic. No external API. Run in the MrCheck root."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from common.sentence_splitter import split_sentences_with_spans
from vi.semantic_v61 import SemanticV61

# Handwritten diagnostics. One preferred correction, not exhaustive.
pairs = [
("cause","Nguyên nhân chậm giao hàng là do việc đóng cảng.","Nguyên nhân chậm giao hàng là việc đóng cảng."),
("cause","Nguyên nhân mất sóng là do sự cố đường truyền.","Nguyên nhân mất sóng là sự cố đường truyền."),
("cause","Nguyên nhân thiếu nước là do tình trạng hạn hán kéo dài.","Nguyên nhân thiếu nước là tình trạng hạn hán kéo dài."),
("cause","Nguyên nhân cá chết là do hiện tượng thiếu ôxy.","Nguyên nhân cá chết là hiện tượng thiếu ôxy."),
("subject","Nhìn những tấm vé cũ gợi cho Mai bao kỷ niệm.","Những tấm vé cũ gợi cho Mai bao kỷ niệm."),
("subject","Nhìn các dãy phố ven hồ gợi lên hình ảnh một thị trấn nhỏ.","Các dãy phố ven hồ gợi lên hình ảnh một thị trấn nhỏ."),
("subject","Nhìn những vết nứt gợi cho kỹ sư một giả thuyết mới.","Những vết nứt gợi cho kỹ sư một giả thuyết mới."),
("subject","Nhìn các bức ký họa gợi lên không khí ngày hội.","Các bức ký họa gợi lên không khí ngày hội."),
("other","Vì sao cảng chưa mở cửa.","Vì sao cảng chưa mở cửa?"),
("other","Tổ kho đã đã nhận 18 thùng sữa.","Tổ kho đã nhận 18 thùng sữa."),
("other","Lan nộp sẽ đơn vào thứ Hai.","Lan sẽ nộp đơn vào thứ Hai."),
("other","Nhóm không chỉ thiết kế nên còn lắp đặt máy.","Nhóm không chỉ thiết kế mà còn lắp đặt máy."),
]
controls = [
"Nguyên nhân mất liên lạc có thể là do sự cố vệ tinh.",
"Nguyên nhân ngập lụt không phải là do việc xả nước.",
"Nguyên nhân chính là sự cố ở trạm bơm.",
"Nguyên nhân nào là do sự bất cẩn của lái xe?",
"Nguyên nhân hỏng máy là do đâu?",
"Nguyên nhân vụ cháy là do ai xác định?",
"Nhìn những bức tranh ấy, Hòa nhớ phố cũ.",
"Nhìn các con chơi đùa là niềm vui của bố.",
"Nhìn những tấm ảnh gợi lên ký ức đau buồn là điều Lan luôn tránh.",
"Nhìn các biểu đồ gợi lên nhiều câu hỏi là một bài tập hữu ích.",
"Nhìn những tấm ảnh gợi lên nỗi nhớ quê có thể khiến Nam xúc động.",
"Nhìn những chiếc lá rơi, bé An đếm đến 12.",
"Những ngọn đèn gợi lên hình ảnh đoàn tàu.",
"Nhìn những chiếc hộp này đi.",
"Tôi chưa nhận được 12 chiếc đèn của ca đêm.",
"Bao giờ cửa hàng cũng mở trước 7 giờ.",
"Vì sao cô ấy đi vẫn là một bí ẩn.",
"Đề nghị các đội mang theo dụng cụ cần thiết.",
"Tuy trời lạnh, nên nhớ rằng phòng máy vẫn cần thông gió.",
"Kho còn đúng 3 thùng và chưa thể giao cho ca đêm.",
]
cases = pairs + [("clean", s, s) for s in controls]


class Echo:
    def process_paragraph(self, text, para_id):
        return dict(corrected_text=text, selections=[
            dict(source=text[a:b], chosen=text[a:b], eligible_alternatives=0)
            for a,b in split_sentences_with_spans(text)])


class Capture:
    def __init__(self, pipe):
        self.pipe = pipe

    def process_paragraph(self, text, para_id):
        r = self.pipe.process_paragraph(text, para_id=para_id)
        self.before = r["corrected_text"]
        return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rules-only", action="store_true")
    args = parser.parse_args()
    if len(set(s for _,s,_ in cases)) != 32:
        raise ValueError("Invalid case list")
    if args.rules_only:
        base = Echo()
        mode = "rules_only"
    else:
        from vi.evaluation.v6_compare import model
        base = model()
        mode = "cpu"
    cap = Capture(base)
    pipe = SemanticV61(cap)
    rows = []
    for i,(group,s,g) in enumerate(cases, 1):
        key = f"Q{i:02}"
        new = pipe.process_paragraph(s, para_id=key)["corrected_text"]
        old = cap.before
        rows.append(dict(id=key, group=group, source=s, gold=g, before=old, after=new,
                         gained=old!=g and new==g, lost=old==g and new!=g))
        if old != new or (s==g and new!=s):
            print(key, s, " | ", old, " => ", new)
        if i%8==0:
            print(i,"/32",flush=True)
    folder = Path("runs/vi/semantic_audit/context_v61")
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / ("probe32_"+mode+".csv")
    with out.open("w",newline="",encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(mode, "cases_sha256", hashlib.sha256(json.dumps(cases).encode()).hexdigest())
    for k in ("before","after"):
        print(k,"exact",sum(r[k]==r["gold"] for r in rows if r["group"]!="clean"),"/12",
              "clean_changed",sum(r[k]!=r["source"] for r in rows if r["group"]=="clean"),"/20")
    print("gained", [r["id"] for r in rows if r["gained"]], "lost", [r["id"] for r in rows if r["lost"]])
    print(out.resolve())


if __name__ == "__main__":
    main()
