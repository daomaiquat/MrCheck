# -*- coding: utf-8 -*-
"""Kiểm tra môi trường nhánh tiếng Anh (bước 0). Chạy từ thư mục gốc repo:

    python scripts/check_env_en.py

In ra [OK] / [LỖI] / [CẢNH BÁO] cho từng mục. Thoát mã 1 nếu có lỗi.
"""
from __future__ import annotations

import importlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data_en" / "wi+locness"
EXPECTED_ERRANT = "3.0.0"
EXPECTED_SPACY = "3.7.5"

problems = 0


def ok(msg):
    print(f"[OK]        {msg}")


def bad(msg):
    global problems
    problems += 1
    print(f"[LỖI]       {msg}")


def warn(msg):
    print(f"[CẢNH BÁO]  {msg}")


# 1. Python
v = sys.version_info
if (3, 10) <= (v.major, v.minor) <= (3, 12):
    ok(f"Python {v.major}.{v.minor}.{v.micro}")
else:
    bad(f"Python {v.major}.{v.minor}: cần 3.10–3.12 (spaCy 3.7.5 chưa hỗ trợ bản mới hơn)")

# 2. Thư viện
for name, pinned in [("errant", EXPECTED_ERRANT), ("spacy", EXPECTED_SPACY),
                     ("transformers", None), ("sentence_transformers", None),
                     ("sentencepiece", None), ("torch", None), ("pandas", None)]:
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "?")
        if pinned and ver != pinned:
            bad(f"{name} {ver}: cần đúng {pinned} (đổi bản có thể đổi điểm ERRANT)")
        else:
            ok(f"{name} {ver}")
    except Exception as e:  # noqa: BLE001
        bad(f"không import được {name}: {e.__class__.__name__}: {e}")

# 3. GPU (chỉ thông tin)
try:
    import torch
    if torch.cuda.is_available():
        ok(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        warn("không có GPU: chạy được phần dữ liệu/đánh giá; phần mô hình nên chạy trên Colab/Kaggle")
except Exception:
    pass

# 4. spaCy model + ERRANT chạy thật
try:
    import errant
    annotator = errant.load("en")
    orig = annotator.parse("This are gramamtical sentence .", tokenise=False)
    cor = annotator.parse("This is a grammatical sentence .", tokenise=False)
    edits = [(e.o_start, e.o_end, e.type, e.c_str) for e in annotator.annotate(orig, cor)]
    expected = [(1, 2, "R:VERB:SVA", "is"), (2, 2, "M:DET", "a"), (2, 3, "R:SPELL", "grammatical")]
    if edits == expected:
        ok("ERRANT + en_core_web_sm chạy đúng ví dụ chuẩn (3 edit)")
    else:
        bad(f"ERRANT ra kết quả lạ: {edits}")
except Exception as e:  # noqa: BLE001
    bad(f"ERRANT/spaCy model lỗi: {e.__class__.__name__}: {e}")

# 5. Dữ liệu
if not DATA.is_dir():
    bad(f"không thấy {DATA.relative_to(ROOT)} (đã đổi tên thư mục thành data_en/ chưa?)")
else:
    m2 = DATA / "m2" / "ABCN.dev.gold.bea19.m2"
    if m2.is_file():
        n = sum(1 for b in m2.read_text(encoding="utf-8").strip().split("\n\n") if b.startswith("S "))
        (ok if n == 4384 else bad)(f"ABCN.dev.gold.bea19.m2: {n} câu (kỳ vọng 4384)")
    else:
        bad("thiếu m2/ABCN.dev.gold.bea19.m2")
    total = 0
    for part in "ABCN":
        f = DATA / "json" / f"{part}.dev.json"
        if not f.is_file():
            bad(f"thiếu json/{part}.dev.json")
            continue
        with f.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        total += len(rows)
    (ok if total == 350 else bad)(f"json/*.dev.json: {total} bài (kỳ vọng 350)")

# 6. Dữ liệu không bị git theo dõi (giấy phép LOCNESS cấm phân phối)
try:
    out = subprocess.run(["git", "ls-files", "data_en/wi+locness"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.strip()
    if out:
        bad(f"git vẫn đang theo dõi {len(out.splitlines())} file dữ liệu: chạy "
            "`git rm -r --cached data_en/wi+locness` rồi commit")
    else:
        ok("dữ liệu gốc không bị git theo dõi")
except Exception as e:  # noqa: BLE001
    warn(f"không kiểm tra được git: {e}")

print()
print("Môi trường sẵn sàng." if problems == 0 else f"Còn {problems} lỗi cần sửa.")
sys.exit(1 if problems else 0)
