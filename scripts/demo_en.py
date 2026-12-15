# -*- coding: utf-8 -*-
"""
scripts/demo_en.py — Demo Gradio cho nhánh tiếng Anh

Dán đoạn văn -> đoạn đã sửa + chỗ sửa tô màu + bảng từng câu (T5 top-1 so với tầng chọn).
Chạy (lần đầu tải T5 + GPT-2, khoảng 1.4 GB):
    pip install gradio
    python -m scripts.demo_en              # mở http://127.0.0.1:7860
    python -m scripts.demo_en --share      # tạo link công khai tạm thời để gửi thầy/nhóm
"""
from __future__ import annotations

import argparse
import difflib
import html
import re
import time

_TOK = re.compile(r"\s+|\w+|[^\w\s]")

REASONS = {"accepted": "nhận bản sửa", "kept_original_margin": "giữ câu gốc (không đủ chắc)",
           "no_valid_candidate": "giữ câu gốc (không có ứng viên hợp lệ)"}

EXAMPLES = [
    "Last summer I go to the beach with my family. We was very happy because the weather were nice. "
    "My brother swimmed all day and I readed two book.",
    "Dear Sir, I am writing to apply for the job which I saw in the newspaper. I have work as a waiter "
    "for three years so I have many experience. I can speak english and french fluently.",
    "In my opinion, public transport is more better than private cars. It help to reduce pollution and "
    "traffic jam. However many people still prefer to drive, because buses is often late.",
]


def diff_html(a: str, b: str) -> str:
    ta, tb = _TOK.findall(a), _TOK.findall(b)
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes():
        if tag == "equal":
            out.append(html.escape("".join(ta[i1:i2])))
            continue
        if i2 > i1:
            out.append(f'<del style="color:#b42318">{html.escape("".join(ta[i1:i2]))}</del>')
        if j2 > j1:
            out.append(f'<ins style="color:#067647;text-decoration:none;font-weight:600">'
                       f'{html.escape("".join(tb[j1:j2]))}</ins>')
    return ('<div style="line-height:1.9;font-size:16px;white-space:pre-wrap">' + "".join(out) + "</div>"
            '<div style="font-size:12px;opacity:.7;margin-top:6px"><del>đỏ</del> = bỏ, '
            '<b style="color:#067647">xanh</b> = thêm</div>')


def build_app(pipe):
    import gradio as gr

    def run(text, show):
        if not text or not text.strip():
            return "", "", [], ""
        t0 = time.time()
        out = pipe.correct(text)
        target = out["corrected"] if show == "Tầng chọn (run C)" else out["top1"]
        rows = [[i + 1, s["source"], s["top1"], s["chosen"], REASONS.get(s["reason"], s["reason"]),
                 s["n_candidates"]] for i, s in enumerate(out["sentences"])]
        n_changed = sum(s["chosen"] != s["source"] for s in out["sentences"])
        note = (f"{len(rows)} câu, sửa {n_changed} câu · {time.time() - t0:.1f} giây · "
                f"cấu hình khóa: w_logp={out['config']['w_logp']}, w_pll={out['config']['w_pll']}, "
                f"τ={out['config']['tau'] if out['config']['tau'] is not None else '-inf'}")
        return target, diff_html(text, target), rows, note

    with gr.Blocks(title="MrCheck — English GEC") as app:
        gr.Markdown("## MrCheck · Rà soát lỗi tiếng Anh theo đoạn văn\n"
                    "T5 sinh ứng viên cho từng câu → GPT-2 chấm độ trôi chảy → tầng chọn quyết định "
                    "sửa hay giữ câu gốc.")
        with gr.Row():
            with gr.Column():
                inp = gr.Textbox(label="Đoạn văn tiếng Anh", lines=8)
                show = gr.Radio(["Tầng chọn (run C)", "T5 top-1 (run B)"], value="Tầng chọn (run C)",
                                label="Hiển thị kết quả của")
                btn = gr.Button("Kiểm tra", variant="primary")
            with gr.Column():
                out_text = gr.Textbox(label="Đoạn đã sửa", lines=8)
                out_html = gr.HTML()
        note = gr.Markdown()
        table = gr.Dataframe(headers=["#", "Câu gốc", "T5 top-1", "Tầng chọn", "Lý do", "Số ứng viên"],
                             wrap=True, label="Chi tiết từng câu")
        gr.Examples([[e] for e in EXAMPLES], inputs=[inp])
        btn.click(run, [inp, show], [out_text, out_html, table, note])
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Demo Gradio nhánh tiếng Anh")
    ap.add_argument("--share", action="store_true", help="tạo link công khai tạm thời")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    from en.margin_pipeline import EnglishPipeline
    print("Đang nạp T5 + GPT-2 (lần đầu sẽ tải về)...")
    pipe = EnglishPipeline()
    build_app(pipe).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
