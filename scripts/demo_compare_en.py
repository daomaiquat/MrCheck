from __future__ import annotations

import argparse
import time

from scripts.demo_en import EXAMPLES, REASONS, diff_html

GECTOR = "GECToR (tagging)"
RUN_C = "T5 + tầng chọn (run C)"


def build_app(gector, pipe):
    import gradio as gr

    available = [name for name, obj in ((GECTOR, gector), (RUN_C, pipe)) if obj is not None]

    def run(text, systems):
        empty = ("", "", "", "", "", "", [])
        if not text or not text.strip():
            return empty
        g_txt = g_html = g_note = c_txt = c_html = c_note = ""
        g_sents, c_sents = None, None
        if gector is not None and GECTOR in systems:
            t0 = time.time()
            g = gector.correct(text)
            g_txt, g_html = g["corrected"], diff_html(text, g["corrected"])
            g_sents = [s["corrected"] for s in g["sentences"]]
            n = sum(s["corrected"] != s["source"] for s in g["sentences"])
            cfg = g["config"]
            g_note = (f"{len(g_sents)} câu, sửa {n} câu · {time.time() - t0:.1f} giây · "
                      f"keep_confidence={cfg['keep_confidence']}, min_error_prob={cfg['min_error_prob']}")
        if pipe is not None and RUN_C in systems:
            t0 = time.time()
            c = pipe.correct(text)
            c_txt, c_html = c["corrected"], diff_html(text, c["corrected"])
            c_sents = [s["chosen"] for s in c["sentences"]]
            n = sum(s["chosen"] != s["source"] for s in c["sentences"])
            cfg = c["config"]
            c_note = (f"{len(c_sents)} câu, sửa {n} câu · {time.time() - t0:.1f} giây · "
                      f"w_logp={cfg['w_logp']}, w_pll={cfg['w_pll']}, τ={cfg['tau']}")
            reasons = [REASONS.get(s["reason"], s["reason"]) for s in c["sentences"]]
        else:
            reasons = None

        from common.span_splitter import split_spans
        sources = [text[s:e] for s, e in split_spans(text)]
        rows = []
        for i, src in enumerate(sources):
            rows.append([i + 1, src,
                         g_sents[i] if g_sents and i < len(g_sents) else "",
                         c_sents[i] if c_sents and i < len(c_sents) else "",
                         reasons[i] if reasons and i < len(reasons) else ""])
        return g_txt, g_html, g_note, c_txt, c_html, c_note, rows

    with gr.Blocks(title="MrCheck — English GEC: GECToR vs T5") as app:
        gr.Markdown(
            "## MrCheck · So sánh hai cách sửa lỗi tiếng Anh\n"
            "**GECToR** gắn nhãn sửa cho từng từ (giữ / thay / xóa / chèn); "
            "**T5 + tầng chọn** sinh lại câu rồi chọn giữa câu gốc và các ứng viên.  \n"
            "Điểm trên tập FINAL (W&I+LOCNESS, 810 đoạn, F0.5 mức đoạn): "
            "GECToR **0,5751** · T5 + tầng chọn **0,4504**.")
        with gr.Row():
            with gr.Column(scale=3):
                inp = gr.Textbox(label="Đoạn văn tiếng Anh", lines=7)
            with gr.Column(scale=1):
                systems = gr.CheckboxGroup(available, value=available, label="Hệ thống")
                btn = gr.Button("Kiểm tra", variant="primary")
        gr.Examples([[e] for e in EXAMPLES], inputs=[inp])
        with gr.Row():
            with gr.Column():
                gr.Markdown(f"### {GECTOR}")
                g_html = gr.HTML()
                g_note = gr.Markdown()
                g_txt = gr.Textbox(label="Đoạn đã sửa (GECToR)", lines=5)
            with gr.Column():
                gr.Markdown(f"### {RUN_C}")
                c_html = gr.HTML()
                c_note = gr.Markdown()
                c_txt = gr.Textbox(label="Đoạn đã sửa (run C)", lines=5)
        table = gr.Dataframe(headers=["#", "Câu gốc", "GECToR", "T5 + tầng chọn", "Lý do (run C)"],
                             wrap=True, label="Chi tiết từng câu")
        btn.click(run, [inp, systems], [g_txt, g_html, g_note, c_txt, c_html, c_note, table])
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Demo so sánh GECToR và T5 + tầng chọn")
    ap.add_argument("--no-gector", action="store_true")
    ap.add_argument("--no-t5", action="store_true")
    ap.add_argument("--share", action="store_true", help="tạo link công khai tạm thời")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    if args.no_gector and args.no_t5:
        ap.error("cần ít nhất một hệ thống")

    gector = pipe = None
    if not args.no_gector:
        from en.gector_corrector import GECToRCorrector
        print("Đang nạp GECToR (lần đầu sẽ tải về khoảng 500 MB)...", flush=True)
        gector = GECToRCorrector()
        print(f"  GECToR: {gector.config()} trên {gector.device}", flush=True)
    if not args.no_t5:
        from en.margin_pipeline import EnglishPipeline
        print("Đang nạp T5 + GPT-2 (lần đầu sẽ tải về)...", flush=True)
        pipe = EnglishPipeline()
    build_app(gector, pipe).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
