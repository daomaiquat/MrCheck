"""Default is offline. --smoke sends synthetic examples only, after confirmation."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from common.paragraph_merger import merge_sentence_spans
from vi.data import read_paragraphs_jsonl
from vi.semantic_v56 import SemanticV56, choose, safe_parts
from vi.v56_gemini import GeminiProvider, possible

ROOT = Path("runs/vi/semantic_audit")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def wiki(root):
    rows = [r for r in read_paragraphs_jsonl("data_vi/paragraphs_tune.jsonl")
            if r.origin == "wiki_clean" and r.split == "tune"]
    saved = defaultdict(list)
    for item in read(root/"context_v4/wiki_trial.json")["sentence_items"]:
        saved[item["para_id"]].append(item)
    if len(rows) != 478 or len(saved) != 478:
        raise ValueError("Expected 478 clean paragraphs")
    old, changed, requests, diff = [], [], [], []
    for r in rows:
        parts = sorted(saved[r.para_id],key=lambda v:v["sent_id"])
        if ([x["source"] for x in parts] != [r.text[a:b] for a,b in r.sent_spans]
                or [x["sent_id"] for x in parts] != list(range(len(parts)))):
            raise ValueError("Wiki cache mismatch: "+r.para_id)
        base = merge_sentence_spans(r.text,r.sent_spans,[p["prediction"] for p in parts])
        def probe(stage, text):
            if possible(stage,text):
                requests.append((r.para_id,stage))
            return None
        target,reason = choose(r.text,base,probe)
        if target != base and safe_parts(r.text,target) is None:
            target = base
        if base != r.text:
            old.append(r.para_id)
        if target != r.text:
            changed.append(r.para_id)
        if target != base:
            diff.append(dict(id=r.para_id,source=r.text,v4=base,trial=target,rule=reason))
    summary = dict(n=len(rows),v4=len(old),local=len(changed),possible_calls=len(requests))
    return dict(summary=summary,requests=requests,changes=diff)


def routed_replay(root):
    reports=read(root/"context_v52_decision/331b0c2e008a15cc/comparison_v52.json")["reports"]
    pairs=read(root/"context_v55/8dee36ef3e66cb29/full204.json")["items"]
    def index(name):
        d=reports[name]
        return {x["para_id"]:x for x in d["clean_items"]+d["error_items"]}
    base,first,second=map(index,("V4","V5","V5.2_raw"))
    alt={x["id"]:x for x in pairs}
    if len(base)!=228 or set(base)!=set(first) or set(base)!=set(second) or len(alt)!=204:
        raise ValueError("Decision cache mismatch")
    calls=[]
    for key,r in base.items():
        def provider(stage,text):
            if stage=="context":
                if first[key]["source"]!=text or second[key]["source"]!=text:
                    raise AssertionError("Source mismatch")
                return first[key]["prediction"],second[key]["prediction"]
            if alt[key]["source"]!=text:
                raise AssertionError("Source mismatch")
            return alt[key]["a"],alt[key]["b"]
        def routed(stage,text):
            if not possible(stage,text):
                return None
            calls.append((key,stage))
            return provider(stage,text)
        if choose(r["source"],r["prediction"],provider)[0]!=choose(r["source"],r["prediction"],routed)[0]:
            raise AssertionError("Routing changed prediction: "+key)
    return calls


def smoke():
    import tkinter as tk
    from tkinter import simpledialog,messagebox
    from vi.pipeline import VietnamesePipeline, BartphoGrammarGenerator
    from vi.syntax_trial import load_parser
    root=tk.Tk()
    root.withdraw()
    root.attributes("-topmost",True)
    try:
        if not messagebox.askyesno("Free Tier","Đã kiểm tra Free Tier và đồng ý gửi tối đa 3 yêu cầu với câu mẫu tới Google Gemini?",parent=root):
            return
        key=simpledialog.askstring("Gemini","Dán API key mới tại đây",show="*",parent=root)
    finally:
        root.destroy()
    if not key:
        return
    client=GeminiProvider(key.strip(),max_calls=3,timeout=45)
    gen=BartphoGrammarGenerator(device="cpu",local_files_only=True)
    pipe=SemanticV56(VietnamesePipeline(gen,semantic_trial=True,protect_terms=True,
                      structure_trial=True,syntax_parser=load_parser()),client)
    for i,s in enumerate(("Vì sao chuyến xe vẫn chưa khởi hành.",
                          "Đề nghị các thành viên cần gửi báo cáo trước 9 giờ.",
                          "Tuy trời mưa, nên nhớ rằng chuyến xe vẫn chạy.")):
        n=client.remaining
        result=pipe.process_paragraph(s,para_id=f"demo_{i}")
        print(client.last_status if client.remaining<n else "local",s,"=>",result["corrected_text"])
    print("Requests:",3-client.remaining)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.smoke:
        smoke()
        return
    result=wiki(ROOT)
    result["decision_routes"]=routed_replay(ROOT)
    print("Wiki",result["summary"])
    print("Decision replay identical. Eligible stages:",len(result["decision_routes"]))
    dest=ROOT/"context_v56/routing.json"
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(dest.resolve())


if __name__=="__main__":
    main()
