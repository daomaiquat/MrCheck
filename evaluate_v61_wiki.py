"""Wiki split audit by default. --run enables offline paired evaluation. No VGEC locked inference."""
from pathlib import Path
import hashlib, json, re, unicodedata
from collections import Counter, defaultdict
D = Path("data_vi")
def load(name):
    return json.loads((D/name).read_text(encoding="utf-8-sig"))
def rows(name):
    with (D/name).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
def require(test, message):
    if not test:
        raise ValueError(message)
def norm(text):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))
def grams(words):
    for i in range(len(words)-11):
        yield words[i:i+12]
def sentences(r):
    for a,b in r["sent_spans"]:
        yield r["text"][a:b]
def original(r):
    text=r["text"]
    bound=len(text)
    for slot in sorted(r["noise_slots"],key=lambda v:v["pos"],reverse=True):
        a,b=slot["pos"]
        require(0<=a<=b<=bound,"Bad noise offsets")
        text=text[:a]+slot["gold"]+text[b:]
        bound=a
    return text
def main():
    lock=load("split_lock.json")
    names=["paragraphs_final.jsonl","wiki_grammar_final.jsonl","paragraphs_tune.jsonl","vgec_probe_decision.jsonl"]
    train="grammar_model_v2_reviewed/train.jsonl"
    hashes={k:hashlib.sha256((D/k).read_bytes()).hexdigest() for k in names+[train]}
    for k in names:
        require(hashes[k]==lock["files_sha256"][k],k+" mismatch")
    require(hashes[train]=="62125970719e9f8eda064f26637a7c9b945dd28420ee93874769aa639cd1ea7f","Train mismatch")
    ids=lock["wiki_articles_by_split"]
    old=load("week1_split_lock.json")["wiki_articles_by_split"]
    final=set(ids["final"])
    require(not final.intersection(ids["train"]+ids["tune"]),"Current split collision")
    hist=final.intersection(old["train"]+old["tune"])
    groups=("wiki_clean","wiki_grammar_seen","wiki_grammar_holdout")
    test=[r for r in rows(names[0]) if r["origin"] in groups]
    require(all(r["split"]=="final" for r in test),"Bad split")
    require(Counter(r["origin"] for r in test)=={k:lock["counts_by_split"]["final"][k] for k in groups},"Bad counts")
    require({r["para_id"]:r for r in test if r["origin"]!=groups[0]}=={r["para_id"]:r for r in rows(names[1])},"Wiki grammar copies differ")
    def training():
        for r in rows(train):
            yield r["text"]
            yield r["target"]
    def tuning():
        for r in rows(names[2]):
            yield from sentences(r)
            yield original(r)
        for r in rows(names[3]):
            yield r["text"]
            yield from r["references"]
    result=dict(sha256=hashes, historical_ids=sorted(hist), total=len(test),
                method="NFC, casefold, word tokens. Exact input sentence or paragraph vs indexed strings. 12-token windows also check reconstructed paragraphs.")
    flagged=set(hist)
    def article(r):
        key=re.match(r'wiki_\d+',r["para_id"])[0]
        require(key in final,"Unknown article")
        return key
    for name,src in [("train",training()),("tune_decision",tuning())]:
        exact=set()
        windows=set()
        for text in src:
            words=norm(text)
            if words:
                exact.add(words)
                windows.update(grams(words))
        counts=defaultdict(Counter)
        hit=set()
        for r in test:
            group=counts[r["origin"]]
            group["paragraphs"]+=1
            values=[norm(t) for t in sentences(r)]+[norm(r["text"]),norm(original(r))]
            same=any(w in exact for w in values)
            shared=any(g in windows for w in values[-2:] for g in grams(w))
            group["exact"]+=same
            group["shared12"]+=shared
            if same or shared:
                hit.add(article(r))
        flagged.update(hit)
        result[name]=dict(counts=counts,articles=sorted(hit))
        del exact,windows
    result["sensitivity_only"]={"articles":sorted(final-flagged),"counts":dict(Counter(r["origin"] for r in test if article(r) not in flagged))}
    result["note"]="Shared strings are risk flags, not proof of leakage. No independent-test certification. Never replace the full split with the sensitivity subset."
    out=Path("runs/vi/semantic_audit/context_v61/overlap.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    for k in ("historical_ids","train","tune_decision","sensitivity_only"):
        print(k,result[k])
    print(out.resolve())
    return result, test

HEAD="29dd3bdca9f9ca0ae3120f08aa9bfb0d0c513743"
def snapshot():
    import subprocess
    def git(*cmd):
        return subprocess.check_output(["git",*cmd],encoding="utf8").strip()
    require(git("rev-parse","HEAD")==HEAD,"Expected V6.1 commit 29dd3bd")
    require(not git("status","--porcelain","--","vi","common"),"Check changes under vi/common")
    hand=Path("runs/vi/step2/candidate-v2/step2_handoff.json")
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    require(sha(hand)=="519c15585707af2a750bd2b38127535f6628ffcaf737a4d58da13022bc62e126","Handoff changed")
    adapter=json.loads(hand.read_text(encoding="utf-8-sig"))["adapter"]
    for k,v in adapter["sha256"].items():
        require(sha(hand.parent/adapter["path"]/k)==v,"Adapter changed "+k)
    return {"commit":HEAD,"adapter":adapter["sha256"],"script":sha(Path(__file__))}

class Capture:
    def __init__(self,pipe):
        self.pipe=pipe
    def process_paragraph(self,text,para_id):
        r=self.pipe.process_paragraph(text,para_id=para_id)
        self.before=r["corrected_text"]
        return r

def score(test,audit,meta,out,pipe_factory):
    meta["audit"]=audit
    cache=out/hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:16]
    cache.mkdir(parents=True,exist_ok=True)
    (cache/"meta.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    keep=set(audit["sensitivity_only"]["articles"])
    totals=defaultdict(Counter)
    pipe=None
    seen=set()
    for i,r in enumerate(test,1):
        key=r["para_id"]
        require(key not in seen,"Duplicate id")
        seen.add(key)
        file=cache/(str(i)+".json")
        if not file.exists():
            if pipe is None:
                pipe=pipe_factory()
            pred=pipe.process_paragraph(r["text"],para_id=key)["corrected_text"]
            item=dict(id=key,v6=pipe.v6.before,v61=pred)
            tmp=file.with_suffix(".tmp")
            tmp.write_text(json.dumps(item,ensure_ascii=False),encoding="utf8")
            tmp.replace(file)
        item=json.loads(file.read_text(encoding="utf8"))
        require(item["id"]==key,"Bad checkpoint")
        target=original(r) if r["origin"]!="wiki_clean" else r["text"]
        def equal(a,b):
            return unicodedata.normalize("NFC",a)==unicodedata.normalize("NFC",b)
        scopes=["all"]
        if re.match(r'wiki_\d+',key)[0] in keep:
            scopes.append("sensitivity")
        for scope in scopes:
            t=totals[scope+"/"+r["origin"]]
            t["n"]+=1
            for k in ["v6","v61"]:
                t[k+"_exact"]+=equal(item[k],target)
                t[k+"_changed"]+=not equal(item[k],r["text"])
            t["gained"]+=equal(item["v61"],target) and not equal(item["v6"],target)
            t["lost"]+=equal(item["v6"],target) and not equal(item["v61"],target)
        if i%20==0 or i==len(test):
            print(i,"/",len(test),flush=True)
    summary=cache/"summary.json"
    payload=dict(commit=meta["commit"],metric="NFC exact paragraph, original noise slots restored",results=totals)
    summary.write_text(json.dumps(payload,indent=2),encoding="utf8")
    for k,t in sorted(totals.items()):
        print(k,dict(t))
    print(summary.resolve())
    return payload

def factory():
    from vi.evaluation.v6_compare import model
    from vi.semantic_v61 import SemanticV61
    return SemanticV61(Capture(model()))

if __name__=="__main__":
    import argparse,os
    p=argparse.ArgumentParser()
    p.add_argument("--run",action="store_true")
    args=p.parse_args()
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    require(hashlib.sha256((D/"split_lock.json").read_bytes()).hexdigest()=="d27c8af6fd619a54cda499c9cb29cc8e7d132d5fc4619f9a2b037dfaaab57f26","Split lock changed")
    audit,test=main()
    meta=snapshot()
    print("Preflight OK",len(test))
    if args.run:
        score(test,audit,meta,Path("runs/vi/semantic_audit/context_v61/wiki_eval"),factory)
