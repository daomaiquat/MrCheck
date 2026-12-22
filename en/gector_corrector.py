from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Dict, List, Optional

from common.span_merger import merge
from common.span_splitter import split_spans

try:
    from en.data.m2_loader import detokenize
except ImportError:
    from en.data.m2_dev_loader import detokenize

ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT / "en" / "gector.locked.json"
VERB_FILE = ROOT / "data" / "verb-form-vocab.txt"
VERB_URL = "https://github.com/grammarly/gector/raw/master/data/verb-form-vocab.txt"


def _restore_config(model, model_id: str):
    from huggingface_hub import hf_hub_download

    raw = json.loads(Path(hf_hub_download(model_id, "config.json")).read_text(encoding="utf-8"))
    for key, value in raw.items():
        if not hasattr(model.config, key):
            try:
                setattr(model.config, key, value)
            except Exception:
                object.__setattr__(model.config, key, value)
    return model


def _load_model(model_id: str):
    return _restore_config(_build_model(model_id), model_id)


def _build_model(model_id: str):
    import torch
    from gector.modeling import GECToR

    try:
        return GECToR.from_pretrained(model_id)
    except RuntimeError as err:
        if "meta" not in str(err):
            raise
    from huggingface_hub import hf_hub_download

    model = GECToR(GECToR.config_class.from_pretrained(model_id))
    state = None
    for fname in ("model.safetensors", "pytorch_model.bin"):
        try:
            path = hf_hub_download(model_id, fname)
        except Exception:
            continue
        if fname.endswith(".safetensors"):
            from safetensors.torch import load_file
            state = load_file(path)
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
        break
    if state is None:
        raise RuntimeError(f"No weight file found for {model_id}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    unexpected = [k for k in unexpected if not k.endswith("position_ids")]
    if missing or unexpected:
        raise RuntimeError(f"GECToR weights do not match: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model


class GECToRCorrector:
    def __init__(self, model_id: Optional[str] = None, keep_confidence: Optional[float] = None,
                 min_error_prob: Optional[float] = None, verb_file: Path = VERB_FILE, device: Optional[str] = None,
                 n_iteration: int = 5, batch_size: int = 32):
        import spacy
        import torch
        from gector.predict import load_verb_dict, predict
        from transformers import AutoTokenizer

        lock = json.loads(LOCKED.read_text(encoding="utf-8")) if LOCKED.exists() else {}
        chosen = lock.get("chosen", {})
        self.model_id = model_id or lock.get("model", "gotutiyan/gector-roberta-base-5k")
        self.keep_confidence = chosen.get("keep_confidence", 0.4) if keep_confidence is None else keep_confidence
        self.min_error_prob = chosen.get("min_error_prob", 0.7) if min_error_prob is None else min_error_prob
        if not Path(verb_file).exists():
            raise FileNotFoundError(f"Missing {verb_file}. Download it from {VERB_URL}")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _load_model(self.model_id).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.encode, self.decode = load_verb_dict(str(verb_file))
        self._predict, self._torch = predict, torch
        self.nlp = spacy.blank("en")
        self.n_iteration, self.batch_size = n_iteration, batch_size

    def config(self) -> Dict[str, object]:
        return {"model": self.model_id, "keep_confidence": self.keep_confidence,
                "min_error_prob": self.min_error_prob, "n_iteration": self.n_iteration}

    def correct_sentences(self, sentences: List[str]) -> List[str]:
        if not sentences:
            return []
        srcs = [" ".join(t.text for t in self.nlp(s) if not t.is_space) for s in sentences]
        with self._torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
            hyps = self._predict(self.model, self.tokenizer, srcs, self.encode, self.decode,
                                 keep_confidence=self.keep_confidence, min_error_prob=self.min_error_prob,
                                 n_iteration=self.n_iteration, batch_size=self.batch_size)
        return [s if h.split() == src.split() else detokenize(h.split())
                for s, src, h in zip(sentences, srcs, hyps)]

    def correct(self, text: str) -> Dict[str, object]:
        spans = split_spans(text)
        sources = [text[s:e] for s, e in spans]
        outs = self.correct_sentences(sources)
        return {"original": text,
                "corrected": merge(text, spans, [o if o != s else None for s, o in zip(sources, outs)]),
                "sentences": [{"source": s, "corrected": o} for s, o in zip(sources, outs)],
                "config": self.config()}
