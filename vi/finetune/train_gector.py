"""Train GECToR-PhoBERT hai đầu — trainer chính tả theo hợp đồng `spelling_model_architecture.md`.

Dataset và collator theo mục 2, model hai đầu theo mục 4, smoke test và chọn
checkpoint theo mục 6. Scorer dev nằm trong `vi/evaluation/slot_metrics.py`.

Quyết định chốt (đối chiếu hợp đồng):

| Quyết định | Mục |
|---|---|
| Train lấy mọi vòng của câu ``converged=true``, bỏ 5 vòng của ``vilexnorm_train_07737#0`` (lệch nội dung, bản xuất giữ để chẩn đoán) | 2 |
| Dev loss và đánh giá lọc câu đích Wiki trùng Wiki train theo ``" ".join(target.split())`` — còn 898 câu (465 VSEC, 371 ViLexNorm, 19 Wiki nhiễu, 43 Wiki sạch) | 2 |
| Label id theo đúng thứ tự mảng ``labels`` trong ``tag_vocab.json`` (KEEP=0, DELETE=1); guard đếm mẫu khớp hợp đồng 18.015 | 2, 12 |
| Hai đầu detect (nhị phân) + labeling; CE chỉ tính tại **subword đầu** của mỗi âm tiết, mọi vị trí khác ``-100`` | 4 |
| Token đích ngoài vocab (dev): bỏ khỏi loss đầu tag, **giữ** gold detect | 4 |
| Cold step đóng băng encoder, head chạy ``cold_lr=1e-3``; sau đó mở encoder 2e-5 / head 1e-4, warmup + linear decay | 6, 13 |
| max_len 128 subword kể cả ``<s>``/``</s>``, cắt ở biên token, đếm mọi câu bị cắt | 4 |
| Class weight = 1 cho smoke; trọng số lệch detect/KEEP là núm đo trên dev | 4, 6 |

Căn subword không dùng offsets mapping: PhoBERT là slow tokenizer (``PhobertTokenizer``,
không có ``return_offsets_mapping``), nhưng đo trên 1.715 câu train thật thì encode
từng token rồi ghép == encode cả câu (0 lệch — BPE không cắt xuyên biên từ). Collator
encode từng âm tiết rồi nối, nên chỉ số subword đầu biết ngay theo vị trí cộng dồn.

Smoke test (mục 6, mốc plan V.4.6): 50–100 bước có mở encoder, kiểm loss hữu hạn
hai đầu, encoder chỉ cập nhật sau khi mở, lưu rồi nạp lại checkpoint, dự đoán một
nhóm câu dev từ câu gốc. Manifest ghi microbatch, tỷ lệ cắt, peak VRAM, revision,
seed, cấu hình — theo schema I.3 của `plan_v2.md`.

Chạy smoke với dữ liệu đã xuất bởi ``vi.finetune.prepare_dataset``:
    python -X utf8 -m vi.finetune.train_gector \
        --tags-dir runs/vi/gector_data/spelling_tags \
        --spelling-dir runs/vi/gector_data/spelling_model \
        --revision 01daacda68afe13d83023d16ec647239e344a1e6 \
        --max-steps 100 --cold-steps 5 --micro-batch 8 --grad-accum 4 \
        --out-dir runs/vi/gector_smoke

Chạy đầy đủ (3 epoch, cold phase 1 epoch ≈ 563 bước với batch hiệu dụng 32):
    python -X utf8 -m vi.finetune.train_gector --max-steps 0 --epochs 3 \
        --tags-dir runs/vi/gector_data/spelling_tags \
        --spelling-dir runs/vi/gector_data/spelling_model \
        --cold-steps 563 --warmup-steps 300 --out-dir runs/vi/gector_v1

Ngưỡng ``τ_d``/``τ_t`` mặc định 0.5 được giữ cố định khi theo dõi dev.
Hiệu chỉnh ngưỡng chạy trên ``select`` sau khi khóa checkpoint (mục 7).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from vi.data.gector_tags import DELETE, KEEP, MAX_ROUNDS, apply_labels, tokenize
from vi.evaluation.slot_metrics import prf, score_vsec_edits, token_edits, vsec_slots

IGNORE = -100
# Hợp đồng mục 2: cặp ViLexNorm lệch nội dung, bản xuất giữ để chẩn đoán — Dataset bỏ khỏi batch train
EXCLUDED_TRAIN_PAIR = ("vilexnorm_train_07737", 0)
# Guard đếm theo mục 0 hợp đồng; lệch nghĩa là dữ liệu không phải bản đã kiểm
EXPECTED_TRAIN_SAMPLES = 18015
EXPECTED_DEV_SENTENCES = 898
DEFAULT_MODEL = "vinai/phobert-base"
PHOBERT_REVISION = "01daacda68afe13d83023d16ec647239e344a1e6"


# ---------------------------------------------------------------- dữ liệu
def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tag_vocab(path: Path) -> tuple[list[str], dict[str, int]]:
    """Thứ tự label id khóa theo mảng ``labels`` của ``tag_vocab.json`` (KEEP=0, DELETE=1)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    labels = data["labels"]
    if labels[:2] != [KEEP, DELETE] or len(labels) != len(set(labels)):
        raise SystemExit("tag_vocab.json cần KEEP=0, DELETE=1 và các nhãn không trùng")
    label_to_id = {label: i for i, label in enumerate(labels)}
    return labels, label_to_id


def load_train_rounds(tags_dir: Path, require_reference_export: bool = True) -> list[dict]:
    """Mọi vòng của câu ``converged=true``, trừ cặp bị loại theo hợp đồng."""
    out = []
    excluded = 0
    for rec in _read_jsonl(tags_dir / "train.jsonl"):
        if (rec["para_id"], rec["sent_idx"]) == EXCLUDED_TRAIN_PAIR:
            excluded += 1
            continue
        if rec["converged"]:
            out.append(rec)
    if excluded == 0 and require_reference_export:
        raise SystemExit(
            f"không tìm thấy mẫu nào của {EXCLUDED_TRAIN_PAIR} — dữ liệu {tags_dir} không phải bản xuất đã kiểm"
        )
    return out


def wiki_overlap_dev_filter(spelling_dir: Path) -> set[tuple[str, int]]:
    """Câu đích Wiki dev trùng Wiki train sau chuẩn hóa khoảng trắng (mục 2 hợp đồng).

    Chuẩn hóa là ``" ".join(target.split())``; bộ lọc áp cho cả ``wiki_spell`` lẫn
    ``wiki_clean`` của dev, dùng **câu đích** của Wiki train làm chuẩn.
    """
    train_targets = {
        " ".join(rec["target"].split())
        for rec in _read_jsonl(spelling_dir / "train.jsonl")
        if rec["source"] in ("wiki_spell", "wiki_clean")
    }
    dropped: set[tuple[str, int]] = set()
    for rec in _read_jsonl(spelling_dir / "dev.jsonl"):
        if rec["source"] in ("wiki_spell", "wiki_clean"):
            if " ".join(rec["target"].split()) in train_targets:
                dropped.add((rec["para_id"], rec.get("sent_idx", 0)))
    return dropped


def load_dev_rounds(tags_dir: Path, spelling_dir: Path) -> tuple[dict[tuple[str, int], list[dict]], dict[str, int]]:
    """Dev đã lọc: câu → các vòng tag theo thứ tự, kèm đếm câu giữ lại theo nguồn."""
    dropped = wiki_overlap_dev_filter(spelling_dir)
    sentences: dict[tuple[str, int], list[dict]] = {}
    kept_sources: Counter = Counter()
    for rec in _read_jsonl(tags_dir / "dev.jsonl"):
        key = (rec["para_id"], rec["sent_idx"])
        if key in dropped:
            continue
        if rec["round"] == 0:
            kept_sources[rec["source"]] += 1
        sentences.setdefault(key, []).append(rec)
    for group in sentences.values():
        group.sort(key=lambda r: r["round"])
    return sentences, dict(kept_sources)


# ---------------------------------------------------------------- collator
class GectorCollator:
    """Đóng gói mẫu tag: encode từng âm tiết, giữ chỉ số subword đầu, cắt ở biên token.

    Mỗi mẫu có thể có ``labels`` (train/dev loss) hoặc ``None`` (suy luận). Vị trí
    ngoài vocab đích nhận label ``IGNORE`` nhưng detect gold vẫn là 1 (mục 4 hợp đồng).
    """

    def __init__(self, tokenizer, label_to_id: dict[str, int], max_len: int = 128):
        self.tokenizer = tokenizer
        self.label_to_id = label_to_id
        self.max_len = max_len
        self.cls_id = tokenizer.bos_token_id
        self.sep_id = tokenizer.eos_token_id
        self.pad_id = tokenizer.pad_token_id
        self._cache: dict[str, list[int]] = {}

    def _encode_token(self, token: str) -> list[int]:
        ids = self._cache.get(token)
        if ids is None:
            ids = self.tokenizer.encode(token, add_special_tokens=False)
            self._cache[token] = ids
        return ids

    def encode_sample(self, tokens: list[str], labels: list[str] | None) -> dict:
        budget = self.max_len - 2  # dành chỗ cho <s> và </s>
        input_ids = [self.cls_id]
        first_idx: list[int] = []
        tag_ids: list[int] = []
        detect_ids: list[int] = []
        running = 0
        truncated = False
        for token in tokens:
            sub = self._encode_token(token)
            if running + len(sub) > budget:
                if running == 0:
                    # token đơn lẻ dài hơn cả budget (không có trong dữ liệu thật, max 21):
                    # cắt lấy phần đầu để encoder vẫn có trạng thái, đếm là bị cắt
                    sub = sub[:budget]
                    truncated = True
                else:
                    truncated = True  # cắt ở biên token: bỏ nguyên token này và phần đuôi
                    break
            first_idx.append(1 + running)
            running += len(sub)
            input_ids.extend(sub)
        input_ids.append(self.sep_id)
        if labels is None:
            tag_ids = [IGNORE] * len(first_idx)
            detect_ids = [IGNORE] * len(first_idx)
        else:
            if len(labels) != len(tokens):
                raise ValueError(f"labels ({len(labels)}) và tokens ({len(tokens)}) lệch độ dài")
            for i in range(len(first_idx)):
                label = labels[i]
                if label == KEEP:
                    tag_ids.append(self.label_to_id[KEEP])
                    detect_ids.append(0)
                    continue
                detect_ids.append(1)  # nhãn detect = 1 khi gold tag khác KEEP (mục 4)
                tag_ids.append(self.label_to_id.get(label, IGNORE))  # ngoài vocab: bỏ khỏi loss tag
        return {
            "input_ids": input_ids,
            "first_idx": first_idx,
            "tag_ids": tag_ids,
            "detect_ids": detect_ids,
            "truncated": truncated,
        }

    def __call__(self, batch: list[dict]) -> dict:
        encoded = [self.encode_sample(rec["tokens"], rec.get("labels")) for rec in batch]
        seq_len = max(len(e["input_ids"]) for e in encoded)
        n_tokens = max(len(e["first_idx"]) for e in encoded)
        input_ids = torch.full((len(encoded), seq_len), self.pad_id, dtype=torch.long)
        attention = torch.zeros((len(encoded), seq_len), dtype=torch.long)
        first_idx = torch.zeros((len(encoded), n_tokens), dtype=torch.long)
        tag_ids = torch.full((len(encoded), n_tokens), IGNORE, dtype=torch.long)
        detect_ids = torch.full((len(encoded), n_tokens), IGNORE, dtype=torch.long)
        for i, e in enumerate(encoded):
            L = len(e["input_ids"])
            input_ids[i, :L] = torch.tensor(e["input_ids"])
            attention[i, :L] = 1
            T = len(e["first_idx"])
            first_idx[i, :T] = torch.tensor(e["first_idx"])
            tag_ids[i, :T] = torch.tensor(e["tag_ids"])
            detect_ids[i, :T] = torch.tensor(e["detect_ids"])
        return {
            "input_ids": input_ids,
            "attention_mask": attention,
            "first_idx": first_idx,
            "tag_ids": tag_ids,
            "detect_ids": detect_ids,
            "n_included": [len(e["first_idx"]) for e in encoded],
            "n_truncated": sum(1 for e in encoded if e["truncated"]),
            "sample_ids": [rec.get("sample_id", "") for rec in batch],
            "sources": [rec.get("source", "") for rec in batch],
        }


# ---------------------------------------------------------------- model
class GectorTwoHead(nn.Module):
    """PhoBERT + 2 đầu như GECToR gốc (mục 4): detect nhị phân và labeling, đọc hidden tại subword đầu."""

    def __init__(self, encoder, n_labels: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.detect = nn.Linear(hidden, 2)
        self.labeling = nn.Linear(hidden, n_labels)

    def token_states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, first_idx: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        idx = first_idx.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        return self.dropout(hidden.gather(1, idx))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, first_idx: torch.Tensor):
        states = self.token_states(input_ids, attention_mask, first_idx)
        return self.detect(states), self.labeling(states)


def head_loss(logits: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor | None:
    """CE một đầu; trả ``None`` khi batch không có vị trí hợp lệ (mục 4: bỏ qua đầu đó)."""
    valid = targets.ne(IGNORE)
    if not valid.any():
        return None
    return F.cross_entropy(logits[valid], targets[valid], weight=weight)


def two_head_loss(
    detect_logits: torch.Tensor,
    tag_logits: torch.Tensor,
    detect_ids: torch.Tensor,
    tag_ids: torch.Tensor,
    detect_weight: torch.Tensor | None = None,
    tag_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """``loss = CE_detect + CE_label``; ``None`` khi cả hai đầu đều không có vị trí hợp lệ."""
    loss_detect = head_loss(detect_logits, detect_ids, detect_weight)
    loss_tag = head_loss(tag_logits, tag_ids, tag_weight)
    parts = [p for p in (loss_detect, loss_tag) if p is not None]
    if not parts:
        return None, loss_detect, loss_tag
    return sum(parts), loss_detect, loss_tag


def set_encoder_frozen(model: GectorTwoHead, frozen: bool) -> None:
    for param in model.encoder.parameters():
        param.requires_grad = not frozen


def head_parameters(model: GectorTwoHead) -> list[nn.Parameter]:
    return [param for name, param in model.named_parameters() if name.startswith(("detect.", "labeling."))]


def build_optimizer(
    model: GectorTwoHead, cold: bool, cold_lr: float, lr_encoder: float, lr_head: float, weight_decay: float = 0.0
) -> torch.optim.Optimizer:
    """Cold phase chỉ tối ưu head với ``cold_lr``; sau khi mở, head lr rơi về ``lr_head`` (mục 6)."""
    groups: list[dict] = [{"params": head_parameters(model), "lr": cold_lr if cold else lr_head}]
    if not cold:
        groups.append({"params": list(model.encoder.parameters()), "lr": lr_encoder})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def warmup_linear(step: int, warmup: int, total: int) -> float:
    """Warmup tuyến tính rồi decay tuyến tính về 0; ``total <= 0`` → giữ 1.0 sau warmup."""
    if total <= 0:
        return (step + 1) / max(warmup, 1) if step < warmup else 1.0
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    return max(0.0, (total - step) / max(total - warmup, 1))


def encoder_probe(model: GectorTwoHead) -> torch.Tensor:
    """Vài hệ số của embedding để kiểm encoder KHÔNG đổi trong cold phase và ĐỔI sau khi mở."""
    weight = model.encoder.embeddings.word_embeddings.weight.detach()
    return torch.cat([weight[0, :16], weight[7, :16]]).clone()


# ---------------------------------------------------------------- checkpoint
def save_checkpoint(out_dir: Path, model: GectorTwoHead, labels: list[str], meta: dict, tokenizer=None) -> Path:
    """Checkpoint tự chứa: state dict + vocab nhãn + cấu hình/revision/seed để nạp lại (mục 6)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "encoder_config": model.encoder.config.to_dict(),
        "labels": labels,
        "meta": meta,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    path = out_dir / "model.pt"
    pending = out_dir / "model.pt.tmp"
    try:
        torch.save(payload, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(out_dir))
    return path


def load_checkpoint(path: Path, encoder_factory=None, dropout: float = 0.1) -> tuple[GectorTwoHead, list[str], dict]:
    # meta của checkpoint sinh trước 2026-12-02 có thể còn object TorchVersion trong
    # trường "torch" — lớp này chỉ bọc chuỗi phiên bản, vô hại, nên allowlist để nạp được
    from torch.torch_version import TorchVersion

    with torch.serialization.safe_globals([TorchVersion]):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    labels = payload["labels"]
    meta = payload["meta"]
    if encoder_factory is not None:
        encoder = encoder_factory(meta["model"], meta.get("revision"))
    elif "encoder_config" in payload:
        config = payload["encoder_config"].copy()
        encoder = AutoModel.from_config(AutoConfig.for_model(config.pop("model_type"), **config))
    else:
        encoder = AutoModel.from_pretrained(meta["model"], revision=meta.get("revision"))
    model = GectorTwoHead(encoder, len(labels), dropout=meta.get("dropout", dropout))
    model.load_state_dict(payload["model_state"])
    return model, labels, payload


# ---------------------------------------------------------------- suy luận (smoke)
def make_step_fn(model: GectorTwoHead, collator: GectorCollator, labels: list[str], device: torch.device):
    """Trả hàm ``step(tokens)`` cho suy luận: (p_detect, p_tag, nhãn argmax, số token trong vùng encoder)."""
    model.eval()

    @torch.no_grad()
    def step(tokens: list[str]):
        batch = collator([{"tokens": tokens, "labels": None}])
        detect_logits, tag_logits = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["first_idx"].to(device),
        )
        n = batch["n_included"][0]
        detect_p = detect_logits[0, :n].softmax(dim=-1)[:, 1]
        tag_p, tag_ids = tag_logits[0, :n].softmax(dim=-1).max(dim=-1)
        return (
            detect_p.tolist(),
            tag_p.tolist(),
            [labels[i] for i in tag_ids.tolist()],
            n,
        )

    return step


def predict_sentence(
    step_fn,
    tokens: list[str],
    tau_detect: float = 0.5,
    tau_tag: float = 0.5,
    max_rounds: int = MAX_ROUNDS,
) -> dict:
    """Greedy iterative refinement dạng compact của mục 7 — chỉ để smoke test đường chạy.

    Đuôi ngoài vùng encoder giữ nguyên trong vòng đó (mục 4). Vòng lặp trạng thái
    → trả trạng thái **trước** phép sửa gây lặp; câu không có tag đủ ngưỡng →
    trả nguyên câu gốc. Bản đầy đủ (cờ phát hiện theo offset, DELETE ngưỡng
    riêng, xuất candidates) nằm ở ``gector_generator.py`` — bước 4.
    """
    state = list(tokens)
    seen = {tuple(state)}
    detect_first: list[float] | None = None
    rounds_applied = 0
    loop = False
    for r in range(max_rounds):
        detect_p, tag_p, tag_names, n_included = step_fn(state)
        if r == 0:
            detect_first = detect_p
        pred = [KEEP] * len(state)
        for i in range(min(n_included, len(state))):
            if detect_p[i] >= tau_detect and tag_p[i] >= tau_tag and tag_names[i] != KEEP:
                pred[i] = tag_names[i]
        if all(label == KEEP for label in pred):
            break
        new_state = apply_labels(state, pred)
        if tuple(new_state) in seen:
            loop = True  # sửa đưa câu về trạng thái đã gặp → giữ trạng thái hiện tại
            break
        seen.add(tuple(new_state))
        state = new_state
        rounds_applied += 1
    return {
        "tokens": state,
        "rounds": rounds_applied,
        "loop": loop,
        "detect_first": detect_first or [],
    }


@torch.no_grad()
def eval_loss(model: GectorTwoHead, collator: GectorCollator, samples: list[dict], device: torch.device, batch_size: int, limit: int = 0) -> dict:
    """Loss dev theo vòng trên các mẫu của câu đã lọc; trả kèm số câu bị cắt."""
    model.eval()
    rows = samples[:limit] if limit else samples
    sum_detect = sum_tag = 0.0
    detect_tokens = tag_tokens = 0
    n_truncated = 0
    for i in range(0, len(rows), batch_size):
        batch = collator(rows[i : i + batch_size])
        n_truncated += batch["n_truncated"]
        detect_logits, tag_logits = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["first_idx"].to(device),
        )
        detect_ids, tag_ids = batch["detect_ids"], batch["tag_ids"]
        detect_tokens += detect_ids.ne(IGNORE).sum().item()
        tag_tokens += tag_ids.ne(IGNORE).sum().item()
        sum_detect += F.cross_entropy(
            detect_logits.transpose(1, 2), detect_ids.to(device), ignore_index=IGNORE, reduction="sum",
        ).item()
        sum_tag += F.cross_entropy(
            tag_logits.transpose(1, 2), tag_ids.to(device), ignore_index=IGNORE, reduction="sum",
        ).item()
    return {
        "detect": sum_detect / max(detect_tokens, 1),
        "tag": sum_tag / max(tag_tokens, 1),
        "n_batches": -(-len(rows) // batch_size),
        "n_samples": len(rows),
        "n_truncated": n_truncated,
    }


def evaluate_dev_edits(step_fn, records: list[dict], punct_mode: str, tau_detect: float, tau_tag: float) -> dict:
    """Decode from original dev sentences and aggregate per-source counts."""
    by_source: dict[str, Counter] = {}
    for record in records:
        source_name = record["source"]
        counts = by_source.setdefault(source_name, Counter())
        tokens = tokenize(record["text"], punct_mode)
        target = tokenize(record["target"], punct_mode)
        result = predict_sentence(step_fn, tokens, tau_detect, tau_tag)
        predicted = result["tokens"]
        if source_name == "vsec":
            slots = vsec_slots(record, punct_mode)
            tp, fp, fn = score_vsec_edits(tokens, predicted, slots)
            changed_positions = {i for start, end, _ in slots for i in range(start, end)}
        else:
            gold_edits = token_edits(tokens, target)
            edits = token_edits(tokens, predicted)
            tp, fp, fn = len(edits & gold_edits), len(edits - gold_edits), len(gold_edits - edits)
            changed_positions = {
                i for start, end, _ in gold_edits
                for i in (range(start, end) if end > start else [max(start - 1, 0)])
            }
        detected = {i for i, probability in enumerate(result["detect_first"]) if probability >= tau_detect}
        counts.update(
            sentences=1, changed=int(predicted != tokens), exact=int(predicted == target),
            tp=tp, fp=fp, fn=fn,
            detect_tp=len(detected & changed_positions),
            detect_fp=len(detected - changed_positions),
            detect_fn=len(changed_positions - detected),
        )

    return {
        source: {
            "n_sentences": counts["sentences"], "n_changed": counts["changed"], "n_exact": counts["exact"],
            "edit": prf(counts["tp"], counts["fp"], counts["fn"]),
            "detect": prf(counts["detect_tp"], counts["detect_fp"], counts["detect_fn"]),
        }
        for source, counts in by_source.items()
    }


# ---------------------------------------------------------------- train
def _move(batch: dict, device: torch.device) -> dict:
    return {key: batch[key].to(device) if isinstance(batch[key], torch.Tensor) else batch[key] for key in batch}


def train_loop(
    args, model: GectorTwoHead, collator: GectorCollator, train_samples: list[dict],
    device: torch.device, on_epoch_end=None,
) -> dict:
    """Cold phase (đóng băng encoder) rồi mở encoder; trả log smoke kèm các phép kiểm."""
    use_amp = args.fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    scaling_enabled = scaler.is_enabled()
    if args.cold_steps < 1:
        raise SystemExit("--cold-steps phải ≥ 1: cold phase đóng băng encoder là bắt buộc của hợp đồng mục 6")
    if not train_samples:
        raise SystemExit("không có mẫu train nào sau khi lọc converged + cặp bị loại")
    set_encoder_frozen(model, True)
    optimizer = build_optimizer(
        model, cold=True, cold_lr=args.cold_lr, lr_encoder=args.lr_encoder, lr_head=args.lr_head,
        weight_decay=args.weight_decay,
    )
    scheduler = None
    rng = random.Random(args.seed)
    effective_batch = args.micro_batch * args.grad_accum
    steps_per_epoch = -(-len(train_samples) // effective_batch)
    possible_steps = args.epochs * steps_per_epoch
    total_schedule = args.max_steps or possible_steps
    if total_schedule > possible_steps:
        raise SystemExit(f"cần ít nhất {total_schedule} bước, --epochs hiện chỉ đủ cho {possible_steps}")
    open_total = total_schedule - args.cold_steps
    if open_total < 1:
        raise SystemExit(
            f"tổng số bước ({total_schedule}) phải ≥ cold_steps + 1 ({args.cold_steps + 1}) "
            "để train đi qua cả bước mở encoder"
        )
    warmup = min(args.warmup_steps, open_total - 1)

    probe_before = encoder_probe(model)
    checks = {
        "encoder_frozen_during_cold": None,
        "encoder_updated_after_open": None,
        "loss_finite": True,
    }
    detect_weight = torch.tensor([1.0, args.detect_error_weight], device=device)
    tag_weight = torch.ones(len(collator.label_to_id), device=device)
    tag_weight[collator.label_to_id[KEEP]] = args.tag_keep_weight

    step = 0
    skipped_updates = 0
    n_processed = 0
    n_truncated = 0
    last_losses: dict[str, float] = {}
    stopped_early = False
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_samples)))
        rng.shuffle(order)
        for start in range(0, len(order), effective_batch):
            group = order[start : start + effective_batch]
            n_micro_batches = -(-len(group) // args.micro_batch)
            valid_micro_batches = 0
            for offset in range(0, len(group), args.micro_batch):
                rows = [train_samples[j] for j in group[offset : offset + args.micro_batch]]
                batch = collator(rows)
                n_processed += len(rows)
                n_truncated += batch["n_truncated"]
                batch = _move(batch, device)
                with torch.amp.autocast(device.type, enabled=use_amp):
                    detect_logits, tag_logits = model(batch["input_ids"], batch["attention_mask"], batch["first_idx"])
                    total, loss_detect, loss_tag = two_head_loss(
                        detect_logits, tag_logits, batch["detect_ids"], batch["tag_ids"], detect_weight, tag_weight,
                    )
                if total is None:
                    continue
                if not torch.isfinite(total):
                    raise RuntimeError(f"loss không hữu hạn sau {step} lần cập nhật: {total.item()}")
                scaler.scale(total / n_micro_batches).backward()
                valid_micro_batches += 1
                current_losses = tuple(loss.detach() if loss is not None else None for loss in (total, loss_detect, loss_tag))
            if not valid_micro_batches:
                continue
            if valid_micro_batches < n_micro_batches:
                for param_group in optimizer.param_groups:
                    for param in param_group["params"]:
                        if param.grad is not None:
                            param.grad.mul_(n_micro_batches / valid_micro_batches)

            previous_scale = scaler.get_scale() if scaling_enabled else 1.0
            lr_used = optimizer.param_groups[0]["lr"]
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scaling_enabled and scaler.get_scale() < previous_scale:
                skipped_updates += 1
                continue

            step += 1
            last_losses = {
                name: value.item() if value is not None else -1.0
                for name, value in zip(("loss", "detect", "tag"), current_losses)
            }
            last_losses["lr"] = lr_used
            if scheduler is not None:
                scheduler.step()
            if step == args.cold_steps:
                # mở encoder — bắt buộc smoke test đi qua bước này (mục 6)
                if torch.equal(encoder_probe(model), probe_before):
                    checks["encoder_frozen_during_cold"] = True
                else:
                    raise RuntimeError("encoder đổi trọng số trong cold phase — flag freeze bị lỗi")
                set_encoder_frozen(model, False)
                optimizer = build_optimizer(
                    model, cold=False, cold_lr=args.cold_lr, lr_encoder=args.lr_encoder, lr_head=args.lr_head,
                    weight_decay=args.weight_decay,
                )
                scheduler = torch.optim.lr_scheduler.LambdaLR(
                    optimizer, lambda s: warmup_linear(s, warmup, open_total)
                )
                print(f"[PHASE] mở encoder tại bước {step}; lr head {args.cold_lr} → {args.lr_head}, lr encoder {args.lr_encoder}")
            elif step > args.cold_steps and checks["encoder_updated_after_open"] is not True:
                checks["encoder_updated_after_open"] = not torch.equal(encoder_probe(model), probe_before)
            if step % args.log_every == 0:
                print(
                    f"[TRAIN] bước {step}/{total_schedule} loss={last_losses['loss']:.4f} "
                    f"detect={last_losses['detect']:.4f} tag={last_losses['tag']:.4f} lr={last_losses['lr']:.2e}"
                )
            if args.max_steps and step >= args.max_steps:
                break
        if on_epoch_end is not None and on_epoch_end(epoch, step):
            stopped_early = epoch < args.epochs
            break
        if args.max_steps and step >= args.max_steps:
            break
    if args.max_steps and step != args.max_steps:
        raise RuntimeError(f"hoàn tất {step}/{args.max_steps} lần cập nhật, AMP bỏ qua {skipped_updates} lần")
    if checks["encoder_updated_after_open"] is not True:
        raise RuntimeError("encoder chưa cập nhật sau pha mở")
    seconds = time.time() - t0
    return {
        "steps": step,
        "epochs_completed": epoch,
        "stopped_early": stopped_early,
        "seconds": seconds,
        "steps_per_sec": step / seconds if seconds > 0 else 0.0,
        "skipped_updates": skipped_updates,
        "n_processed_train": n_processed,
        "n_truncated_train": n_truncated,
        "losses": last_losses,
        "checks": checks,
        "use_amp": use_amp,
    }


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="Train GECToR-PhoBERT hai đầu (spelling)")
    parser.add_argument("--tags-dir", default="data/vi/generated/spelling_tags")
    parser.add_argument("--spelling-dir", default="data/vi/training/spelling_model")
    parser.add_argument("--out-dir", default="runs/vi/gector_smoke")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=PHOBERT_REVISION, help="revision pin của encoder, ghi vào manifest")
    parser.add_argument("--max-steps", type=int, default=100, help="0 = chạy hết --epochs")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--early-stopping-patience", type=int, default=0, help="0 = chạy đủ epoch, >0 = dừng khi dev không cải thiện")
    parser.add_argument("--cold-steps", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-encoder", type=float, default=2e-5)
    parser.add_argument("--lr-head", type=float, default=1e-4)
    parser.add_argument("--cold-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--detect-error-weight", type=float, default=1.0)
    parser.add_argument("--tag-keep-weight", type=float, default=1.0)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True, help="fp16 AMP (chỉ có hiệu lực trên CUDA)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dev-limit", type=int, default=0, help="0 = toàn bộ dev cho loss theo vòng")
    parser.add_argument("--predict-samples", type=int, default=32)
    parser.add_argument("--tau-detect", type=float, default=0.5, help="ngưỡng cố định cho smoke và dev")
    parser.add_argument("--tau-tag", type=float, default=0.5)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--no-count-guard", action="store_true", help="bỏ guard đếm mẫu hợp đồng (chạy thử dữ liệu khác)")
    args = parser.parse_args()
    if min(args.micro_batch, args.grad_accum, args.epochs, args.log_every, args.cold_steps) < 1:
        parser.error("micro-batch, grad-accum, epochs, log-every và cold-steps phải dương")
    if min(args.max_steps, args.warmup_steps, args.dev_limit, args.predict_samples, args.early_stopping_patience) < 0 or args.max_len < 3:
        parser.error("số bước và giới hạn dev phải không âm, max-len phải ≥ 3")
    if min(args.detect_error_weight, args.tag_keep_weight) <= 0:
        parser.error("class weights phải dương")

    tags_dir = Path(args.tags_dir)
    spelling_dir = Path(args.spelling_dir)
    out_dir = Path(args.out_dir)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else args.device if args.device != "auto" else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA không khả dụng. Chọn GPU accelerator rồi kiểm tra PyTorch có CUDA")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # --- dữ liệu
    labels, label_to_id = load_tag_vocab(tags_dir / "tag_vocab.json")
    train_samples = load_train_rounds(tags_dir, require_reference_export=not args.no_count_guard)
    dev_sentences, dev_sources = load_dev_rounds(tags_dir, spelling_dir)
    dev_rounds = [rec for group in dev_sentences.values() for rec in group]
    if not dev_rounds:
        raise SystemExit("dev sau lọc Wiki trùng đích không còn mẫu nào — kiểm lại dữ liệu")
    print(
        f"[DATA] train {len(train_samples):,} mẫu hội tụ | dev {len(dev_sentences):,} câu "
        f"({', '.join(f'{k} {v}' for k, v in sorted(dev_sources.items()))}) → {len(dev_rounds):,} mẫu theo vòng"
    )
    if not args.no_count_guard:
        if len(train_samples) != EXPECTED_TRAIN_SAMPLES:
            raise SystemExit(
                f"train có {len(train_samples)} mẫu, hợp đồng chốt {EXPECTED_TRAIN_SAMPLES} — "
                "kiểm lại bản xuất hoặc dùng --no-count-guard"
            )
        if len(dev_sentences) != EXPECTED_DEV_SENTENCES:
            raise SystemExit(
                f"dev còn {len(dev_sentences)} câu sau lọc, hợp đồng chốt {EXPECTED_DEV_SENTENCES} — "
                "kiểm lại bản xuất hoặc dùng --no-count-guard"
            )

    punct_mode = json.loads((tags_dir / "tag_vocab.json").read_text(encoding="utf-8"))["punct_mode"]
    dev_records = [
        row for row in _read_jsonl(spelling_dir / "dev.jsonl")
        if (row["para_id"], row.get("sent_idx", 0)) in dev_sentences
    ]
    for row in dev_records:
        key = (row["para_id"], row.get("sent_idx", 0))
        if dev_sentences[key][0]["tokens"] != tokenize(row["text"], punct_mode):
            raise SystemExit(f"bản tag và cặp dev gốc lệch nhau ở {key}")
    if len(dev_records) != len(dev_sentences):
        raise SystemExit("bản tag dev và cặp dev gốc có số câu khác nhau")
    if not args.max_steps and not {"vsec", "wiki_clean"} <= set(dev_sources):
        raise SystemExit("chọn checkpoint theo epoch cần VSEC dev và Wiki clean dev")

    # --- model
    revision = args.revision
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    encoder = AutoModel.from_pretrained(args.model, revision=revision)
    model = GectorTwoHead(encoder, len(labels), dropout=args.dropout).to(device)
    collator = GectorCollator(tokenizer, label_to_id, max_len=args.max_len)

    vocab_sha = _sha256(tags_dir / "tag_vocab.json")
    meta = {
        "model": args.model,
        "revision": revision,
        "dropout": args.dropout,
        "max_len": args.max_len,
        "seed": args.seed,
        "n_labels": len(labels),
        "hidden_size": encoder.config.hidden_size,
        "cold_steps": args.cold_steps,
        "lr_encoder": args.lr_encoder,
        "lr_head": args.lr_head,
        "cold_lr": args.cold_lr,
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
        "detect_error_weight": args.detect_error_weight,
        "tag_keep_weight": args.tag_keep_weight,
        "effective_batch": args.micro_batch * args.grad_accum,
        "tau_detect": args.tau_detect,
        "tau_tag": args.tau_tag,
        "punct_mode": punct_mode,
        "tag_vocab_sha256": vocab_sha,
        # str(...) bắt buộc: torch.__version__ từ torch 2.6 là object TorchVersion,
        # nhét thẳng vào payload sẽ làm torch.load(weights_only=True) từ chối khi nạp lại
        "torch": str(torch.__version__),
        "transformers": __import__("transformers").__version__,
    }
    probe_rows = dev_rounds[:min(args.micro_batch, 8)]
    probe_encoded = collator(probe_rows)
    ckpt_path = out_dir / "model.pt"
    dev_epochs: list[dict] = []
    best_key = None
    best_epoch = None
    stale_epochs = 0
    expected_logits = None

    @torch.no_grad()
    def probe_logits(net, encoded):
        net.eval()
        batch = _move(encoded, device)
        return tuple(logits.cpu() for logits in net(batch["input_ids"], batch["attention_mask"], batch["first_idx"]))

    def evaluate_epoch(epoch: int, step: int) -> bool:
        nonlocal best_key, best_epoch, expected_logits, stale_epochs
        step_fn = make_step_fn(model, collator, labels, device)
        by_source = evaluate_dev_edits(step_fn, dev_records, punct_mode, args.tau_detect, args.tau_tag)
        edit_f1 = by_source["vsec"]["edit"]["f1"]
        clean = by_source["wiki_clean"]
        key = (edit_f1, -clean["n_changed"])
        dev_epochs.append({"epoch": epoch, "step": step, "by_source": by_source})
        print(f"[DEV] epoch {epoch} VSEC edit-F1={edit_f1:.4f}, sửa Wiki sạch {clean['n_changed']}/{clean['n_sentences']}")
        if best_key is None or key > best_key:
            best_key, best_epoch = key, epoch
            stale_epochs = 0
            expected_logits = probe_logits(model, probe_encoded)
            save_checkpoint(out_dir, model, labels, {**meta, "best_epoch": epoch, "step": step}, tokenizer)
            print(f"[CKPT] giữ checkpoint của epoch {epoch} tại {ckpt_path}")
        elif step > args.cold_steps:
            stale_epochs += 1
        stop = args.early_stopping_patience > 0 and stale_epochs >= args.early_stopping_patience
        if stop and epoch < args.epochs:
            print(f"[DEV] early stopping tại epoch {epoch}; giữ epoch {best_epoch}")
        return stop

    log = train_loop(args, model, collator, train_samples, device, None if args.max_steps else evaluate_epoch)
    checks = log["checks"]
    if args.max_steps:
        expected_logits = probe_logits(model, probe_encoded)
        save_checkpoint(out_dir, model, labels, {**meta, "step": log["steps"]}, tokenizer)

    # Giải phóng bản train trên GPU trước khi dựng lại encoder từ checkpoint.
    del model, encoder
    reloaded, saved_labels, _ = load_checkpoint(ckpt_path)
    reloaded.to(device).eval()
    saved_tokenizer = AutoTokenizer.from_pretrained(out_dir, local_files_only=True)
    collator = GectorCollator(saved_tokenizer, {tag: i for i, tag in enumerate(saved_labels)}, max_len=args.max_len)
    reload_encoded = collator(probe_rows)
    if not all(torch.equal(probe_encoded[field], reload_encoded[field]) for field in ("input_ids", "attention_mask", "first_idx")):
        raise SystemExit("tokenizer nạp lại từ checkpoint cho token khác")
    reloaded_logits = probe_logits(reloaded, reload_encoded)
    diffs = [(expected - actual).abs().max().item() for expected, actual in zip(expected_logits, reloaded_logits)]
    reload_diff = max(diffs)
    checks["reload_logits_diff"] = reload_diff
    if not all(diff <= 1e-4 for diff in diffs):
        raise SystemExit(f"nạp lại checkpoint lệch logits {reload_diff:.2e} — checkpoint không tái lập được")
    print(f"[CKPT] lưu {ckpt_path} → nạp lại OK, lệch logits tối đa {reload_diff:.2e}")

    dev_stats = eval_loss(reloaded, collator, dev_rounds, device, args.micro_batch, limit=args.dev_limit)
    print(f"[DEV] loss detect={dev_stats['detect']:.4f} tag={dev_stats['tag']:.4f} trên {dev_stats['n_samples']:,} mẫu vòng")

    # --- dự đoán một nhóm câu dev từ câu gốc (mục 6: chạy dự đoán trên một nhóm câu dev)
    step_fn = make_step_fn(reloaded, collator, labels, device)
    round0 = [group[0] for group in dev_sentences.values()]
    n_picks = min(args.predict_samples, len(round0))
    picks = [round0[i * (len(round0) - 1) // max(n_picks - 1, 1)] for i in range(n_picks)]
    n_edited = n_edited_clean = n_match = 0
    print(f"[PRED] dự đoán {len(picks)} câu dev (τ_d={args.tau_detect}, τ_t={args.tau_tag}):")
    for rec in picks:
        pred = predict_sentence(step_fn, rec["tokens"], args.tau_detect, args.tau_tag)
        edited = pred["tokens"] != rec["tokens"]
        n_edited += edited
        n_edited_clean += edited and rec["source"] == "wiki_clean"
        group = dev_sentences[(rec["para_id"], rec["sent_idx"])]
        gold = list(rec["tokens"])
        for r in group:
            gold = apply_labels(gold, r["labels"])
        n_match += pred["tokens"] == gold
        if edited or rec["source"] == "wiki_clean":
            print(
                f"  - [{rec['source']}] {rec['sample_id']}: vòng={pred['rounds']} lặp={pred['loop']}\n"
                f"      gốc    : {' '.join(rec['tokens'])}\n"
                f"      dự đoán: {' '.join(pred['tokens'])}\n"
                f"      gold   : {' '.join(gold)}"
            )
    print(
        f"[PRED] đã sửa {n_edited}/{len(picks)} câu; sửa oan câu sạch {n_edited_clean}/"
        f"{sum(1 for r in picks if r['source'] == 'wiki_clean')}; khớp gold {n_match}/{len(picks)}"
    )

    # --- manifest theo I.3
    peak_vram = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    trunc_train_pct = 100 * log["n_truncated_train"] / max(log["n_processed_train"], 1)
    manifest = {
        "run": "gector_phobert_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": vars(args),
        "resolved_revision": revision,
        "tokenizer": type(tokenizer).__name__,
        "data": {
            "n_train_samples": len(train_samples),
            "n_dev_sentences": len(dev_sentences),
            "dev_by_source": dev_sources,
            "n_dev_round_samples": len(dev_rounds),
            "tag_vocab_sha256": vocab_sha,
            "n_processed_train": log["n_processed_train"],
            "truncated_train": log["n_truncated_train"],
            "truncated_train_pct": round(trunc_train_pct, 3),
            "truncated_dev": dev_stats["n_truncated"],
        },
        "train": {
            "steps": log["steps"],
            "epochs_completed": log["epochs_completed"],
            "stopped_early": log["stopped_early"],
            "skipped_updates": log["skipped_updates"],
            "seconds": round(log["seconds"], 1),
            "steps_per_sec": round(log["steps_per_sec"], 3),
            "micro_batch": args.micro_batch,
            "grad_accum": args.grad_accum,
            "effective_batch": args.micro_batch * args.grad_accum,
            "use_amp": log["use_amp"],
            "peak_vram_gb": round(peak_vram, 2),
            "final_losses": log["losses"],
        },
        "dev_loss": {k: round(v, 4) if isinstance(v, float) else v for k, v in dev_stats.items()},
        "dev_epochs": dev_epochs,
        "smoke_checks": checks,
        "checkpoint": {
            "path": str(ckpt_path),
            "sha256": _sha256(ckpt_path),
            "n_labels": len(labels),
            "best_epoch": best_epoch,
        },
        "prediction_smoke": {
            "n_sentences": len(picks),
            "n_edited": n_edited,
            "n_edited_clean": n_edited_clean,
            "n_match_gold": n_match,
            "tau_detect": args.tau_detect,
            "tau_tag": args.tau_tag,
        },
    }
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(
        f"[DONE] {log['steps']} bước trong {log['seconds']:.0f}s ({log['steps_per_sec']:.2f} bước/s), "
        f"fp16={log['use_amp']}, VRAM đỉnh={peak_vram:.2f}GB, cắt train={trunc_train_pct:.2f}% → {manifest_path}"
    )


if __name__ == "__main__":
    main()
