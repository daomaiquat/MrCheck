from vi.data.gector_tags import KEEP, apply_labels, tokenize
from vi.evaluation.calibrate_gector import TokenScores
from vi.experiments.bmd1905_v2 import editing
from vi.experiments.bmd1905_v2.editing import START, WindowCollator, edit_rounds
from vi.experiments.bmd1905_v2 import evaluate
from vi.experiments.bmd1905_v2.evaluate import decode_windows
from vi.experiments.bmd1905_v2.prepare import prepare_windows
from vi.experiments.bmd1905_v2.protocol import score_bleu


class TinyTokenizer:
    bos_token_id, eos_token_id, pad_token_id = 0, 2, 1

    def encode(self, text, add_special_tokens=False):
        return [3] * len(text)


class TextTokenizer:
    def __call__(self, texts=None, *, text_target=None, **kwargs):
        return {"input_ids": text_target if texts is None else texts}

    def batch_decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens and clean_up_tokenization_spaces
        return ids


def test_prefix_and_long_rows_keep_every_edit():
    source = tokenize("tôi đi học")
    target = tokenize("Hôm nay tôi đi học sớm")
    rounds, _ = edit_rounds(source, target)
    collator = WindowCollator(TinyTokenizer(), {}, max_len=6)
    state = [START, *source]
    for labels in rounds:
        windows = list(collator.windows(state, labels))
        assert [token for window in windows for token in window["tokens"][1:]] == state[1:]
        assert [windows[0]["labels"][0], *(tag for window in windows for tag in window["labels"][1:])] == labels
        state = apply_labels(state, labels)
    assert state == [START, *target]


def test_fallback_reconstructs_when_normal_alignment_does_not_converge(monkeypatch):
    monkeypatch.setattr(editing, "refine", lambda *args: ([], False, 5))
    for text, gold in [("a b", "z b c d"), ("a b", "z y c d"), ("a b c", "z"), ("", "a b")]:
        rounds, fallback = edit_rounds(tokenize(text), tokenize(gold))
        assert fallback
        state = [START, *tokenize(text)]
        for labels in rounds:
            state = apply_labels(state, labels)
        assert state == [START, *tokenize(gold)]


def test_prepare_counts_identity_repeated_and_long_rows():
    from io import StringIO

    rows = [("a b c d e f g", "z a b c d e f g"), ("a", "a"), ("a", "a")]
    collator = WindowCollator(TinyTokenizer(), {}, max_len=6)
    stream = StringIO()
    counts, labels = prepare_windows(rows, TextTokenizer(), collator, stream)
    assert counts["rows"] == 3
    assert counts["multi_window_rounds"] > 0
    assert counts["windows"] == len(stream.getvalue().splitlines())
    assert labels[0] == KEEP and "APPEND_z" in labels


def test_sacrebleu_matches_notebook_strip_and_alignment():
    result = score_bleu(["  Hôm nay tôi đi học. "], ["Hôm nay tôi đi học."])
    assert abs(result["sacrebleu"] - 100) < 1e-6
    assert "tok:13a" in result["signature"]


def test_baseline_uses_original_total_decoder_length(monkeypatch):
    class Encoding(dict):
        def to(self, device):
            return self

    class PaddedTokenizer(TextTokenizer):
        def __call__(self, texts, **kwargs):
            assert kwargs["max_length"] == 512
            return Encoding(input_ids=texts)

    class Model:
        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, input_ids, *, max_length, num_beams, do_sample):
            assert (max_length, num_beams, do_sample) == (20, 1, False)
            return input_ids

    monkeypatch.setattr(evaluate.AutoModelForSeq2SeqLM, "from_pretrained", lambda *a, **kw: Model())
    predictions, settings = evaluate.baseline_predictions([("  sửa lỗi  ", "sửa lỗi")], PaddedTokenizer(), "cpu", 1)
    assert predictions == ["sửa lỗi"]
    assert settings["max_length"] == 20


def test_decode_combines_windows_and_applies_only_first_start_edit():
    class Tagger:
        def __init__(self):
            self.collator = WindowCollator(TinyTokenizer(), {}, max_len=6)
            self.scores = {}

        def prime(self, windows):
            keep = TokenScores(0.1, 0.9, (("DELETE", 0.1),))
            for window in windows:
                start = keep if "Hôm" in window else TokenScores(0.9, 0.1, (("APPEND_Hôm", 0.8),))
                tokens = [
                    TokenScores(0.9, 0.1, (("REPLACE_đi", 0.8),)) if token == "di" else keep
                    for token in window[1:]
                ]
                self.scores[window] = [start, *tokens]

    assert decode_windows(Tagger(), ["tôi di học"], 0.5, 5) == ["Hôm tôi đi học"]
