"""Independent numeric parity check against upstream fasttext-wheel."""
from pathlib import Path
import fasttext
import numpy as np
from common.manifest import write_json
from vi.evaluation.fasttext_mmap import FastTextMmap


def main():
    root = Path("artifacts/fasttext_parity")
    root.mkdir(parents=True, exist_ok=True)
    corpus = root / "corpus.txt"
    corpus.write_text("ngôn ngữ tiếng Việt Hà Nội học tập ngày mai\n" * 100, encoding="utf-8")
    reference = fasttext.train_unsupervised(str(corpus), model="cbow", dim=12, minn=2,
        maxn=5, bucket=1000, minCount=1, epoch=2, thread=1, verbose=0)
    path = root / "tiny.bin"
    reference.save_model(str(path))
    reader = FastTextMmap(path)
    words = ["học", "tiếng", "Việt", "ngày", "họcc", "thửnghiệm", "chưatừngcó", "abc", "🙂", "</s>"]
    errors = {word: float(np.max(np.abs(reference.get_word_vector(word) - reader.get_word_vector(word))))
              for word in words}
    reader.close()
    if max(errors.values()) > 1e-6:
        raise AssertionError(errors)
    write_json("runs/vi/week1_fasttext_parity/report.json", {
        "model": "tiny_trained_reference_only", "reference": "fasttext-wheel==0.9.2",
        "max_abs_errors": errors, "passed": True})
    print("FastText mmap parity passed (10 IV/OOV/Unicode tokens)")


if __name__ == "__main__":
    main()
