# -*- coding: utf-8 -*-
"""
common/evaluation.py — Thống kê dùng chung (plan I.8)

paired_bootstrap: so hai hệ thống trên CÙNG tập câu bằng bootstrap theo cụm.
  - Lấy mẫu lại theo BÀI (cụm), không theo câu: các câu trong một bài phụ thuộc nhau
    (cùng người viết), lấy mẫu theo câu sẽ làm khoảng tin cậy hẹp giả tạo.
  - Mỗi lần lấy mẫu: tính F0.5 của A, B và hiệu B − A từ tổng TP/FP/FN.
  - Báo khoảng tin cậy 95% (phân vị 2.5–97.5) và tỷ lệ lần B không hơn A (p một phía).
  - Plan I.8: không kết luận khác biệt khi khoảng tin cậy của hiệu chứa 0.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

Counts = Tuple[int, int, int]


def f_beta(tp: int, fp: int, fn: int, beta: float = 0.5) -> float:
    """Quy ước như ERRANT: không dự đoán -> P = 1; không có lỗi -> R = 1."""
    p = tp / (tp + fp) if fp else 1.0
    r = tp / (tp + fn) if fn else 1.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r) if p + r else 0.0


def _percentile(sorted_vals: List[float], q: float) -> float:
    k = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[k]


def paired_bootstrap(a: Sequence[Counts], b: Sequence[Counts], clusters: Sequence[str],
                     n_resamples: int = 1000, seed: int = 13, beta: float = 0.5) -> Dict[str, float]:
    """a, b: (TP, FP, FN) từng câu của hệ thống A và B. clusters: id bài của từng câu."""
    if not (len(a) == len(b) == len(clusters)):
        raise ValueError("a, b, clusters phải cùng độ dài")
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        groups[c].append(i)
    # Gộp sẵn TP/FP/FN theo bài để mỗi lần lấy mẫu chỉ cộng theo bài
    keys = sorted(groups)
    agg_a = [tuple(sum(a[i][k] for i in groups[g]) for k in range(3)) for g in keys]
    agg_b = [tuple(sum(b[i][k] for i in groups[g]) for k in range(3)) for g in keys]

    rng = random.Random(seed)
    fa, fb, diff = [], [], []
    n = len(keys)
    for _ in range(n_resamples):
        ta = [0, 0, 0]
        tb = [0, 0, 0]
        for _ in range(n):
            g = rng.randrange(n)
            for k in range(3):
                ta[k] += agg_a[g][k]
                tb[k] += agg_b[g][k]
        x, y = f_beta(*ta, beta=beta), f_beta(*tb, beta=beta)
        fa.append(x)
        fb.append(y)
        diff.append(y - x)
    fa.sort()
    fb.sort()
    diff_sorted = sorted(diff)
    point_a = f_beta(*[sum(c[k] for c in a) for k in range(3)], beta=beta)
    point_b = f_beta(*[sum(c[k] for c in b) for k in range(3)], beta=beta)
    return {
        "A": round(point_a, 4), "A_lo": round(_percentile(fa, 0.025), 4), "A_hi": round(_percentile(fa, 0.975), 4),
        "B": round(point_b, 4), "B_lo": round(_percentile(fb, 0.025), 4), "B_hi": round(_percentile(fb, 0.975), 4),
        "diff": round(point_b - point_a, 4),
        "diff_lo": round(_percentile(diff_sorted, 0.025), 4), "diff_hi": round(_percentile(diff_sorted, 0.975), 4),
        "p_B_not_better": round(sum(d <= 0 for d in diff) / n_resamples, 4),
        "n_clusters": n, "n_resamples": n_resamples,
    }
