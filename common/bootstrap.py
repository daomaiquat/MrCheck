from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

Counts = Tuple[int, int, int]


def f_beta(tp: int, fp: int, fn: int, beta: float = 0.5) -> float:
    p = tp / (tp + fp) if fp else 1.0
    r = tp / (tp + fn) if fn else 1.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r) if p + r else 0.0


def _percentile(sorted_vals: List[float], q: float) -> float:
    k = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[k]


def paired_bootstrap(a: Sequence[Counts], b: Sequence[Counts], clusters: Sequence[str],
                     n_resamples: int = 1000, seed: int = 13, beta: float = 0.5) -> Dict[str, float]:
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
