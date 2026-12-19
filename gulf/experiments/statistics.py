from collections import Counter
from dataclasses import dataclass
from math import log2

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def js_distance(left, right):
    a = Counter(left)
    b = Counter(right)
    if not a or not b:
        raise ValueError("Empty distribution")
    score = 0.0
    for k in set(a) | set(b):
        x = a[k] / a.total()
        y = b[k] / b.total()
        mean = (x + y) / 2
        if x:
            score += x * log2(x / mean) / 2
        if y:
            score += y * log2(y / mean) / 2
    return max(0.0, score) ** 0.5


def shift(parts, field):
    start = [r[field] for r in parts["train"]]
    return {
        name: round(js_distance(start, [r[field] for r in parts[name]]), 6)
        for name in ("validation", "test")
    }


def ranking(y, scores, label, fractions=(0.05, 0.1, 0.2)):
    actual = (np.asarray(y) == label).astype(int)
    n = actual.sum()
    if not n:
        return {"positives": 0}
    idx = np.argsort(-np.asarray(scores), kind="stable")
    result = {
        "positives": int(n),
        "average_precision": float(average_precision_score(actual, scores)),
    }
    for fraction in fractions:
        k = max(1, int(np.ceil(len(idx) * fraction)))
        found = int(actual[idx[:k]].sum())
        result[f"top_{int(fraction * 100)}pct"] = {
            "rows": k,
            "hits": found,
            "precision": round(found / k, 5),
            "recall": round(float(found / n), 5),
            "lift": round(float((found / k) / actual.mean()), 5),
        }
    return result


@dataclass(frozen=True)
class SelectiveRule:
    threshold: float
    coverage: float
    precision: float | None
    support: int


def select_threshold(y, probs, label, minimum_precision, min_count):
    if not 0 < minimum_precision <= 1 or min_count <= 0:
        raise ValueError("Precision target or support invalid")
    labels = np.asarray(y) == label
    if len(labels) != len(probs) or not len(labels):
        raise ValueError("Invalid probability alignment")
    order = np.argsort(-np.asarray(probs), kind="stable")
    sorted_scores = np.asarray(probs)[order]
    hits = np.cumsum(labels[order])
    size = np.arange(1, len(order) + 1)
    ties = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    acceptable = (hits / size >= minimum_precision) & (size >= min_count) & ties
    if not acceptable.any():
        return SelectiveRule(1.000001, 0.0, None, 0)
    best = np.flatnonzero(acceptable)[-1]
    return SelectiveRule(
        float(sorted_scores[best]),
        float(size[best] / len(order)),
        float(hits[best] / size[best]),
        int(size[best]),
    )


def evaluate_policy(y, probs, label, rule):
    mask = np.asarray(probs) >= rule.threshold
    positives = np.asarray(y) == label
    found = int((mask & positives).sum())
    return {
        "coverage": float(mask.mean()),
        "n": int(mask.sum()),
        "true_positive": found,
        "precision": float(found / mask.sum()) if mask.any() else None,
        "recall": float(found / positives.sum()) if positives.any() else None,
    }


def stratify(rows, correct, pred, labels, min_count=20):
    y = np.asarray(correct)
    p = np.asarray(pred)
    output = {}
    for field in ["channel", "depth"]:
        keys = np.array(
            [
                r["channel"]
                if field == "channel"
                else ("single" if len(r["turns"]) == 1 else "multi")
                for r in rows
            ]
        )
        for key in sorted(set(keys)):
            mask = keys == key
            support = int(mask.sum())
            if support < min_count:
                continue
            evaluated = [k for k in labels if np.any(y[mask] == k)]
            val = f1_score(y[mask], p[mask], labels=evaluated, average="macro", zero_division=0)
            output[f"{field}/{key}"] = {
                "rows": support,
                "observed_classes": len(evaluated),
                "macro_f1": float(val),
            }
    return output
