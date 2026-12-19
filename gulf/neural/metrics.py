from collections import Counter

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score

from ..artifacts import softmax
from ..features import INTENTS, LEADS
from ..language import ARABIC
from ..train import metric
from .spans import ENTITIES, entity_metrics


def preflight(parts, minimum, entity_min):
    for name, rows in parts.items():
        for key, labels in [("intent", INTENTS), ("lead", LEADS)]:
            counts = Counter(r[key] for r in rows)
            missing = [k for k in labels if counts[k] < minimum]
            if missing:
                raise ValueError(
                    f"{name} needs at least {minimum} rows per {key}. Low support: {missing}"
                )
        counts = Counter(s["type"] for row in rows for s in row.get("spans", []))
        missing = [k for k in ENTITIES if counts[k] < entity_min]
        if missing:
            raise ValueError(
                f"{name} needs {entity_min} annotated spans per type. Low support: {missing}"
            )


def temperature(z, y):
    def nll(t):
        p = softmax(z / t)
        return -np.log(p[np.arange(len(y)), y].clip(1.0e-12)).mean()

    return float(minimize_scalar(nll, bounds=(0.35, 5.0), method="bounded").x)


def grouped_interval(y, pred, groups, classes, seed, repeats):
    unique, ix = np.unique(groups, return_inverse=True)
    mat = np.zeros((len(unique), classes, classes), dtype=np.int32)
    np.add.at(mat, (ix, y, pred), 1)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(repeats):
        sample = mat[rng.integers(len(unique), size=len(unique))].sum(axis=0)
        support = sample.sum(1)
        keep = support > 0
        vals.append((2 * sample.diagonal()[keep] / (support + sample.sum(0))[keep]).mean())
    return [round(float(x), 4) for x in np.quantile(vals, [0.025, 0.975])]


def detailed(y, z, labels, temp, rows, seed, repeats):
    p = softmax(z / temp)
    names = np.array(labels)
    report = metric(names[y], p, labels)
    pred = p.argmax(1)
    confidence = p.max(1)
    is_right = pred == y
    report["temperature"] = temp
    report["brier"] = float(np.square(p - np.eye(len(labels))[y]).sum(1).mean())
    report["grouped_macro_f1_interval"] = grouped_interval(
        y, pred, [r["group"] for r in rows], len(labels), seed, repeats
    )
    report["selective"] = {}
    for threshold in (0.5, 0.7, 0.9):
        select = confidence >= threshold
        report["selective"][str(threshold)] = {
            "coverage": round(float(select.mean()), 4),
            "accuracy": round(float(is_right[select].mean()), 4) if select.any() else None,
        }
    report["slices"] = {}
    for key in ("channel", "script"):
        groups = np.array(
            [
                r[key]
                if key == "channel"
                else ("Arabic" if ARABIC.search(r["turns"][-1]) else "Other")
                for r in rows
            ]
        )
        for g in sorted(set(groups)):
            select = groups == g
            report["slices"][str(g)] = {
                "rows": int(select.sum()),
                "accuracy": round(float(is_right[select].mean()), 4),
                "macro_f1_present": round(
                    float(
                        f1_score(
                            y[select],
                            pred[select],
                            average="macro",
                            labels=np.unique(y[select]),
                            zero_division=0,
                        )
                    ),
                    4,
                ),
            }
    return report


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    columns = [[], [], [], []]
    pred = []
    targets = []
    for batch in loader:
        x, tags, yi, yl = batch
        a, b, c = model(x.to(device))
        if not all(torch.isfinite(logits).all() for logits in (a, b, c)):
            raise ArithmeticError("Nonfinite evaluation logits")
        for column, v in zip(columns, (a, b, yi, yl), strict=True):
            column.append(v.cpu())
        pred.extend(c.argmax(-1).cpu().tolist())
        targets.extend(tags.tolist())
    a, b, yi, yl = [torch.cat(c).numpy() for c in columns]
    spans = entity_metrics(pred, targets)
    scores = {
        "intent": float(f1_score(yi, a.argmax(1), average="macro", zero_division=0)),
        "lead": float(f1_score(yl, b.argmax(1), average="macro", zero_division=0)),
        "entities": spans["micro"]["f1"],
    }
    return (
        scores,
        spans,
        {"lead": (b.astype(float), yl), "intent": (a.astype(float), yi)},
    )
