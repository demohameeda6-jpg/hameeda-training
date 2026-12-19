"""Paired evaluation on a later snapshot shared by two frozen neural candidates."""

import argparse
import json
from pathlib import Path

import numpy as np

from .features import INTENTS, LEADS
from .holdout import evaluate_frozen


def summarize(cm, priority):
    support = cm.sum(1)
    denominator = support + cm.sum(0)
    f1 = np.divide(2 * cm.diagonal(), denominator, out=np.zeros(len(cm)), where=denominator > 0)
    recall = cm[priority, priority] / support[priority] if support[priority] else np.nan
    return np.array([f1[support > 0].mean(), recall])


def paired_delta(y, incumbent, challenger, groups, classes, priority, seed, draws):
    if not 100 <= draws <= 10000 or not 0 <= priority < classes:
        raise ValueError("Invalid paired evaluation configuration")
    arrays = [np.asarray(values) for values in (y, incumbent, challenger)]
    if any(
        a.shape != (len(groups),)
        or a.dtype.kind not in "iu"
        or (a < 0).any()
        or (a >= classes).any()
        for a in arrays
    ):
        raise ValueError("Unaligned samples or incorrect class index")
    if len(set(groups)) < 2 or len(set(y)) != classes:
        raise ValueError("All classes and at least two contact groups required")
    y, first, second = arrays
    contacts, membership = np.unique(groups, return_inverse=True)
    keys = [y * classes + pred for pred in (first, second)]

    def evaluate(weights):
        results = []
        for key in keys:
            cm = np.bincount(key, weights=weights, minlength=classes**2).reshape(
                classes, classes
            )
            results.append(summarize(cm, priority))
        return np.array(results)

    base = evaluate(None)
    rng = np.random.default_rng(seed)
    differences = np.zeros((draws, 2), dtype=np.float64)
    for i in range(draws):
        sample = rng.integers(len(contacts), size=len(contacts))
        counts = np.bincount(sample, minlength=len(contacts))
        scores = evaluate(counts[membership])
        differences[i] = scores[1] - scores[0]
    output = {"groups": len(contacts), "rows": len(y), "draws": draws}
    for index, name in enumerate(("macro_f1", "priority_recall")):
        values = differences[:, index]
        values = values[np.isfinite(values)]
        output[name] = {
            "incumbent": float(base[0, index]),
            "challenger": float(base[1, index]),
            "delta": float(base[1, index] - base[0, index]),
            "valid_draws": len(values),
            "paired_95pct_interval": np.quantile(values, [0.025, 0.975]).tolist()
            if len(values) >= 0.95 * draws
            else None,
        }
    return output


def compare(owner, path, incumbent, challenger, seed=74, draws=1000, tolerance=0.02):
    if not 0 <= tolerance < 1:
        raise ValueError("Invalid maximum tolerated regression")
    old, rows, first = evaluate_frozen(incumbent[0], owner, path, incumbent[1], incumbent[2])
    new, _, second = evaluate_frozen(challenger[0], owner, path, challenger[1], challenger[2])
    if old["data_sha256"] != new["data_sha256"]:
        raise ValueError("Holdout changed between evaluations")
    report = {
        "incumbent": old["sha256"],
        "challenger": new["sha256"],
        "holdout": old["data_sha256"],
        "rows": len(rows),
        "tolerance": tolerance,
        "seed": seed,
    }
    groups = [row["group"] for row in rows]
    flags = []
    for task, labels, priority in (("lead", LEADS, "Hot"), ("intent", INTENTS, "stop")):
        old_scores, truth = first[task]
        new_scores, other_truth = second[task]
        if not np.array_equal(truth, other_truth):
            raise ValueError("Different holdout labels")
        result = paired_delta(
            truth,
            old_scores.argmax(1),
            new_scores.argmax(1),
            groups,
            len(labels),
            labels.index(priority),
            seed,
            draws,
        )
        result["priority"] = priority
        for metric in ("macro_f1", "priority_recall"):
            interval = result[metric]["paired_95pct_interval"]
            if interval is None:
                flags.append(f"{task}.{metric}.insufficient_support")
            elif interval[0] < -tolerance:
                flags.append(f"{task}.{metric}.possible_regression")
        report[task] = result

    report["entities"] = {}
    for metric in ("micro_f1", "exact_query_match"):

        def value(row, metric=metric):
            data = row["entities"]
            return data["micro"]["f1"] if metric == "micro_f1" else data[metric]

        delta = value(new) - value(old)
        report["entities"][metric] = {
            "incumbent": value(old),
            "challenger": value(new),
            "delta": delta,
        }
        if delta < -tolerance:
            flags.append(f"entities.{metric}.regression")
    report["review_flags"] = flags
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", type=int, required=True)
    parser.add_argument("--reviewed", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=74)
    parser.add_argument("--tolerance", type=float, default=0.02)
    for tag in ("incumbent", "challenger"):
        parser.add_argument(
            "--" + tag, nargs=3, metavar=("RUN", "SHA256", "ORIGINAL"), required=True
        )
    args = parser.parse_args()

    def entry(values):
        folder, digest, source = values
        return Path(folder), digest, Path(source)

    report = compare(
        args.owner,
        args.reviewed,
        entry(args.incumbent),
        entry(args.challenger),
        args.seed,
        args.draws,
        args.tolerance,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["review_flags"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
