import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import vstack
from sklearn.metrics import classification_report, confusion_matrix, log_loss
from threadpoolctl import threadpool_limits

from .artifacts import DEFAULT, TASKS, Model, digest, softmax
from .dataset import check_parts, fingerprint, partition, read_reviewed
from .experiments.io import code_digest
from .experiments.search import OPTIONS, estimate, tune
from .experiments.statistics import evaluate_policy, ranking, select_threshold, shift, stratify
from .features import VERSION, matrix
from .language import ARABIC


class QualityError(ValueError):
    pass


def encode(rows, task):
    return vstack(
        [matrix(rows[i : i + 2500], task) for i in range(0, len(rows), 2500)],
        format="csr",
    )


def metric(y, p, labels):
    pred = np.array(labels)[np.argmax(p, axis=1)]
    report = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "per_class": {k: {m: round(float(x), 4) for m, x in report[k].items()} for k in labels},
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
        "log_loss": round(
            float(log_loss(y, p[:, np.argsort(labels)], labels=sorted(labels))), 4
        ),
    }


def logits(X, weights):
    a, b, *layer = weights
    h = X @ a + b
    return h if not layer else np.maximum(h, 0) @ layer[0] + layer[1]


def fit(splits, task, seed, parameters=None, precision_goal=0.80):
    labels = TASKS[task]
    index = {s: i for i, s in enumerate(labels)}
    y = {k: np.array([r[task] for r in rows]) for k, rows in splits.items()}
    for k, v in y.items():
        c = Counter(v)
        minimum = 15 if k == "train" else 5
        if any(c[label] < minimum for label in labels):
            raise ValueError(f"{k} needs >= {minimum} distinct rows per {task} class")
    print("Fitting", task, len(y["train"]), flush=True)
    train = encode(splits["train"], task)
    model = estimate(task, parameters or OPTIONS[task][0], seed, train.shape[0])
    model.fit(train, y["train"])
    if task == "intent":
        weights = [model.coef_.T, model.intercept_]
    else:
        weights = [
            model.coefs_[0],
            model.intercepts_[0],
            model.coefs_[1],
            model.intercepts_[1],
        ]
    del train
    weights = [w.astype("<f4") for w in weights]
    order = [list(model.classes_).index(k) for k in labels]
    weights[-2] = weights[-2][:, order]
    weights[-1] = weights[-1][order]
    val = logits(encode(splits["validation"], task), weights).astype(float)
    expected = np.array([index[k] for k in y["validation"]])

    def loss(t):
        return -np.log(softmax(val / t)[np.arange(len(val)), expected].clip(1e-12)).mean()

    t = float(minimize_scalar(loss, bounds=(0.45, 6), method="bounded").x)
    test = splits["test"]
    p = softmax(logits(encode(test, task), weights).astype(float) / t)
    report = metric(y["test"], p, labels)
    pred = np.array(labels)[p.argmax(axis=1)]
    slices = {}
    for key in ("channel", "script"):
        data = np.array(
            [
                r[key]
                if key == "channel"
                else ("Arabic" if ARABIC.search(r["turns"][-1]) else "Latin")
                for r in test
            ]
        )
        for value in sorted(set(data)):
            mask = data == value
            slices[str(value)] = {
                "rows": int(mask.sum()),
                "accuracy": round(float((y["test"][mask] == pred[mask]).mean()), 4),
            }
    priority = "Hot" if task == "lead" else "stop"
    idx = index[priority]
    rule = select_threshold(
        y["validation"], softmax(val / t)[:, idx], priority, precision_goal, 10
    )
    report["operating_point"] = {
        "label": priority,
        "target_precision": precision_goal,
        "validation": asdict(rule),
        "test": evaluate_policy(y["test"], p[:, idx], priority, rule),
    }
    report["ranking"] = ranking(y["test"], p[:, idx], priority)
    report["subgroups"] = stratify(test, y["test"], pred, labels)
    confidence = p.max(axis=1)
    correct = pred == y["test"]
    bins = []
    for i in range(10):
        select = np.minimum((confidence * 10).astype(int), 9) == i
        if select.any():
            bins.append(
                {
                    "bin": i,
                    "n": int(select.sum()),
                    "mean_score": round(float(confidence[select].mean()), 4),
                    "accuracy": round(float(correct[select].mean()), 4),
                }
            )
    ece = sum(b["n"] * abs(b["accuracy"] - b["mean_score"]) for b in bins) / len(test)
    report.update(slices=slices, epochs=int(model.n_iter_), calibration=bins, ece=round(ece, 4))
    print(task, report["macro_f1"], flush=True)
    return weights, t, report


def passes(metrics):
    gates = {"intent": (0.70, "stop", 0.75), "lead": (0.73, "Hot", 0.65)}
    return bool(metrics) and all(
        row["macro_f1"] >= gates[t][0]
        and row["per_class"][gates[t][1]]["recall"] >= gates[t][2]
        for t, row in metrics.items()
    )


def train(
    splits,
    root,
    owner,
    seed,
    tasks=("lead", "intent"),
    folds=0,
    gap_hours=0,
    precision_goal=0.8,
):
    import sklearn

    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - set(TASKS):
        raise ValueError("Unknown or repeated task")
    if not 0 <= seed < 2**31 or (gap_hours and not folds):
        raise ValueError("Invalid seed or gap without folds")
    check_parts(splits, owner, tasks)
    if not 0 < precision_goal <= 1:
        raise ValueError("Precision target must be between 0 and 1")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    meta = {
        "schema": VERSION,
        "search": {},
        "code": code_digest(),
        "shift": {key: shift(splits, key) for key in ("channel", *tasks)},
        "source": "human",
        "owner": owner,
        "labels": {k: TASKS[k] for k in tasks},
        "weights": {},
        "metrics": {},
        "temperature": {},
        "seed": seed,
        "split": "chronological, group purge",
        "rows": {k: len(v) for k, v in splits.items()},
        "data_sha256": fingerprint(splits),
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__},
    }
    with TemporaryDirectory(dir=root) as tmp, threadpool_limits(1):
        work = Path(tmp)
        for task in tasks:
            if folds:
                report = tune(
                    splits["train"], task, seed, folds, gap_hours, root / "trials" / str(owner)
                )
                meta["search"][task] = report
                params = report["selected"]
            else:
                params = OPTIONS[task][0]
            weights, t, metrics = fit(splits, task, seed, params, precision_goal)
            metrics["parameters"] = params
            meta["temperature"][task] = t
            meta["metrics"][task] = metrics
            for i, w in enumerate(weights):
                b = w.tobytes()
                name = f"{task}-{i}.bin"
                (work / name).write_bytes(b)
                meta["weights"][name] = digest(b)
        meta["passed"] = passes(meta["metrics"])
        meta["label_counts"] = {
            k: {task: dict(Counter(r[task] for r in rows)) for task in tasks}
            for k, rows in splits.items()
        }
        manifest = json.dumps(meta, sort_keys=True, indent=2).encode()
        sha = digest(manifest)
        (work / "manifest.json").write_bytes(manifest)
        if not (root / sha).exists():
            work.rename(root / sha)
        print("Candidate", sha, "passed", meta["passed"], flush=True)
        if not meta["passed"]:
            raise QualityError("Quality gates failed. Candidate retained for review only.")
        bundle = Model(root, sha, owner)
        for task in tasks:
            sample = splits["test"][0]
            if abs(sum(bundle.predict(sample["turns"], task).values()) - 1) > 0.0001:
                raise ValueError("Export validation failed")
        return sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--seed", type=int, default=74)
    p.add_argument("--reviewed", type=Path, required=True)
    p.add_argument("--owner", type=int, required=True)
    p.add_argument("--task", choices=["lead", "intent", "both"], default="both")
    p.add_argument("--folds", type=int, default=0)
    p.add_argument("--gap-hours", type=int, default=0)
    p.add_argument("--precision-goal", type=float, default=0.80)
    args = p.parse_args()
    tasks = ("lead", "intent") if args.task == "both" else (args.task,)
    splits = partition(read_reviewed(args.reviewed, args.owner, tasks))
    train(
        splits,
        args.root,
        args.owner,
        args.seed,
        tasks,
        args.folds,
        args.gap_hours,
        args.precision_goal,
    )


if __name__ == "__main__":
    main()
