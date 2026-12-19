import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, recall_score
from threadpoolctl import threadpool_limits

from ..artifacts import TASKS
from ..dataset import fingerprint
from .splits import walk_forward
from .statistics import stratify

OPTIONS = {
    "lead": [
        {"alpha": 0.003, "rate": 0.003},
        {"alpha": 0.01, "rate": 0.001},
        {"alpha": 0.0003, "rate": 0.002},
    ],
    "intent": [{"alpha": 0.000006}, {"alpha": 0.00003}, {"alpha": 0.000003}],
}


def estimate(task, params, seed, n, epochs=None):
    from sklearn.linear_model import SGDClassifier
    from sklearn.neural_network import MLPClassifier

    if task == "lead":
        return MLPClassifier(
            hidden_layer_sizes=(32,),
            batch_size=min(256, n),
            alpha=params["alpha"],
            learning_rate_init=params["rate"],
            max_iter=epochs or 100,
            tol=0.0005,
            n_iter_no_change=4,
            random_state=seed,
        )
    if task == "intent":
        return SGDClassifier(
            loss="log_loss",
            alpha=params["alpha"],
            class_weight="balanced",
            max_iter=epochs or 45,
            tol=0.00005,
            random_state=seed,
        )
    raise ValueError("Unknown task")


def trial_signature(dataset, task, k, gap, seed):
    from .config import versions
    from .io import code_digest

    definition = {
        "v": code_digest(),
        "environment": versions(False),
        "dataset": dataset,
        "task": task,
        "k": k,
        "gap": gap,
        "seed": seed,
        "options": OPTIONS[task],
    }
    return hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()


def score_model(task, model, x, rows):
    y = np.array([r[task] for r in rows])
    pred = model.predict(x)
    critical = "Hot" if task == "lead" else "stop"
    macro = float(f1_score(y, pred, labels=TASKS[task], average="macro", zero_division=0))
    recall = float(recall_score(y == critical, pred == critical, zero_division=0))
    slices = stratify(rows, y, pred, TASKS[task])
    return {
        "macro_f1": macro,
        "priority_recall": recall,
        "slices": slices,
        "objective": 0.8 * macro + 0.2 * recall,
        "epochs": int(model.n_iter_),
    }


def tune(rows, task, seed, folds=3, gap=0, cache=None):
    from ..train import encode

    signature = trial_signature(fingerprint({"train": rows}), task, folds, gap, seed)
    space = OPTIONS[task]
    scores = [[] for _ in space]
    if cache:
        cache = Path(cache) / signature
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    reports = []
    with threadpool_limits(1):
        for fold in walk_forward(rows, folds, gap):
            fold.check(task, 3)
            train = encode(fold.train, task)
            labels = [r[task] for r in fold.train]
            val = encode(fold.validation, task)
            summary = {
                "fold": fold.number,
                "counts": fold.support(task),
                "contact_purge": fold.removed_contacts,
                "embargo_purge": fold.removed_gap,
                "experiments": [],
            }
            for i, params in enumerate(space):
                target = cache / f"fold-{fold.number}-trial-{i}.json" if cache else None
                if target and target.exists():
                    metric = json.loads(target.read_text())
                    if not 0 <= metric["objective"] <= 1:
                        raise ValueError("Invalid trial objective")
                else:
                    model = estimate(task, params, seed + fold.number, len(labels))
                    model.fit(train, labels)
                    metric = score_model(task, model, val, fold.validation)
                    if target:
                        from .io import write_json

                        write_json(target, metric)
                scores[i].append(metric["objective"])
                summary["experiments"].append({"params": params, **metric})
            reports.append(summary)
    objective = [float(np.mean(x) - 0.25 * np.std(x)) for x in scores]
    winner = int(np.argmax(objective))
    return {
        "selected": space[winner],
        "objectives": objective,
        "folds": reports,
        "study": signature,
    }
