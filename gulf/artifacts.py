import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .features import INTENTS, LEADS, VERSION, features, width_for

DEFAULT = Path("runs") / "classical"
TASKS = {"lead": LEADS, "intent": INTENTS}


def softmax(z):
    x = np.exp(z - z.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read_file(path, limit):
    with open(path, "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Oversize model file")
    return data


def verified(path, expected, limit):
    data = read_file(path, limit)
    if digest(data) != expected:
        raise ValueError("Invalid model digest")
    return data


def check_release(root, sha, scope):
    if not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("Invalid model ID")
    path = Path(root) / sha
    meta = json.loads(verified(path / "manifest.json", sha, 2 * 1024 * 1024))
    if meta.get("schema") != VERSION or meta.get("owner") != scope:
        raise ValueError("Incompatible model schema or tenant")
    if not meta["passed"]:
        raise ValueError("Model quality gates failed")
    if scope and meta["source"] != "human":
        raise ValueError("Tenant models require human labels")
    if not meta["labels"] or any(
        k not in TASKS or list(TASKS[k]) != v for k, v in meta["labels"].items()
    ):
        raise ValueError("Incorrect output labels")
    return meta


class Model:
    def __init__(self, root, sha, scope):
        self.sha = sha
        self.meta = check_release(root, sha, scope)
        self.params = {}
        for task, labels in self.meta["labels"].items():
            t = self.meta["temperature"][task]
            if not 0.15 <= t <= 10:
                raise ValueError("Invalid temperature")
            shapes = (
                [(width_for(task), len(labels)), (len(labels),)]
                if task == "intent"
                else [(width_for(task), 32), (32,), (32, len(labels)), (len(labels),)]
            )
            self.params[task] = []
            for i, shape in enumerate(shapes):
                name = f"{task}-{i}.bin"
                size = int(np.prod(shape)) * 4
                data = verified(Path(root) / sha / name, self.meta["weights"][name], size)
                a = np.frombuffer(data, dtype="<f4").reshape(shape)
                if not np.isfinite(a).all() or np.abs(a).max() > 1000:
                    raise ValueError("Bad numerical weights")
                self.params[task].append(a)

    def predict(self, turns, task):
        v = features(turns, task)
        a, b, *layer = self.params[task]
        x = np.array(list(v.values()), dtype="f") @ a[list(v)] + b
        if layer:
            x = np.maximum(x, 0) @ layer[0] + layer[1]
        p = softmax(x / self.meta["temperature"][task])
        return {
            label: round(float(score), 6) for label, score in zip(TASKS[task], p, strict=True)
        }
