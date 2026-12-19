import math
from importlib.metadata import version
from pathlib import Path
from sys import version_info
from tomllib import loads

from .io import checksum, code_digest

NETWORK = {
    "dim": (int, 8, 2048),
    "heads": (int, 1, 64),
    "layers": (int, 1, 36),
    "max_length": (int, 8, 4096),
    "dropout": (float, 0, 0.95),
}
TRAINING = {
    "seed": (int, 0, 2**31 - 1),
    "epochs": (int, 1, 10000),
    "batch": (int, 1, 8192),
    "accumulate": (int, 1, 4096),
    "lr": (float, 1e-9, 1),
    "warmup": (float, 0, 0.99),
    "weight_decay": (float, 0, 1),
    "smoothing": (float, 0, 0.99),
    "max_grad_norm": (float, 1e-6, 1000),
    "workers": (int, 0, 64),
    "threads": (int, 1, 512),
    "minimum_class": (int, 1, 10**8),
    "minimum_entity": (int, 1, 10**8),
    "patience": (int, 1, 10**4),
    "min_delta": (float, 0, 1),
    "bootstrap": (int, 1, 10000),
}
GATES = {
    k: (float, 0, 1)
    for k in (
        "intent_f1",
        "lead_f1",
        "entity_f1",
        "hot_recall",
        "opt_out_recall",
        "exact_slots",
    )
}


def validate_config(config):
    if set(config) != {"training", "network", "gates"}:
        raise ValueError("Missing or unknown training section")
    for section, rules in [("network", NETWORK), ("training", TRAINING), ("gates", GATES)]:
        items = config[section]
        expected = set(rules)
        if section == "training":
            expected.update(["bf16", "loss_weights"])
        if not isinstance(items, dict) or set(items) != expected:
            raise ValueError(f"Missing or unexpected {section} key")
        for key, (kind, lo, hi) in rules.items():
            value = items[key]
            types = (int, float) if kind is float else (int,)
            if type(value) not in types or not lo <= value <= hi:
                raise ValueError(f"Invalid {section}.{key}")
    if config["network"]["dim"] % config["network"]["heads"]:
        raise ValueError("Dimension must be divisible by attention heads")
    train = config["training"]
    weights = train["loss_weights"]
    if type(train["bf16"]) is not bool:
        raise ValueError("Expected boolean bf16")
    if (
        not isinstance(weights, list)
        or len(weights) != 3
        or any(
            type(w) not in (int, float) or not 0 < w <= 100 or not math.isfinite(w)
            for w in weights
        )
    ):
        raise ValueError("Expected three positive loss weights")
    return config


def versions(deep):
    packages = ["scikit-learn", "numpy", "scipy", "threadpoolctl"]
    if deep:
        packages.extend(["torch", "safetensors"])
    return {"python": ".".join(map(str, version_info[:3])), **{k: version(k) for k in packages}}


def specification(
    path, task, *, device="cpu", config=None, folds=0, gap_hours=0, seed=74, precision=0.8
):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or not path.stat().st_size:
        raise ValueError("Expected nonempty reviewed file")
    if task not in ("lead", "intent", "both", "deep") or device not in ("cpu", "cuda", "mps"):
        raise ValueError("Unknown task or device")
    result = {
        "reviewed": str(path),
        "sha256": checksum(path),
        "task": task,
        "environment": versions(task == "deep"),
        "code": code_digest(),
    }
    if task == "deep":
        if folds or gap_hours or seed != 74 or precision != 0.8:
            raise ValueError("Configure neural training in TOML")
        settings = Path(config or "configs/cpu.toml")
        if settings.stat().st_size > 65536:
            raise ValueError("Unexpected settings file size")
        result["config"] = validate_config(loads(settings.read_text(encoding="utf-8")))
        result["device"] = device
    else:
        if device != "cpu" or config:
            raise ValueError("Only the neural trainer takes --config and --device")
        if (
            folds not in (0, *range(2, 11))
            or not 0 <= gap_hours <= 8760
            or (gap_hours and not folds)
        ):
            raise ValueError("Use 2 to 10 folds with an optional gap, or omit both")
        if not 0 < precision <= 1 or not 0 <= seed < 2**31:
            raise ValueError("Invalid precision goal or seed")
        result.update(folds=folds, gap_hours=gap_hours, seed=seed, precision=precision)
    return result
