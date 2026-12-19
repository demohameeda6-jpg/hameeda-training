"""Final evaluation of frozen weights on new, reviewed conversations."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from .dataset import fingerprint, partition, read_reviewed
from .features import INTENTS, LEADS
from .language import norm
from .neural.batches import Encoded, collate
from .neural.metrics import detailed, evaluate, preflight
from .neural.network import QueryEncoder
from .neural.spans import TAGS


def disjoint(old, new):
    if not old or not new:
        raise ValueError("No evaluation data")
    groups = {r["group"] for r in old}
    phrases = {tuple(map(norm, r["turns"])) for r in old}
    if groups.intersection(r["group"] for r in new):
        raise ValueError("Previously observed contact in holdout")
    if any(tuple(map(norm, r["turns"])) in phrases for r in new):
        raise ValueError("Repeated context across evaluation sets")
    if min(r["at"] for r in new) <= max(r["at"] for r in old):
        raise ValueError("Holdout must follow all earlier examples")


def evaluate_frozen(folder, owner, path, expected, original=None):
    report = json.loads((folder / "report.json").read_text())
    weights = folder / "candidate.safetensors"
    with weights.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if sha != expected or sha != report["candidate_sha256"]:
        raise ValueError("Digest mismatch")
    with safe_open(weights, framework="pt", device="cpu") as f:
        metadata = json.loads(f.metadata()["run"])
    if (
        metadata["signature"] != report["signature"]
        or metadata.get("data_sha256") != report["data_sha256"]
        or metadata.get("schema") != 3
        or not metadata["quality_passed"]
    ):
        raise ValueError("Incompatible run metadata")
    if metadata["labels"] != {
        "lead": list(LEADS),
        "intent": list(INTENTS),
        "entities": list(TAGS),
    }:
        raise ValueError("Label mismatch")
    if metadata["owner"] != owner or owner <= 0:
        raise ValueError("Incompatible scope")
    new = sorted(read_reviewed(path, owner), key=lambda row: row["at"])
    if len({tuple(map(norm, r["turns"])) for r in new}) != len(new):
        raise ValueError("Remove repeated contexts within the external holdout")
    if not new:
        raise ValueError("Empty external holdout")
    if original is None:
        raise ValueError("Supply the original reviewed dataset to audit separation")
    old = list(read_reviewed(original, owner))
    if fingerprint(partition(old)) != report["data_sha256"]:
        raise ValueError("The original material does not match this training run")
    disjoint(old, new)
    cfg = metadata["cfg"]
    c = cfg["training"]
    torch.set_num_threads(c["threads"])
    preflight({"unseen": new}, c["minimum_class"], c["minimum_entity"])
    dataset = Encoded(new, cfg["network"]["max_length"])
    loader = DataLoader(dataset, batch_size=c["batch"], shuffle=False, collate_fn=collate)
    model = QueryEncoder(**cfg["network"])
    model.load_state_dict(load_file(weights))
    _, spans, raw = evaluate(model, loader, "cpu")
    result = {
        "rows": len(new),
        "sha256": sha,
        "data_sha256": fingerprint({"unseen": new}),
        "entities": spans,
    }
    for task, labels in (("lead", LEADS), ("intent", INTENTS)):
        z, y = raw[task]
        result[task] = detailed(
            y, z, labels, metadata["temperature"][task], new, c["seed"], c["bootstrap"]
        )
    return result, new, raw


def assess(folder, owner, path, expected, original=None):
    return evaluate_frozen(folder, owner, path, expected, original)[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--owner", type=int, required=True)
    p.add_argument("--reviewed", type=Path, required=True)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    o = p.parse_args()
    print(
        json.dumps(
            assess(o.run, o.owner, o.reviewed, o.sha256, o.original), indent=2, allow_nan=False
        )
    )
