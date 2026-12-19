import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from ..features import INTENTS, LEADS
from .spans import TAGS


def initialize(model, path, cfg, owner, expected, first_at):
    if not owner:
        raise ValueError("Warm starts require reviewed training data")
    if not expected or len(expected) != 64:
        raise ValueError("A trusted starting digest is required")
    path = Path(path)
    if path.stat().st_size > 1024**3:
        raise ValueError("Starting weights exceed 1 GiB")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Incorrect starting digest")
    with safe_open(path, framework="pt", device="cpu") as f:
        metadata = json.loads(f.metadata()["run"])
    if metadata.get("owner") != owner or metadata.get("source") != "human":
        raise ValueError("Different account or label provenance")
    if not metadata.get("last_seen") or metadata["last_seen"] >= first_at:
        raise ValueError("Fine-tuning needs a strictly newer snapshot")
    if metadata.get("schema") != 3 or metadata.get("quality_passed") is not True:
        raise ValueError("Starting model did not clear its training gates")
    if metadata.get("labels") != {
        "intent": list(INTENTS),
        "lead": list(LEADS),
        "entities": list(TAGS),
    }:
        raise ValueError("Label mismatch")
    if metadata["cfg"]["network"] != cfg["network"]:
        raise ValueError("Use the same encoder architecture as the source run")
    weights = load_file(path)
    if any(not torch.isfinite(v).all() for v in weights.values()):
        raise ValueError("Invalid pretrained tensor")
    model.load_state_dict(weights, strict=True)
