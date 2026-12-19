import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for key, value in sorted(tensors.items()):
        digest.update(json.dumps([key, str(value.dtype), tuple(value.shape)]).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def atomic_save(path, tensors, info):
    fd, name = tempfile.mkstemp(dir=path.parent)
    os.close(fd)
    try:
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in tensors.items()},
            name,
            metadata={"run": json.dumps(info, sort_keys=True)},
        )
        with open(name, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def checkpoint(run, model, optimizer, state):
    tensors = {"model." + k: v for k, v in model.state_dict().items()}
    opt = optimizer.state_dict()
    for index, data in opt["state"].items():
        for name, value in data.items():
            tensors[f"opt.{index}.{name}"] = (
                value if torch.is_tensor(value) else torch.tensor(value)
            )
    tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    metadata = {
        **state,
        "optimizer": opt["param_groups"],
        "tensors_sha256": tensor_digest(tensors),
    }
    atomic_save(run / "last.safetensors", tensors, metadata)


def restore(path, model, optimizer, signature):
    with safe_open(path, framework="pt", device="cpu") as f:
        state = json.loads(f.metadata()["run"])
    if signature != state["signature"]:
        raise ValueError("Checkpoint does not match the owner, configuration or dataset")
    tensors = load_file(path)
    if state.pop("tensors_sha256", None) != tensor_digest(tensors):
        raise ValueError("Latest checkpoint integrity check failed")
    model.load_state_dict({k[6:]: v for k, v in tensors.items() if k.startswith("model.")})
    moments = {}
    for key, value in tensors.items():
        if key.startswith("opt."):
            _, idx, name = key.split(".")
            moments.setdefault(int(idx), {})[name] = value
    optimizer.load_state_dict({"state": moments, "param_groups": state.pop("optimizer")})
    return state
