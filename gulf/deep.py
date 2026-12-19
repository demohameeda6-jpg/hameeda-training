import argparse
import hashlib
import json
import math
import random
import tomllib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from .artifacts import softmax
from .dataset import check_parts, fingerprint, partition, read_reviewed
from .experiments.config import validate_config, versions
from .experiments.io import checksum, code_digest, write_json
from .experiments.statistics import evaluate_policy, ranking, select_threshold, shift, stratify
from .features import INTENTS, LEADS
from .neural.batches import Encoded, LengthBatches, accumulation_groups, collate
from .neural.checkpoints import atomic_save, checkpoint, restore
from .neural.metrics import detailed, evaluate, preflight, temperature
from .neural.network import QueryEncoder, losses
from .neural.spans import TAGS
from .neural.transfer import initialize


def schedule(step, total, warmup):
    warm = max(1, int(total * warmup))
    if step < warm:
        return (step + 1) / warm
    return 0.1 + 0.9 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))) / 2


def seed_all(n):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)


def verify_best(run, state):
    best = run / f"best-{state['best_epoch']}.safetensors"
    if (
        not state.get("best_sha256")
        or not best.is_file()
        or checksum(best) != state["best_sha256"]
    ):
        raise ValueError("Best checkpoint integrity check failed")
    return best


def run_training(
    cfg,
    parts,
    run,
    device,
    owner,
    resume=False,
    until=None,
    init_from=None,
    base_sha=None,
):
    validate_config(cfg)
    check_parts(parts, owner, ("lead", "intent"))
    c = cfg["training"]
    g = cfg["gates"]
    seed = c["seed"]
    preflight(parts, c["minimum_class"], c["minimum_entity"])
    device = torch.device(device)
    if device.type == "cpu":
        torch.set_num_threads(c["threads"])
    use_amp = device.type == "cuda" and c["bf16"]
    if use_amp and not torch.cuda.is_bf16_supported():
        raise ValueError("Disable bf16 on this accelerator")
    if bool(init_from) != bool(base_sha):
        raise ValueError("Supply both starting weights and starting digest")
    seed_all(seed)
    signature = hashlib.sha256(
        json.dumps(
            [
                "lexicon-encoder-v3",
                code_digest(),
                versions(True),
                str(device),
                base_sha,
                cfg,
                fingerprint(parts),
                owner,
                list(TAGS),
                list(LEADS),
                list(INTENTS),
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    run = Path(run)
    if resume and not (run / "last.safetensors").exists():
        raise ValueError("No checkpoint to resume")
    run.mkdir(parents=True, exist_ok=resume, mode=0o700)
    data = {k: Encoded(rows, cfg["network"]["max_length"]) for k, rows in parts.items()}

    def batches(key, epoch=0):
        sampler = None
        if key == "train":
            sampler = LengthBatches(data[key].lengths, c["batch"], seed + epoch)
        return DataLoader(
            data[key],
            batch_size=1 if sampler is not None else c["batch"],
            batch_sampler=sampler,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(seed + epoch),
            num_workers=c["workers"],
            multiprocessing_context="spawn" if c["workers"] else None,
            pin_memory=device.type == "cuda",
        )

    model = QueryEncoder(**cfg["network"]).to(device)
    if init_from and not resume:
        initialize(model, init_from, cfg, owner, base_sha, min(r["at"] for r in parts["train"]))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"]
    )
    scales = [value.to(device) for value in data["train"].class_weights()]
    total = c["epochs"] * math.ceil(len(batches("train")) / c["accumulate"])
    state = {
        "epoch": 0,
        "step": 0,
        "history": [],
        "best": -1.0,
        "best_epoch": 0,
        "signature": signature,
    }
    if resume:
        state = restore(run / "last.safetensors", model, optimizer, signature)
        verify_best(run, state)
    print(
        f"Device {device}, parameters {sum(p.numel() for p in model.parameters()):,}, rows { {k: len(v) for k, v in data.items()} }",
        flush=True,
    )
    for epoch in range(state["epoch"] + 1, c["epochs"] + 1):
        if state["epoch"] - state["best_epoch"] >= c["patience"]:
            break
        seed_all(seed + epoch)
        model.train()
        train = batches("train", epoch)
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        tokens = allocated = 0
        for group, denominators, n, active, capacity in accumulation_groups(
            train, c["accumulate"], scales
        ):
            tokens += active
            allocated += capacity
            for batch in group:
                b = tuple(t.to(device, non_blocking=device.type == "cuda") for t in batch)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    output = model(b[0])
                    loss = losses(
                        output, b, scales, c["loss_weights"], c["smoothing"], denominators
                    )
                if not torch.isfinite(loss):
                    raise ArithmeticError("Nonfinite loss")
                total_loss += float(loss.detach()) * n
                loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), c["max_grad_norm"], error_if_nonfinite=True
            )
            lr = c["lr"] * schedule(state["step"], total, c["warmup"])
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            state["step"] += 1
        scores, dev_spans, _ = evaluate(model, batches("validation"), device)
        scores["all_spans"] = dev_spans["exact_query_match"]
        composite = sum(scores.values()) / 4
        state["epoch"] = epoch
        row = {
            "epoch": epoch,
            "train_loss": round(total_loss / len(data["train"]), 6),
            "token_utilization": round(tokens / allocated, 6),
            "optimizer_steps": state["step"],
            "last_lr": lr,
            "validation": scores,
        }
        state["history"].append(row)
        print(json.dumps(row), flush=True)
        if composite > state["best"] + c["min_delta"]:
            state.update(best=composite, best_epoch=epoch)
            atomic_save(
                run / f"best-{epoch}.safetensors",
                model.state_dict(),
                {"signature": signature, "epoch": epoch},
            )
            state["best_sha256"] = checksum(run / f"best-{epoch}.safetensors")
        checkpoint(run, model, optimizer, state)
        for old in run.glob("best-*.safetensors"):
            if old.name != f"best-{state['best_epoch']}.safetensors":
                old.unlink()
        if until and epoch >= until and epoch < c["epochs"]:
            return None
    best = verify_best(run, state)
    model.load_state_dict(load_file(best))
    _, _, val = evaluate(model, batches("validation"), device)
    temps = {k: temperature(*v) for k, v in val.items()}
    _, spans, test = evaluate(model, batches("test"), device)
    metrics = {"entities": spans}
    for task, labels in (("intent", INTENTS), ("lead", LEADS)):
        z, y = test[task]
        metrics[task] = detailed(y, z, labels, temps[task], parts["test"], seed, c["bootstrap"])
        priority = "Hot" if task == "lead" else "stop"
        probabilities = softmax(z / temps[task])
        dev_logits, dev_truth = val[task]
        dev_prob = softmax(dev_logits / temps[task])[:, labels.index(priority)]
        rule = select_threshold(np.array(labels)[dev_truth], dev_prob, priority, 0.80, 10)
        metrics[task]["operating_point"] = {
            "label": priority,
            "target_precision": 0.80,
            "validation": asdict(rule),
            "test": evaluate_policy(
                np.array(labels)[y], probabilities[:, labels.index(priority)], priority, rule
            ),
        }
        metrics[task]["ranking"] = ranking(
            np.array(labels)[y], probabilities[:, labels.index(priority)], priority
        )
        metrics[task]["subgroups"] = stratify(
            parts["test"],
            np.array(labels)[y],
            np.array(labels)[probabilities.argmax(1)],
            labels,
        )
    observed = {
        "intent_f1": metrics["intent"]["macro_f1"],
        "lead_f1": metrics["lead"]["macro_f1"],
        "entity_f1": spans["micro"]["f1"],
        "hot_recall": metrics["lead"]["per_class"]["Hot"]["recall"],
        "opt_out_recall": metrics["intent"]["per_class"]["stop"]["recall"],
    }
    observed["exact_slots"] = spans["exact_query_match"]
    failures = [k for k, v in observed.items() if not math.isfinite(v) or v < g[k]]
    info = {
        "schema": 3,
        "base_sha256": base_sha,
        "data_sha256": fingerprint(parts),
        "signature": signature,
        "owner": owner,
        "source": "human",
        "last_seen": max(r["at"] for r in parts["test"]),
        "cfg": cfg,
        "labels": {"intent": INTENTS, "lead": LEADS, "entities": TAGS},
        "temperature": temps,
        "best_epoch": state["best_epoch"],
        "quality_passed": not failures,
    }
    if not failures:
        atomic_save(run / "candidate.safetensors", model.state_dict(), info)
    report = {
        **info,
        "code": code_digest(),
        "shift": {key: shift(parts, key) for key in ("channel", "lead", "intent")},
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__},
        "counts": {k: len(v) for k, v in parts.items()},
        "history": state["history"],
        "metrics": metrics,
        "observed": observed,
        "failed_gates": failures,
        "checkpoint_sha256": checksum(best),
    }
    if not failures:
        report["candidate_sha256"] = checksum(run / "candidate.safetensors")
    write_json(run / "report.json", report)
    print("Held-out scores", observed, "failed gates", failures, flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reviewed", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/cpu.toml"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--owner", type=int, required=True)
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--until", type=int)
    p.add_argument("--init-from", type=Path)
    p.add_argument("--base-sha256")
    args = p.parse_args()
    cfg = tomllib.loads(args.config.read_text())
    rows = read_reviewed(args.reviewed, args.owner)
    report = run_training(
        cfg,
        partition(rows),
        args.run,
        args.device,
        args.owner,
        args.resume,
        args.until,
        args.init_from,
        args.base_sha256,
    )
    if report and report["failed_gates"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
