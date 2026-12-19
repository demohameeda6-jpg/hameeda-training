import argparse
import fcntl
import os
import signal
import sys
import threading
from pathlib import Path

from .config import versions
from .io import checksum, code_digest, write_json
from .ledger import Ledger


def guard(ledger, claim, parent, done):
    while not done.wait(5):
        try:
            if os.getppid() != parent:
                raise RuntimeError("Supervisor stopped")
            ledger.lookup_claim(*claim.key, claim.attempt)
        except Exception:
            os.kill(os.getpid(), signal.SIGTERM)
            return


def neural(spec, owner, parts, run, attempt):
    from ..deep import run_training

    if run.exists() and not (run / "last.safetensors").is_file():
        run.rename(run.with_name(f"incomplete-before-{attempt}"))
    report = run_training(
        spec["config"],
        parts,
        run,
        spec["device"],
        owner,
        resume=(run / "last.safetensors").is_file(),
    )
    if report["failed_gates"]:
        return None
    if checksum(run / "candidate.safetensors") != report["candidate_sha256"]:
        raise ValueError("Candidate changed")
    return report["candidate_sha256"]


def execute(ledger, claim, work):
    from ..dataset import partition, read_reviewed
    from ..train import QualityError, train

    spec = claim.spec
    deep = spec["task"] == "deep"
    if spec["code"] != code_digest() or spec["environment"] != versions(deep):
        raise ValueError("Source or dependencies changed since submission")
    tasks = ("lead", "intent") if spec["task"] in ("both", "deep") else (spec["task"],)
    parts = partition(
        read_reviewed(spec["reviewed"], claim.owner, tasks, expected_sha=spec["sha256"])
    )
    ledger.lookup_claim(*claim.key, claim.attempt)
    if deep:
        result = neural(spec, claim.owner, parts, work / "deep", claim.attempt)
    else:
        try:
            result = train(
                parts,
                work / "classical",
                claim.owner,
                spec["seed"],
                tasks,
                spec["folds"],
                spec["gap_hours"],
                spec["precision"],
            )
        except QualityError:
            result = None
    if code_digest() != spec["code"]:
        raise ValueError("Source changed during training")
    ledger.lookup_claim(*claim.key, claim.attempt)
    write_json(work / f"result-{claim.attempt}.json", {"digest": result})
    return 0 if result else 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("owner", type=int)
    parser.add_argument("job")
    parser.add_argument("attempt", type=int)
    parser.add_argument("parent", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    ledger = Ledger(args.directory)
    claim = ledger.lookup_claim(args.owner, args.job, args.attempt)
    work = ledger.directory(claim)
    done = threading.Event()
    watch = threading.Thread(target=guard, args=(ledger, claim, args.parent, done), daemon=True)
    watch.start()
    try:
        with (work / "training.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ledger.lookup_claim(*claim.key, claim.attempt)
            return execute(ledger, claim, work)
    except Exception as exc:
        print(f"Job failed in {type(exc).__name__}", file=sys.stderr, flush=True)
        if type(exc) is ValueError and str(exc).startswith("Invalid reviewed record at line "):
            print(str(exc), file=sys.stderr, flush=True)
        return 1
    finally:
        done.set()
        watch.join(1)


if __name__ == "__main__":
    raise SystemExit(main())
