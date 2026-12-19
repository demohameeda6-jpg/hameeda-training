import argparse
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

from .experiments.config import specification
from .experiments.ledger import Ledger


def stop_group(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        process.wait()


def supervise(ledger, claim, shutdown):
    work = ledger.directory(claim)
    command = [
        sys.executable,
        "-m",
        "gulf.experiments.execute",
        str(ledger.root),
        str(claim.owner),
        claim.id,
        str(claim.attempt),
        str(os.getpid()),
    ]
    environment = {
        name: value
        for name, value in os.environ.items()
        if name
        in {
            "HOME",
            "PATH",
            "LANG",
            "LC_ALL",
            "TMPDIR",
            "LD_LIBRARY_PATH",
            "CUDA_VISIBLE_DEVICES",
            "VIRTUAL_ENV",
        }
    }
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (work / f"attempt-{claim.attempt}.log").open("xb") as output:
        process = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parents[1],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while process.poll() is None:
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    if shutdown.is_set():
                        stop_group(process)
                        return "pending", None
                    if not ledger.heartbeat(claim):
                        return "cancelled", None
        finally:
            stop_group(process)
    if process.returncode == 2 and (work / f"result-{claim.attempt}.json").exists():
        return "rejected", None
    if process.returncode != 0:
        return ("pending" if process.returncode < 0 else "failed"), None
    result = json.loads((work / f"result-{claim.attempt}.json").read_text())
    return "succeeded", result["digest"]


def work_once(ledger, owner, shutdown):
    claim = ledger.claim(owner)
    if claim is None:
        return None
    try:
        status, digest = supervise(ledger, claim, shutdown)
        if status != "cancelled":
            ledger.finish(claim, status, digest)
    except Exception:
        ledger.finish(claim, "failed")
        raise
    return ledger.status(owner, claim.id)[0]


def worker(ledger, owner, once):
    shutdown = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: shutdown.set())
    while not shutdown.is_set():
        row = work_once(ledger, owner, shutdown)
        if row:
            print(json.dumps(row), flush=True)
        if once:
            return int(row is not None and row["status"] in ("failed", "rejected"))
        if row is None:
            shutdown.wait(5)
    return 0


def arguments():
    p = argparse.ArgumentParser(description="Single-host Hameeda training supervisor")
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--owner", type=int, required=True)
    commands = p.add_subparsers(dest="action", required=True)
    submit = commands.add_parser("submit")
    submit.add_argument("--reviewed", required=True, type=Path)
    submit.add_argument("--task", choices=["lead", "intent", "both", "deep"], required=True)
    submit.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    submit.add_argument("--config", type=Path)
    submit.add_argument("--folds", type=int, default=0)
    submit.add_argument("--gap-hours", type=int, default=0)
    submit.add_argument("--seed", type=int, default=74)
    submit.add_argument("--precision-goal", type=float, default=0.8)
    work = commands.add_parser("work")
    work.add_argument("--once", action="store_true")
    commands.add_parser("status").add_argument("job", nargs="?")
    for action in ("retry", "cancel", "history"):
        commands.add_parser(action).add_argument("job")
    return p.parse_args()


def main():
    os.umask(0o077)
    args = arguments()
    if args.owner <= 0:
        raise ValueError("Expected positive owner")
    ledger = Ledger(args.workspace)
    if args.action == "submit":
        spec = specification(
            args.reviewed,
            args.task,
            device=args.device,
            config=args.config,
            folds=args.folds,
            gap_hours=args.gap_hours,
            seed=args.seed,
            precision=args.precision_goal,
        )
        print(ledger.submit(args.owner, spec))
        return 0
    if args.action == "work":
        return worker(ledger, args.owner, args.once)
    if args.action == "history":
        print(json.dumps(ledger.history(args.owner, args.job), indent=2))
        return 0
    if args.action in ("cancel", "retry"):
        ledger.transition(args.owner, args.job, args.action)
    print(json.dumps(ledger.status(args.owner, args.job), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
