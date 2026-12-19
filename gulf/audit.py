import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from .dataset import fingerprint, partition, read_reviewed
from .language import ARABIC, norm
from .neural.spans import tokens
from .query import parse


def audit(parts, tasks):
    report = {}
    seen_groups = set()
    seen_turns = set()
    for name, rows in parts.items():
        if not rows:
            raise ValueError(f"{name} is empty after group purging")
        groups = {r["group"] for r in rows}
        unique = {tuple(map(norm, r["turns"])) for r in rows}
        if groups & seen_groups or unique & seen_turns:
            raise ValueError("Leakage across partitions")
        seen_groups.update(groups)
        seen_turns.update(unique)
        lengths = sorted(len(tokens(r["turns"][-1])) for r in rows)
        hints = Counter()
        for r in rows:
            f = parse(r["turns"])
            if "issue" in f:
                hints[f["issue"]] += 1
        report[name] = {
            "budget_and_area_review_hints": dict(hints),
            "rows": len(rows),
            "groups": len(groups),
            "channel": dict(Counter(r["channel"] for r in rows)),
            "arabic_script_rows": sum(bool(ARABIC.search(r["turns"][-1])) for r in rows),
            "max_latest_tokens": lengths[-1],
            "p95_latest_tokens": lengths[int(0.95 * len(lengths))],
            "spans": dict(Counter(a["type"] for r in rows for a in r.get("spans", []))),
            "annotated_rows": sum("spans" in r for r in rows),
            "counts": {t: dict(Counter(r[t] for r in rows)) for t in tasks},
        }
    return {"split": report, "sha256": fingerprint(parts)}


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--owner", type=int, required=True)
    p.add_argument("--reviewed", type=Path, required=True)
    p.add_argument("--task", choices=["both", "lead", "intent"], default="both")
    o = p.parse_args()
    tasks = ("lead", "intent") if o.task == "both" else (o.task,)
    rows = list(read_reviewed(o.reviewed, o.owner, tasks))
    parts = partition(rows)
    report = audit(parts, tasks)
    report["input"] = len(rows)
    report["discarded"] = len(rows) - sum(map(len, parts.values()))
    print(json.dumps(report, indent=2))
