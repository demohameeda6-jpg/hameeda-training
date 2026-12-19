from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta

from ..artifacts import TASKS


@dataclass(frozen=True)
class Fold:
    number: int
    train: tuple
    validation: tuple
    removed_contacts: int
    removed_gap: int

    def support(self, task):
        return {
            name: dict(Counter(r[task] for r in rows))
            for name, rows in (("fit", self.train), ("validate", self.validation))
        }

    def check(self, task, minimum):
        counts = self.support(task)
        for split, values in counts.items():
            missing = [label for label in TASKS[task] if values.get(label, 0) < minimum]
            if missing:
                raise ValueError(f"Fold {self.number} {split} cannot support {missing}")
        if set(x["group"] for x in self.train).intersection(
            x["group"] for x in self.validation
        ):
            raise ValueError("Contact appears on both sides of a fold")
        if max(x["at"] for x in self.train) >= min(x["at"] for x in self.validation):
            raise ValueError("Fold observations out of order")


def walk_forward(training, k=3, gap_hours=0, initial=0.5):
    if not 2 <= k <= 10 or not 0.25 <= initial <= 0.8 or not 0 <= gap_hours <= 8760:
        raise ValueError("Invalid fold configuration")
    rows = sorted(training, key=lambda x: x["at"])
    if len(rows) < 2 * k:
        raise ValueError("Insufficient history")
    if any(r.get("split") != "train" for r in rows):
        raise ValueError("Pass only the training partition to the search")
    boundaries = [
        rows[int(len(rows) * (initial + (1 - initial) * i / k))]["at"] for i in range(k)
    ]
    if len(set(boundaries)) != k:
        raise ValueError("Insufficient unique dates")
    for i, edge in enumerate(boundaries):
        cutoff = datetime.fromisoformat(edge) - timedelta(hours=gap_hours)
        right = boundaries[i + 1] if i + 1 < len(boundaries) else None
        val = tuple(r for r in rows if r["at"] >= edge and (not right or r["at"] < right))
        held = {r["group"] for r in val}
        earlier = [r for r in rows if r["at"] < edge]
        safe = [r for r in earlier if datetime.fromisoformat(r["at"]) < cutoff]
        train = tuple(r for r in safe if r["group"] not in held)
        if not train or not val:
            raise ValueError(f"Fold {i} emptied during embargo or group purge")
        yield Fold(i + 1, train, val, len(safe) - len(train), len(earlier) - len(safe))
