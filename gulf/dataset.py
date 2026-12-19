import hashlib
import json
import re
from datetime import datetime, timezone

from .features import INTENTS, LEADS
from .language import norm, redact

CHANNELS = ("whatsapp", "instagram", "email", "web")


def validate(row, tasks=("lead", "intent")):
    if ("lead" in tasks and row.get("lead") not in LEADS) or (
        "intent" in tasks and row.get("intent") not in INTENTS
    ):
        raise ValueError("Unrecognized lead or intent label")
    if row.get("channel") not in CHANNELS:
        raise ValueError("Unknown channel")
    turns = row.get("turns")
    if not isinstance(turns, list) or not 1 <= len(turns) <= 8:
        raise ValueError("Expected one to eight customer turns")
    if any(not isinstance(t, str) or not 1 <= len(t.strip()) <= 1200 for t in turns):
        raise ValueError("Invalid text length")
    if not isinstance(row.get("group"), str) or not re.fullmatch(
        "[a-zA-Z0-9_-]{1,96}", row["group"]
    ):
        raise ValueError("Invalid group")
    if any(
        not redact(t)
        or redact(t) != " ".join(t.split())
        or re.search(r"(?<!\d)\d{8,}(?!\d)", t)
        for t in turns
    ):
        raise ValueError("Contact information or long numeric identifier detected")
    if "spans" in row:
        from .neural.spans import bio

        bio(turns[-1], row["spans"])
    return row


def read_reviewed(path, owner, tasks=("lead", "intent"), expected_sha=None):
    if owner <= 0:
        raise ValueError("A single positive owner ID is required")
    content = hashlib.sha256()
    with open(path, "rb") as stream:
        for i, raw in enumerate(iter(lambda: stream.readline(64002), b""), 1):
            content.update(raw)
            try:
                if len(raw) > 64000:
                    raise ValueError("Line too long")
                line = raw.decode("utf8")
                if len(line) > 16000:
                    raise ValueError("Line too long")
                row = json.loads(line)
                if (
                    not isinstance(row, dict)
                    or type(row.get("owner")) is not int
                    or row.get("owner") != owner
                    or row.get("approved") is not True
                ):
                    raise ValueError("Owner or approval mismatch")
                if row.get("source") != "human":
                    raise ValueError("Use independently reviewed examples")
                ts = datetime.fromisoformat(row["at"])
                if not ts.tzinfo:
                    raise ValueError("Missing timezone")
                row["at"] = ts.astimezone(timezone.utc).isoformat()
                keep = {
                    "owner",
                    "group",
                    "at",
                    "channel",
                    "turns",
                    "source",
                    "approved",
                    "spans",
                    *tasks,
                }
                yield validate({k: v for k, v in row.items() if k in keep}, tasks)
            except (KeyError, TypeError, ValueError):
                raise ValueError(
                    f"Invalid reviewed record at line {i}. Check approval, owner, labels, text, timezone and spans."
                ) from None
    if expected_sha and content.hexdigest() != expected_sha:
        raise ValueError("Reviewed file changed since submission")


def partition(rows):
    unique = {}
    for r in rows:
        key = tuple(map(norm, r["turns"]))
        other = unique.get(key)
        if other and (r.get("intent"), r.get("lead")) != (
            other.get("intent"),
            other.get("lead"),
        ):
            raise ValueError("Conflicting labels for identical context")
        if other and "spans" in r and "spans" in other and r["spans"] != other["spans"]:
            raise ValueError("Inconsistent annotations for duplicate context")
        if not other or (r["at"] > other["at"]):
            unique[key] = r
    if not unique:
        raise ValueError("No data")
    rows = list(unique.values())
    rows.sort(key=lambda r: r["at"])
    cut = [rows[int(len(rows) * p)]["at"] for p in (0.75, 0.875)]
    for row in rows:
        row["split"] = (
            "train" if row["at"] < cut[0] else "validation" if row["at"] < cut[1] else "test"
        )
    splits = {s: [] for s in ("train", "validation", "test")}
    seen = set()
    for split in reversed(splits):
        part = [r for r in rows if r["split"] == split and r["group"] not in seen]
        splits[split] = part
        seen.update(r["group"] for r in part)
    return splits


def fingerprint(splits):
    h = hashlib.sha256()
    for rows in splits.values():
        for row in rows:
            h.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode() + b"\n")
    return h.hexdigest()


def check_parts(parts, owner, tasks):
    if type(owner) is not int or owner <= 0:
        raise ValueError("Expected a positive numeric owner")
    if set(parts) != {"train", "validation", "test"}:
        raise ValueError("Expected train, validation, test")
    groups = set()
    turns = set()
    latest = None
    for split in ("train", "validation", "test"):
        rows = parts[split]
        if not rows:
            raise ValueError(f"Empty {split} after temporal purge")
        block = set()
        for r in rows:
            if (
                type(r.get("owner")) is not int
                or r["owner"] != owner
                or r.get("source") != "human"
                or r.get("approved") is not True
            ):
                raise ValueError("Unapproved or cross-owner record")
            validate(r, tasks)
            if r["group"] in groups:
                raise ValueError("Contact leakage")
            block.add(r["group"])
            context = tuple(map(norm, r["turns"]))
            if context in turns:
                raise ValueError("Duplicate model input")
            turns.add(context)
            if latest and r["at"] <= latest:
                raise ValueError("Time leakage")
        groups.update(block)
        latest = max(r["at"] for r in rows)
