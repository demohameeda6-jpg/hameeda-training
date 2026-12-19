"""Build unlabelled, de-identified review drafts from an authorised offline export."""

import argparse
import hashlib
import hmac
import json
import os
import re
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

from .language import redact

CHANNELS = ("email", "instagram", "whatsapp")


def pseudonym(secret, owner, value):
    return hmac.new(secret, f"{owner}:{value}".encode("utf8"), hashlib.sha256).hexdigest()


def trim_email(text):
    text = re.split(
        r"(?im)^(?:>+|on .{1,180} wrote:|from:\s|--\s*$|sent from my |best regards[,! ]*$|regards[,! ]*$|_{4,}|-{2,}original message)",
        text,
        maxsplit=1,
    )[0]
    return text


def extract(row):
    platform = row["channel"]
    sender = str(row["sender"])
    peer = str(row["customer"])
    if not peer or row.get("is_echo") or sender in ("agent", "owner"):
        return None
    if platform == "email":
        if sender != "customer":
            return None
        text = trim_email(row["body"])
        if not text.strip():
            text = trim_email(row.get("subject", ""))
    elif platform == "instagram":
        if sender != peer or row.get("type", "text") != "text":
            return None
        text = row["body"]
    elif platform == "whatsapp":
        if sender != peer or row.get("type", "text") not in (
            "text",
            "button",
            "interactive",
        ):
            return None
        text = row["body"]
        if re.fullmatch(r"\[[a-z_]+\]", text.strip()):
            return None
    else:
        raise ValueError("Unknown channel")
    if not isinstance(text, str) or len(text) > 12000:
        raise ValueError("Invalid message")
    text = re.sub(r"(?i)\b(?:my name is|this is|i am called|اسمي)\s+\S+(?:\s+\S+)?", "", text)
    text = redact(text)
    if not text or len(text) > 1200 or re.search(r"\d{8,}", text):
        return None
    return text


def events(stream, owner, key, stats):
    previous = None
    seen = set()
    for i, line in enumerate(stream, 1):
        try:
            if len(line) > 32000:
                raise ValueError
            r = json.loads(line)
            if (
                not isinstance(r, dict)
                or type(r.get("owner")) is not int
                or r["owner"] != owner
            ):
                raise ValueError
            stats["read"] += 1
            if r.get("training_allowed") is not True:
                stats["excluded_no_permission"] += 1
                continue
            if (
                r.get("channel") not in CHANNELS
                or not r.get("customer")
                or not r.get("id")
                or not r.get("channel_id")
            ):
                raise ValueError
            at = datetime.fromisoformat(r["at"])
            if not at.tzinfo:
                raise ValueError
            at = at.astimezone(timezone.utc)
            if previous and at < previous:
                raise ValueError
            previous = at
            event = pseudonym(key, owner, f"{r['channel']}:{r['channel_id']}:{r['id']}")
            if event in seen:
                stats["duplicates"] += 1
                continue
            seen.add(event)
            text = extract(r)
            if not text:
                stats["skipped"] += 1
                continue
            contact = str(
                r.get("contact_group") or (r["channel"] + ":" + str(r["customer"]))
            ).casefold()
            group = pseudonym(key, owner, contact)
            thread = pseudonym(
                key,
                owner,
                f"{r['channel']}:{r['channel_id']}:{r.get('conversation') or r['customer']}",
            )
            yield {
                "owner": owner,
                "at": at.isoformat(),
                "channel": r["channel"],
                "group": group,
                "event": event,
                "thread": thread,
                "turn": text,
            }
        except (ValueError, KeyError, AttributeError, TypeError):
            raise ValueError(
                f"Invalid owner, channel, text or chronological order at export line {i}"
            ) from None


def drafts(stream, owner, key, stats):
    histories = {}
    for row in events(stream, owner, key, stats):
        history = histories.setdefault((row["group"], row.pop("thread")), deque(maxlen=8))
        history.append(row.pop("turn"))
        stats["drafts"] += 1
        yield {
            **row,
            "turns": list(history),
            "source": "draft",
            "approved": False,
            "lead": None,
            "intent": None,
        }


def prepare(path, dest, owner, key):
    if owner <= 0 or len(key) < 32:
        raise ValueError("Specify one owner and a private grouping secret of at least 32 bytes")
    stats = Counter()
    with open(path, encoding="utf8") as inp:
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf8") as out:
                for row in drafts(inp, owner, key, stats):
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
        except BaseException:
            os.unlink(dest)
            raise
    return dict(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--owner", type=int, required=True)
    args = p.parse_args()
    print(
        json.dumps(
            prepare(
                args.input,
                args.output,
                args.owner,
                os.environ.get("HAMEEDA_GROUP_KEY", "").encode(),
            )
        )
    )
