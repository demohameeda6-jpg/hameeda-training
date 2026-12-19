import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gulf.artifacts import Model
from gulf.audit import audit
from gulf.dataset import partition, read_reviewed
from gulf.neural.spans import TAGS, bio, encode_row, entity_metrics, hints, tokens
from gulf.prepare import prepare
from gulf.train import train


class DataTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "source"
        self.out = self.root / "draft"
        self.event = dict(
            owner=22,
            channel="whatsapp",
            channel_id=2,
            customer="10222",
            id=3,
            training_allowed=True,
            sender="10222",
            body="Need 2 bed in JVC",
            at="2026-02-23T03:33:00Z",
        )
        self.secret = b"test-only" * 4

    def write(self, rows):
        self.path.write_text("\n".join(map(json.dumps, rows)))

    def test_directions_dedupe_permission(self):
        r = self.event
        self.write(
            [
                r,
                r,
                {**r, "sender": "owner", "id": 4},
                {**r, "sender": "agent", "id": 5},
                {**r, "id": 6, "training_allowed": False},
                {**r, "id": 7, "body": "tomorrow"},
            ]
        )
        stats = prepare(self.path, self.out, 22, self.secret)
        self.assertEqual(
            stats,
            {
                "read": 6,
                "drafts": 2,
                "skipped": 2,
                "duplicates": 1,
                "excluded_no_permission": 1,
            },
        )
        drafts = list(map(json.loads, self.out.read_text().splitlines()))
        self.assertEqual(drafts[-1]["turns"], [r["body"], "tomorrow"])
        self.assertNotIn(r["customer"], self.out.read_text())
        self.assertFalse(drafts[0]["approved"])
        with self.assertRaises(ValueError):
            list(read_reviewed(self.out, 22))
        if os.name == "posix":
            self.assertEqual(self.out.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            prepare(self.path, self.out, 22, self.secret)

    def test_duplicate_customer_cross_channel(self):
        r = {**self.event, "contact_group": "customer_xyz"}
        self.write(
            [
                r,
                {**r, "channel": "instagram", "body": "See floorplan", "id": 1},
                {
                    **r,
                    "channel": "email",
                    "customer": "e@sample.test",
                    "sender": "customer",
                    "body": "Email me\nOn Friday wrote:\nOld message",
                    "id": 2,
                },
            ]
        )
        prepare(self.path, self.out, 22, self.secret)
        drafts = list(map(json.loads, self.out.read_text().splitlines()))
        self.assertEqual(len({r["group"] for r in drafts}), 1)
        self.assertEqual(drafts[-1]["turns"], ["Email me"])
        self.assertEqual(drafts[1]["turns"], ["See floorplan"])

    def test_disallow_mixed_owner(self):
        self.write([self.event, {**self.event, "owner": 33}])
        with self.assertRaises(ValueError):
            prepare(self.path, self.out, 22, self.secret)
        self.assertFalse(self.out.exists())

    def test_ignore_future(self):
        self.write([self.event, {**self.event, "id": 4, "at": "2025-02-23T00:00:00Z"}])
        with self.assertRaises(ValueError):
            prepare(self.path, self.out, 22, self.secret)

    def test_pii_reject(self):
        self.write(
            [
                dict(
                    approved=True,
                    owner=22,
                    source="human",
                    group="b13",
                    lead="Hot",
                    intent="buy",
                    at=self.event["at"],
                    turns=["test person@example.org"],
                    channel="web",
                )
            ]
        )
        with self.assertRaisesRegex(ValueError, "line 1"):
            list(read_reviewed(self.path, 22))

    def test_single_task_training(self):
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        samples = [
            ("Hot", "book a visit tomorrow"),
            ("Warm", "looking for a flat"),
            ("Cold", "no thanks"),
        ]
        rows = []
        for i in range(600):
            label, text = samples[i % 3]
            rows.append(
                dict(
                    owner=22,
                    approved=True,
                    source="human",
                    lead=label,
                    group=f"g{i}",
                    at=(start + timedelta(hours=i)).isoformat(),
                    turns=[f"{text} ref {i}"],
                    channel="web",
                )
            )
        self.write(rows)
        data = partition(read_reviewed(self.path, 22, ["lead"]))
        summary = audit(data, ["lead"])
        self.assertEqual(summary["split"]["train"]["rows"], 450)
        sha = train(data, self.root / "trial", 22, 74, ("lead",))
        model = Model(self.root / "trial", sha, 22)
        self.assertEqual(set(model.params), {"lead"})
        with self.assertRaises(ValueError):
            Model(self.root / "trial", sha, 23)


class SpanTests(unittest.TestCase):
    def test_unicode_offsets(self):
        text = "شقة في دبي مارينا"
        ids = bio(text, [dict(start=7, end=len(text), type="AREA")])
        self.assertEqual([TAGS[v] for v in ids], ["O", "O", "B-AREA", "I-AREA"])

    def test_reject_partial_entities(self):
        with self.assertRaises(ValueError):
            bio("marina", [dict(start=0, end=3, type="AREA")])

    def test_reject_overlap(self):
        with self.assertRaises(ValueError):
            bio("marina", [dict(start=0, end=6, type="AREA")] * 2)

    def test_latest_only(self):
        seq, y = encode_row(
            dict(
                turns=["I am looking for something", "2BR JVC"],
                spans=[dict(start=4, end=7, type="AREA")],
            ),
            6,
        )
        self.assertEqual(len(seq), 6)
        self.assertEqual(y, [-100] * 3 + [0, 0, 1])
        self.assertEqual(encode_row(dict(turns=["hi"]), 12)[1], [-100] * 3)
        self.assertEqual(encode_row(dict(turns=["hi"], spans=[]), 12)[1], [-100, -100, 0])

    def test_unanswerable_span(self):
        with self.assertRaises(ValueError):
            encode_row({"turns": ["hi how are you today"]}, 4)

    def test_exact_spans(self):
        r = entity_metrics([[1, 2, 0, 0, 0], [1, 2]], [[1, 2, 0, 3, 4], [-100, -100]])
        self.assertEqual(r["micro"]["f1"], 0.6667)
        self.assertEqual(r["annotated"], 1)

    def test_features_not_gold(self):
        self.assertEqual(hints(tokens("in Dubai Marina")), [0, 1, 2])
        self.assertEqual(
            encode_row({"turns": ["JVC"]}, 32)[0],
            encode_row({"turns": ["JVC"], "spans": []}, 32)[0],
        )
