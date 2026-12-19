import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from gulf.areas import locations
from gulf.artifacts import Model
from gulf.dataset import partition, read_reviewed
from gulf.language import opted_out, redact, user_turns
from gulf.query import parse
from gulf.train import train
from tests.support import cases


class QueryTests(TestCase):
    def test_arabic_digits(self):
        f = parse(["أريد شقة غرفتين للإيجار في دبي مارينا ١٢٠ ألف درهم سنوياً"])
        self.assertEqual(
            (f["listing_type"], f["areas"], f["bedrooms"], f["max_price"]),
            ("rent", ["Dubai Marina"], 2, 10000),
        )

    def test_period_needed_and_resolved(self):
        turns = ["rent a 1 bed in JVC for 85k AED"]
        self.assertEqual(parse(turns)["issue"], "period")
        f = parse(turns + ["per year"])
        self.assertEqual(f["max_price"], 7083.33)
        self.assertNotIn("issue", f)

    def test_unknown_currency(self):
        self.assertEqual(parse(["villa in Dubai Hills for USD 800k"])["issue"], "currency")

    def test_area_change_and_budget(self):
        f = parse(
            [
                "buy 3br villa in Dubai Hills for 2.5m",
                "actually 4 bedrooms in JVC",
                "AED 2,100,000",
            ]
        )
        self.assertEqual(
            (f["areas"], f["bedrooms"], f["max_price"]),
            (["Jumeirah Village Circle"], 4, 2100000),
        )

    def test_reset(self):
        self.assertEqual(
            parse(["buy 2br in jvc 1.3m", "start over", "rent a studio"])["bedrooms"], 0
        )
        self.assertNotIn("max_price", parse(["buy under 2m", "rent instead"]))

    def test_range_area_not_price(self):
        f = parse(["Buy in JLT, 2+ bedrooms from AED 1.4m to AED 1.8m, 1400 sqft"])
        self.assertEqual(
            [f[k] for k in ("min_price", "max_price", "min_sqft", "min_bedrooms")],
            [1400000, 1800000, 1400, 2],
        )

    def test_exclude_assistant(self):
        self.assertEqual(
            user_turns(
                [
                    dict(role="assistant", content="10m"),
                    dict(
                        role="user",
                        content="[Customer wrote again after 3 days]\nhello",
                    ),
                ]
            ),
            ["hello"],
        )

    def test_optouts(self):
        for x in (
            "Stop messaging me",
            "unsubscribe",
            "غير مهتم",
            "message mat karo",
            "wrong number",
        ):
            self.assertTrue(opted_out(x))
        for x in ("near a bus stop", "stop by the villa"):
            self.assertFalse(opted_out(x))

    def test_redaction(self):
        self.assertEqual(
            redact("contact me +971 50 123 4567 or x@y.com https://t.test"),
            "contact me or",
        )

    def test_multi_area(self):
        self.assertEqual(
            locations("JVC, Business Bay or Dubai Marina"),
            ["Jumeirah Village Circle", "Business Bay", "Dubai Marina"],
        )
        self.assertEqual(locations("Damac Hills 2"), ["Damac Hills 2"])


class ModelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.sha = train(partition(cases()), cls.root, 33, 74)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_artifacts_predict(self):
        model = Model(self.root, self.sha, 33)
        for task in ("lead", "intent"):
            self.assertAlmostEqual(
                sum(model.predict(["book a viewing tomorrow"], task).values()), 1, 4
            )
            self.assertEqual(model.meta["source"], "human")

    def test_corrupt_weights(self):
        with TemporaryDirectory() as d:
            sha = self.sha
            target = Path(d) / sha
            shutil.copytree(self.root / sha, target)
            (target / "lead-0.bin").write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                Model(d, sha, 33)

    def test_tenant_scope(self):
        with self.assertRaises(ValueError):
            Model(self.root, self.sha, 932)

    def test_purge_future_groups(self):
        rows = [
            dict(
                group=str(i % 15),
                turns=[str(i)],
                intent="buy",
                lead="Warm",
                at=f"{i:03}",
            )
            for i in range(20)
        ]
        parts = partition(rows)
        groups = [r["group"] for rows in parts.values() for r in rows]
        self.assertEqual(len(groups), len(set(groups)))
        self.assertTrue(all(int(r["at"]) < 15 for r in parts["train"]))

    def test_owner_and_approval(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "input"
            row = dict(
                owner=1,
                source="human",
                approved=True,
                at="2026-01-01T02:00:00Z",
                turns=["hi"],
                lead="Cold",
                intent="greeting",
                group="abcd",
                channel="web",
            )
            path.write_text(json.dumps(row))
            self.assertEqual(len(list(read_reviewed(path, 1))), 1)
            with self.assertRaises(ValueError):
                list(read_reviewed(path, 2))
            row["approved"] = False
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                list(read_reviewed(path, 1))

    def test_conflicts(self):
        with self.assertRaises(ValueError):
            partition(
                [
                    dict(turns=["Hi"], group="a", lead=label, intent="greeting", at="2020")
                    for label in ("Hot", "Cold")
                ]
            )
