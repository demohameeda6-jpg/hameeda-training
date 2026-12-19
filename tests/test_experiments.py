import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from gulf.dataset import partition
from gulf.experiments.config import validate_config
from gulf.experiments.search import tune
from gulf.experiments.splits import walk_forward
from gulf.experiments.statistics import (
    evaluate_policy,
    js_distance,
    ranking,
    select_threshold,
    stratify,
)
from gulf.train import train
from tests.support import cases
from tests.test_deep import config


class StudyTests(TestCase):
    def test_walk_uses_strictly_past_observations(self):
        rows = partition(cases())["train"]
        rows[0]["group"] = rows[400]["group"]
        a, b = walk_forward(rows, 2, 1)
        self.assertEqual(a.removed_contacts, 1)
        self.assertEqual(a.removed_gap, 60)
        self.assertEqual(len(a.train), 299)
        self.assertGreater(len(b.train), len(a.train))
        a.check("intent", 3)
        self.assertLess(max(r["at"] for r in a.validation), min(r["at"] for r in b.validation))

    def test_rejects_holdout_search(self):
        with self.assertRaises(ValueError):
            list(walk_forward(partition(cases())["test"], 2))

    def test_short_history_and_invalid_configuration_rejected(self):
        for n, k, gap in ((5, 2, 0), (100, 1, 1), (100, 11, 0), (100, 2, 10)):
            with self.assertRaises(ValueError):
                list(walk_forward(partition(cases(n))["train"], k, gap))

    def test_trial_cache_and_deterministic_selection(self):
        rows = partition(cases())["train"]
        with TemporaryDirectory() as d:
            result = tune(rows, "intent", 74, 2, cache=d)
            with patch("gulf.experiments.search.estimate", side_effect=AssertionError):
                saved = tune(rows, "intent", 74, 2, cache=d)
            self.assertEqual(result, saved)
            self.assertEqual(len(result["folds"]), 2)
            self.assertEqual(len(result["objectives"]), 3)
            alternate = tune(rows, "intent", 75, 2, cache=d)
            self.assertNotEqual(alternate["study"], result["study"])

    def test_search_integrated_with_final_fit(self):
        parts = partition(cases())
        with TemporaryDirectory() as d:
            root = Path(d)
            digest = train(parts, root, 33, 74, ("intent",), folds=2, gap_hours=1)
            manifest = json.loads((root / digest / "manifest.json").read_text())
            choice = manifest["search"]["intent"]["selected"]
            self.assertEqual(manifest["metrics"]["intent"]["parameters"], choice)
            self.assertEqual(manifest["rows"]["test"], 120)
            self.assertIn("operating_point", manifest["metrics"]["intent"])

    def test_config_rejects_invalid_or_unconsumed_values(self):
        validate_config(config())
        for section, field, value in [
            ("training", "lr", float("nan")),
            ("training", "batch", False),
            ("training", "loss_weights", [1, 1]),
            ("training", "epoch", 2),
            ("gates", "entity_f1", 1.01),
            ("network", "heads", 5),
        ]:
            settings = config()
            settings[section][field] = value
            with self.assertRaises(ValueError):
                validate_config(settings)


class StatisticsTests(TestCase):
    def test_precision_threshold_honours_ties(self):
        y = ["Hot", "Cold", "Hot", "Cold"]
        p = [0.9, 0.8, 0.8, 0.1]
        rule = select_threshold(y, p, "Hot", 0.65, 2)
        self.assertEqual(rule.threshold, 0.8)
        self.assertEqual(rule.support, 3)
        self.assertEqual(evaluate_policy(y, p, "Hot", rule)["recall"], 1)
        disabled = select_threshold(y, p, "Hot", 1, 2)
        self.assertIsNone(disabled.precision)
        self.assertEqual(evaluate_policy(y, p, "Hot", disabled)["n"], 0)

    def test_all_equal_scores_do_not_split(self):
        rule = select_threshold(["Hot", "Cold"], [0.8, 0.8], "Hot", 0.9, 1)
        self.assertEqual(rule.coverage, 0)

    def test_lift_and_distribution_shift(self):
        result = ranking(["Hot", "Cold", "Cold", "Cold"], [0.95, 0.2, 0.5, 0.4], "Hot")
        self.assertEqual(result["top_10pct"]["lift"], 4)
        self.assertAlmostEqual(js_distance("AAAA", "BBBB"), 1)
        self.assertAlmostEqual(js_distance("AB", "AABB"), 0)
        self.assertAlmostEqual(js_distance("ABA", "BBB"), js_distance("BBB", "ABA"))

    def test_small_slice_suppression(self):
        rows = list(cases(25))
        y = [r["lead"] for r in rows]
        rows[0]["channel"] = "instagram"
        report = stratify(rows, y, y, sorted(set(y)))
        self.assertNotIn("channel/instagram", report)
        self.assertEqual(report["channel/web"]["rows"], 24)
