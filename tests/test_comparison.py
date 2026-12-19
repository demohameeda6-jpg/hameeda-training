from unittest import TestCase

import numpy as np

from gulf.compare import paired_delta


class PairedTests(TestCase):
    def test_unchanged_predictions(self):
        y = np.arange(120) % 3
        report = paired_delta(y, y, y, np.arange(120) // 3, 3, 1, 74, 150)
        self.assertEqual(report["groups"], 40)
        for key in ("priority_recall", "macro_f1"):
            self.assertEqual(report[key]["delta"], 0.0)
            self.assertEqual(report[key]["paired_95pct_interval"], [0.0, 0.0])

    def test_detected_decline(self):
        y = np.arange(120) % 3
        pred = y.copy()
        pred[pred == 1] = 0
        report = paired_delta(y, y, pred, np.arange(120) // 3, 3, 1, 74, 100)
        self.assertEqual(report["priority_recall"]["delta"], -1.0)
        self.assertLess(report["macro_f1"]["paired_95pct_interval"][1], 0)

    def test_grouped_rare_class(self):
        truth = [0, 0, 1, 1]
        report = paired_delta(truth, truth, truth, ["one", "one", "two", "two"], 2, 1, 74, 100)
        self.assertIsNone(report["priority_recall"]["paired_95pct_interval"])

    def test_undefined_evaluation_rejected(self):
        with self.assertRaises(ValueError):
            paired_delta([0, 1], [0, 0], [1, 0], ["c", "c"], 2, 1, 74, 100)
        with self.assertRaises(ValueError):
            paired_delta([0, 1], [0, 0], [1, 0], ["a", "b"], 3, 1, 74, 100)
