import copy
import hashlib
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch
from safetensors.torch import load_file

from gulf.dataset import partition
from gulf.deep import run_training
from gulf.neural.metrics import preflight
from gulf.neural.network import QueryEncoder
from gulf.neural.transfer import initialize
from tests.support import cases


def config():
    cfg = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "configs" / "cpu.toml").read_text()
    )
    cfg["network"].update(dim=24, layers=1, heads=2)
    cfg["training"].update(epochs=2, batch=64, threads=1, accumulate=2, bootstrap=10)
    cfg["gates"] = {k: 0.0 for k in cfg["gates"]}
    return cfg


class DeepTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.parts = partition(cases())
        cls.cfg = config()
        cls.target = cls.root / "base"
        cls.report = run_training(cls.cfg, cls.parts, cls.target, "cpu", 33)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_resume_identical(self):
        path = self.root / "resumed"
        self.assertIsNone(run_training(self.cfg, self.parts, path, "cpu", 33, until=1))
        self.assertFalse((path / "candidate.safetensors").exists())
        with self.assertRaises(ValueError):
            run_training(self.cfg, self.parts, path, "cpu", 1, resume=True)
        report = run_training(self.cfg, self.parts, path, "cpu", 33, resume=True)
        self.assertEqual(self.report["history"], report["history"])
        old = load_file(self.target / "candidate.safetensors")
        new = load_file(path / "candidate.safetensors")
        self.assertTrue(all(torch.equal(old[k], new[k]) for k in old))

    def test_candidate_block(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["gates"]["entity_f1"] = 1.0
        path = self.root / "blocked"
        report = run_training(cfg, self.parts, path, "cpu", 33)
        self.assertIn("entity_f1", report["failed_gates"])
        self.assertFalse((path / "candidate.safetensors").exists())

    def test_init_from_different_base_rejected(self):
        path = self.target / "candidate.safetensors"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        model = QueryEncoder(**self.cfg["network"])
        initialize(model, path, self.cfg, 33, digest, "2030")
        self.assertTrue(
            torch.equal(model.state_dict()["intent.weight"], load_file(path)["intent.weight"])
        )
        with self.assertRaises(ValueError):
            initialize(model, path, self.cfg, 33, "0" * 64, "2030")
        with self.assertRaises(ValueError):
            initialize(model, path, self.cfg, 445, digest, "2030")

    def test_absent_entity(self):
        with self.assertRaises(ValueError):
            preflight(
                {
                    "train": [
                        {k: v for k, v in row.items() if k != "spans"}
                        for row in self.parts["train"]
                    ]
                },
                5,
                1,
            )

    def test_external_holdout_rejects_group_time_and_exact_context_leaks(self):
        from gulf.holdout import disjoint

        first = {"group": "a", "turns": ["want to rent"], "at": "2026-01-01"}
        later = {"group": "b", "turns": ["looking for a villa"], "at": "2026-01-02"}
        disjoint([first], [later])
        for field in first:
            with self.assertRaises(ValueError):
                disjoint([first], [{**later, field: first[field]}])

    def test_frozen_holdout(self):
        import json

        from gulf.holdout import assess

        path = self.root / "held-out"
        original = self.root / "original"
        original.write_text("".join(json.dumps(r) + "\n" for r in cases()))
        path.write_text("".join(json.dumps(r) + "\n" for r in cases(192, 2000)))
        report = assess(self.target, 33, path, self.report["candidate_sha256"], original)
        self.assertEqual(report["rows"], 192)
        self.assertEqual(report["entities"]["annotated"], 192)

    def test_corrupt_best_checkpoint_stops_resume(self):
        path = self.root / "changed"
        run_training(self.cfg, self.parts, path, "cpu", 33, until=1)
        best = path / "best-1.safetensors"
        best.write_bytes(b"invalid")
        short = copy.deepcopy(self.cfg)
        with self.assertRaisesRegex(ValueError, "integrity"):
            run_training(short, self.parts, path, "cpu", 33, resume=True)

    def test_compare_identical_runs(self):
        import json

        from gulf.compare import compare

        original = self.root / "original-compare"
        original.write_text("".join(json.dumps(r) + "\n" for r in cases()))
        path = self.root / "compare"
        path.write_text("".join(json.dumps(r) + "\n" for r in cases(192, 2000)))
        entry = self.target, self.report["candidate_sha256"], original
        report = compare(33, path, entry, entry, draws=100)
        self.assertEqual(report["review_flags"], [])
        self.assertEqual(report["lead"]["macro_f1"]["delta"], 0.0)

    def test_modified_optimizer_checkpoint_cannot_resume(self):
        path = self.root / "tamper"
        run_training(self.cfg, self.parts, path, "cpu", 33, until=1)
        last = path / "last.safetensors"
        with last.open("r+b") as f:
            f.seek(-1, 2)
            changed = bytes([f.read(1)[0] ^ 1])
            f.seek(-1, 2)
            f.write(changed)
        with self.assertRaisesRegex(ValueError, "integrity"):
            run_training(self.cfg, self.parts, path, "cpu", 33, resume=True)
