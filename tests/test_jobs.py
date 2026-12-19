import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from gulf.experiments.config import specification
from gulf.experiments.ledger import LEASE, MAX_ATTEMPTS, Ledger
from gulf.jobs import work_once
from tests.support import cases


class LedgerTests(TestCase):
    def setUp(self):
        self.root = TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.now = 10.0
        self.store = Ledger(Path(self.root.name) / "private", lambda: self.now)
        self.job = self.store.submit(33, {"task": "intent"})

    def test_no_duplicate_submission_and_quota(self):
        self.assertEqual(self.store.submit(33, {"task": "intent"}, 1), self.job)
        with self.assertRaises(OverflowError):
            self.store.submit(33, {"task": "lead"}, 1)

    def test_cross_account_isolation(self):
        self.assertFalse(self.store.status(34, self.job))
        self.assertFalse(self.store.history(34, self.job))
        with self.assertRaises(ValueError):
            self.store.transition(34, self.job, "cancel")
        other = self.store.submit(34, {"task": "intent"})
        self.assertNotEqual(other, self.job)
        self.assertIsNotNone(self.store.claim(33))
        self.assertIsNotNone(self.store.claim(34))

    def test_only_one_concurrent_claim_even_with_more_pending(self):
        self.store.submit(33, {"task": "lead"})
        with ThreadPoolExecutor(max_workers=5) as pool:
            claims = list(pool.map(self.store.claim, [33] * 12))
        self.assertEqual(sum(bool(x) for x in claims), 1)

    def test_expired_worker_cannot_publish(self):
        first = self.store.claim(33)
        self.now += LEASE + 1
        self.assertFalse(self.store.heartbeat(first))
        replacement = self.store.claim(33)
        self.assertFalse(self.store.finish(first, "succeeded", "a" * 64))
        self.assertTrue(self.store.heartbeat(replacement))
        self.assertTrue(self.store.finish(replacement, "succeeded", "b" * 64))
        self.assertEqual(self.store.status(33)[0]["result"], "b" * 64)
        self.assertEqual(self.store.history(33, self.job)[-1]["attempt"], 2)

    def test_expiration_recovery_is_bounded(self):
        for _ in range(MAX_ATTEMPTS):
            self.assertIsNotNone(self.store.claim(33))
            self.now += LEASE + 1
        self.assertIsNone(self.store.claim(33))
        self.assertEqual(self.store.status(33)[0]["status"], "failed")

    def test_cancel_retry_and_rejection(self):
        old = self.store.claim(33)
        self.store.transition(33, self.job, "cancel")
        self.assertFalse(self.store.heartbeat(old))
        self.store.transition(33, self.job, "retry")
        new = self.store.claim(33)
        self.assertFalse(self.store.finish(old, "failed"))
        self.assertTrue(self.store.finish(new, "rejected"))
        self.assertIsNone(self.store.status(33)[0]["result"])
        with self.assertRaises(ValueError):
            self.store.transition(33, self.job, "retry")

    def test_insecure_workspace_denied(self):
        path = Path(self.root.name) / "public"
        path.mkdir()
        os.chmod(path, 0o755)
        with self.assertRaises(PermissionError):
            Ledger(path)


class SupervisorTests(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "reviewed"
        self.path.write_text("".join(json.dumps(r) + "\n" for r in cases()))
        self.store = Ledger(Path(self.tmp.name) / "jobs")
        self.spec = specification(self.path, "intent")
        self.job = self.store.submit(33, self.spec)

    def test_child_trains_and_records_manifest_digest(self):
        result = work_once(self.store, 33, threading.Event())
        folder = self.store.root / "33" / self.job
        self.assertEqual(result["status"], "succeeded", (folder / "attempt-1.log").read_text())
        self.assertTrue((folder / "classical" / result["result"] / "manifest.json").is_file())
        self.assertNotIn(str(self.path), json.dumps(self.store.status(33)))
        self.assertIsNone(work_once(self.store, 33, threading.Event()))

    def test_modified_source_blocks_execution(self):
        self.path.write_text(self.path.read_text().replace("token80", "other80"))
        result = work_once(self.store, 33, threading.Event())
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["result"])
        self.assertFalse((self.store.root / "33" / self.job / "classical").exists())

    def test_neural_worker_rejection_keeps_report_private(self):
        self.store.transition(33, self.job, "cancel")
        source = Path(__file__).resolve().parents[1] / "configs" / "cpu.toml"
        settings = self.path.parent / "test.toml"
        settings.write_text(
            source.read_text()
            .replace("epochs = 12", "epochs = 1")
            .replace("entity_f1 = 0.80", "entity_f1 = 1.0")
        )
        job = self.store.submit(33, specification(self.path, "deep", config=settings))
        row = work_once(self.store, 33, threading.Event())
        folder = self.store.root / "33" / job
        self.assertEqual(row["status"], "rejected", (folder / "attempt-1.log").read_text())
        self.assertIsNone(row["result"])
        self.assertTrue((folder / "deep" / "report.json").exists())
        self.assertFalse((folder / "deep" / "candidate.safetensors").exists())
