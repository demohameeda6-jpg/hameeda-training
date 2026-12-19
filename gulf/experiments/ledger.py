import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

STATES = {"pending", "running", "succeeded", "failed", "cancelled", "rejected"}
MAX_ATTEMPTS = 4
LEASE = 90
SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(
    owner INTEGER NOT NULL CHECK(owner>0),
    id TEXT NOT NULL,
    spec TEXT NOT NULL,
    status TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    expires REAL NOT NULL DEFAULT 0,
    created REAL NOT NULL,
    updated REAL NOT NULL,
    result TEXT,
    PRIMARY KEY(owner,id)
);
CREATE INDEX IF NOT EXISTS waiting ON jobs(owner,status,created);
CREATE UNIQUE INDEX IF NOT EXISTS one_worker ON jobs(owner) WHERE status='running';
CREATE TABLE IF NOT EXISTS events(
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    owner INTEGER NOT NULL,
    id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    at REAL NOT NULL,
    event TEXT NOT NULL,
    FOREIGN KEY(owner,id) REFERENCES jobs(owner,id)
);
CREATE INDEX IF NOT EXISTS history ON events(owner,id,seq);
"""


def identity(owner, spec):
    if type(owner) is not int or not 0 < owner < 2**63:
        raise ValueError("Invalid owner")
    body = json.dumps([owner, spec], sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


@dataclass(frozen=True)
class Claim:
    owner: int
    id: str
    attempt: int
    spec: dict

    @property
    def key(self):
        return self.owner, self.id


class Ledger:
    def __init__(self, directory, clock=time.time):
        self.root = Path(directory).resolve()
        self.root.mkdir(exist_ok=True, parents=True, mode=0o700)
        if self.root.stat().st_mode & 0o077 or self.root.stat().st_uid != os.getuid():
            raise PermissionError("Use a private workspace with mode 0700 owned by this user")
        self.db = self.root / "jobs.sqlite3"
        self.clock = clock
        if self.db.is_symlink():
            raise ValueError("Ledger path cannot be a symlink")
        with self.connection() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connection(self, writing=False):
        db = sqlite3.connect(self.db, timeout=15, isolation_level=None)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            if writing:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if writing:
                db.commit()
        finally:
            db.close()

    def _log(self, db, key, event):
        db.execute(
            """INSERT INTO events(owner,id,attempt,at,event)
               SELECT owner,id,attempt,?,? FROM jobs WHERE owner=? AND id=?""",
            (self.clock(), event, *key),
        )

    def submit(self, owner, spec, limit=16):
        key = (owner, identity(owner, spec))
        with self.connection(True) as db:
            if db.execute("SELECT 1 FROM jobs WHERE owner=? AND id=?", key).fetchone():
                return key[1]
            active = db.execute(
                "SELECT count(*) FROM jobs WHERE owner=? AND status IN ('pending','running')",
                (owner,),
            ).fetchone()[0]
            if active >= limit:
                raise OverflowError("Tenant queue full")
            now = self.clock()
            db.execute(
                "INSERT INTO jobs(owner,id,spec,status,created,updated) VALUES (?,?,?,'pending',?,?)",
                (*key, json.dumps(spec, sort_keys=True), now, now),
            )
            self._log(db, key, "submitted")
        return key[1]

    def claim(self, owner):
        with self.connection(True) as db:
            now = self.clock()
            active = db.execute(
                "SELECT id,attempt,expires FROM jobs WHERE owner=? AND status='running'",
                (owner,),
            ).fetchone()
            if active:
                if active["expires"] > now:
                    return None
                key = owner, active["id"]
                state = "pending" if active["attempt"] < MAX_ATTEMPTS else "failed"
                db.execute(
                    "UPDATE jobs SET status=?,updated=?,expires=0 WHERE owner=? AND id=?",
                    (state, now, *key),
                )
                self._log(db, key, "lease_expired_" + state)
            job = db.execute(
                """SELECT * FROM jobs WHERE owner=? AND status='pending'
                   ORDER BY created,id LIMIT 1""",
                (owner,),
            ).fetchone()
            if job is None:
                return None
            spec = json.loads(job["spec"])
            if identity(owner, spec) != job["id"]:
                raise ValueError("Corrupt job specification")
            result = Claim(owner, job["id"], job["attempt"] + 1, spec)
            db.execute(
                """UPDATE jobs SET status='running',attempt=?,expires=?,updated=?
                   WHERE owner=? AND id=?""",
                (result.attempt, now + LEASE, now, *result.key),
            )
            self._log(db, result.key, "claimed")
            return result

    def heartbeat(self, claim):
        with self.connection(True) as db:
            now = self.clock()
            cursor = db.execute(
                """UPDATE jobs SET expires=?,updated=?
                   WHERE owner=? AND id=? AND status='running' AND attempt=? AND expires>?""",
                (now + LEASE, now, *claim.key, claim.attempt, now),
            )
            return cursor.rowcount == 1

    def lookup_claim(self, owner, job, attempt):
        with self.connection() as db:
            row = db.execute(
                """SELECT spec FROM jobs WHERE owner=? AND id=? AND status='running'
                   AND attempt=? AND expires>?""",
                (owner, job, attempt, self.clock()),
            ).fetchone()
            if not row or identity(owner, json.loads(row["spec"])) != job:
                raise ValueError("Inactive or invalid training claim")
            return Claim(owner, job, attempt, json.loads(row["spec"]))

    def finish(self, claim, state, result=None):
        if state not in ("succeeded", "failed", "rejected", "pending"):
            raise ValueError("Invalid completion status")
        if state == "pending" and claim.attempt >= MAX_ATTEMPTS:
            state = "failed"
        if state == "succeeded":
            if not result or not re.fullmatch("[0-9a-f]{64}", result):
                raise ValueError("Missing result digest")
        elif result is not None:
            raise ValueError("Non-passing job cannot register weights")
        with self.connection(True) as db:
            now = self.clock()
            changed = db.execute(
                """UPDATE jobs SET status=?,updated=?,expires=0,result=?
                   WHERE owner=? AND id=? AND status='running' AND attempt=? AND expires>?""",
                (state, now, result, *claim.key, claim.attempt, now),
            ).rowcount
            if changed:
                self._log(db, claim.key, state)
            return bool(changed)

    def transition(self, owner, job, action):
        if action == "cancel":
            previous, state = ("pending", "running"), "cancelled"
        elif action == "retry":
            previous, state = ("failed", "cancelled"), "pending"
        else:
            raise ValueError("Unknown action")
        with self.connection(True) as db:
            now = self.clock()
            changed = db.execute(
                """UPDATE jobs SET status=?,updated=?,expires=0
                   WHERE owner=? AND id=? AND status IN (?,?)""",
                (state, now, owner, job, *previous),
            ).rowcount
            if changed != 1:
                raise ValueError("Invalid transition or unknown job")
            self._log(db, (owner, job), action)

    def status(self, owner, job=None):
        query = (
            "SELECT id,status,attempt,created,updated,expires,result FROM jobs WHERE owner=?"
        )
        params = [owner]
        if job:
            query += " AND id=?"
            params.append(job)
        with self.connection() as db:
            rows = db.execute(query + " ORDER BY created DESC LIMIT 100", params).fetchall()
            return [dict(r) for r in rows]

    def history(self, owner, job):
        with self.connection() as db:
            rows = db.execute(
                "SELECT attempt,at,event FROM events WHERE owner=? AND id=? ORDER BY seq",
                (owner, job),
            ).fetchall()
            return [dict(r) for r in rows]

    def directory(self, claim):
        if identity(claim.owner, claim.spec) != claim.id:
            raise ValueError("Unknown job")
        path = self.root / str(claim.owner) / claim.id
        path.mkdir(exist_ok=True, parents=True, mode=0o700)
        if path.resolve() != path:
            raise ValueError("Job folder cannot be a symlink")
        return path
