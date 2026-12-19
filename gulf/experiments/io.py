import hashlib
import json
import os
import tempfile
from pathlib import Path


def checksum(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def code_digest():
    root = Path(__file__).resolve().parents[1]
    result = hashlib.sha256()
    for file in sorted(root.rglob("*.py")):
        result.update(file.relative_to(root).as_posix().encode() + b"\0")
        result.update(file.read_bytes() + b"\0")
    return result.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8") as f:
            json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
