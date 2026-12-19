import math
import re
from collections import Counter
from zlib import crc32

import numpy as np

from .language import RX, norm, opted_out, redact

INTENTS = (
    "buy",
    "rent",
    "search",
    "details",
    "viewing",
    "negotiate",
    "human",
    "sell",
    "greeting",
    "stop",
    "other",
    "finance",
)
LEADS = ("Cold", "Hot", "Warm")
VERSION = 1
WIDTH = 16384
SMALL = 4096
EXTRA = len(RX) + 3


def lexical(text, width):
    words = re.findall(r"[^\W_]+", re.sub(r"\d+(?:\.\d+)?", "0", text))[:128]
    freq = Counter()
    for i, w in enumerate(words):
        b = w.encode()
        freq[crc32(b"W" + b) % width] += 2.4
        if i:
            freq[crc32(b"B" + words[i - 1].encode() + b" " + b) % width] += 1.7
        pad = "^" + w + "$"
        for size in (3, 4, 5):
            for pos in range(len(pad) - size + 1):
                freq[crc32(pad[pos : pos + size].encode()) % width] += 1
    return {k: math.log1p(v) for k, v in freq.items()}


def features(turns, task):
    seq = [norm(redact(t[:1200])) for t in turns[-4:]] or [""]
    width = WIDTH if task == "intent" else SMALL
    last = seq[-1]
    vec = lexical(last, width)
    if task == "lead":
        for text in seq[:-1]:
            for i, x in lexical(text, width).items():
                vec[i] = vec.get(i, 0) + 0.16 * x
    length = math.sqrt(sum(x * x for x in vec.values())) or 1
    result = {i: v / length for i, v in vec.items()}
    signals = [bool(r.search(last)) for r in RX]
    signals += [opted_out(last), min(1, len(seq) / 4), min(1, len(last) / 120)]
    for i, v in enumerate(signals):
        if v:
            result[width + i] = float(v) * (0.48 if task == "intent" else 0.7)
    return result


def width_for(task):
    return (WIDTH if task == "intent" else SMALL) + EXTRA


def matrix(rows, task):
    from scipy.sparse import csr_matrix

    ind, values, offsets = [], [], [0]
    for row in rows:
        v = features(row["turns"], task)
        ind.extend(v)
        values.extend(v.values())
        offsets.append(len(ind))
    return csr_matrix(
        (
            np.asarray(values, dtype="f"),
            np.asarray(ind, dtype="i"),
            np.asarray(offsets, dtype="i"),
        ),
        shape=(len(rows), width_for(task)),
    )
