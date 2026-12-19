import re
from collections import Counter
from functools import lru_cache
from zlib import crc32

from ..areas import ALIASES
from ..language import norm, opted_out

ENTITIES = ("AREA", "BEDS", "PROPERTY", "BUDGET", "PERIOD", "AMENITY", "TIMING", "SIZE")
TAGS = ("O",) + tuple(prefix + "-" + kind for kind in ENTITIES for prefix in ("B", "I"))
TOKEN = re.compile(r"\d+(?:[,،.٫٬]\d+)*|[^\W\d_]+|[^\s\w]", re.UNICODE)
SPECIAL = ("pad", "cls", "turn", "latest")
WORD_SPACE = 16384
GRAM_SPACE = 4096


def tokens(text):
    return [(m[0], m.start(), m.end()) for m in TOKEN.finditer(text)]


def bio(text, spans):
    parts = tokens(text)
    y = [0] * len(parts)
    if not isinstance(spans, list) or len(spans) > 60:
        raise ValueError("Expected a list of at most 60 annotations")
    for s in spans:
        if (
            not isinstance(s, dict)
            or set(s) != {"start", "end", "type"}
            or s["type"] not in ENTITIES
        ):
            raise ValueError("Unknown span schema")
        a, b = s["start"], s["end"]
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text):
            raise ValueError("Invalid span bounds")
        group = [i for i, (_, start, end) in enumerate(parts) if a <= start and end <= b]
        if not group or parts[group[0]][1] != a or parts[group[-1]][2] != b:
            raise ValueError("Align entity boundaries with tokens")
        for pos, i in enumerate(group):
            if y[i]:
                raise ValueError("Overlapping spans")
            y[i] = TAGS.index(("B-" if pos == 0 else "I-") + s["type"])
    return y


def chunks(ids):
    out = set()
    last = None
    for i, tag in enumerate([*ids, 0]):
        label = TAGS[tag]
        if last and label != "I-" + last[0]:
            out.add((last[0], last[1], i))
            last = None
        if label != "O" and not last:
            last = (label[2:], i)
    return out


def entity_metrics(predicted, targets):
    counts = {name: Counter() for name in ENTITIES}
    full = n = 0
    for p, t in zip(predicted, targets, strict=True):
        keep = [i for i, x in enumerate(t) if x != -100]
        if not keep:
            continue
        expected = chunks([t[i] for i in keep])
        got = chunks([p[i] for i in keep])
        n += 1
        full += expected == got
        for items, key in [
            (expected, "gold"),
            (got, "pred"),
            (got & expected, "correct"),
        ]:
            for typ, _, _ in items:
                counts[typ][key] += 1

    def stats(c):
        p = c["correct"] / max(1, c["pred"])
        r = c["correct"] / max(1, c["gold"])
        return dict(
            precision=round(p, 4),
            recall=round(r, 4),
            f1=round(2 * p * r / max(1e-12, p + r), 4),
            support=c["gold"],
        )

    return {
        "annotated": n,
        "exact_query_match": round(full / n, 4) if n else None,
        "micro": stats(sum(counts.values(), Counter())),
        "by_type": {k: stats(v) for k, v in counts.items()},
    }


@lru_cache(maxsize=40000)
def encode_token(word):
    value = norm(word)
    if value and value[0].isdigit():
        value = (
            "num"
            + str(min(sum(c.isdigit() for c in value), 7))
            + ("dec" if "." in value else "")
        )
    key = crc32(value.encode()) % (WORD_SPACE - len(SPECIAL)) + len(SPECIAL)
    shape = "^" + value + "$"
    parts = [shape[:3], shape[-3:], shape[:5], shape[-5:]]
    return (key, *(1 + crc32(x.encode()) % (GRAM_SPACE - 1) for x in parts))


LEXICON = {tuple(norm(w) for w, _, _ in tokens(alias)) for alias in ALIASES}
LONGEST = max(map(len, LEXICON))
UNITS = {"aed", "درهم", "مليون", "الف", "million", "k", "m", "mn", "thousand"}
BEDS = {"br", "bed", "beds", "bedroom", "bedrooms", "bhk", "غرف", "غرفة"}
PERIOD = {"month", "year", "monthly", "yearly", "annual", "annually", "شهريا", "سنويا"}

PROPERTY_WORDS = set(
    "villa villas townhouse townhouses town house houses home homes flat apartment apartments condo duplex loft office offices penthouse studio studios suite shop warehouse plot mansion فيلا فلل شقق شقة استوديو بنتهاوس منزل تاون هاوس مكتب".split()
)
TIMING_WORDS = set(
    "today tomorrow week weekend saturday sunday monday tuesday wednesday thursday friday morning evening afternoon noon night asap urgent immediately اليوم غدا بكرة الاسبوع السبت الاحد الاثنين الثلاثاء الاربعاء الخميس الجمعة مساء صباح".split()
)
AMENITY_WORDS = set(
    "balcony pool gym view beachfront beach parking furnished unfurnished terrace garden private lift elevator concierge sauna sea covered pets مسبح موقف سيارات صالة رياضية اطلالة بحرية شرفة حديقة خاص مفروش".split()
)


def hints(parts):
    words = [norm(w) for w, _, _ in parts]
    codes = [0] * len(words)
    for i, w in enumerate(words):
        if codes[i]:
            continue
        for size in range(min(len(words) - i, LONGEST), 0, -1):
            if tuple(words[i : i + size]) in LEXICON:
                codes[i : i + size] = [1] + [2] * (size - 1)
                break
        if not codes[i]:
            if w in UNITS:
                codes[i] = 3
            elif w in BEDS:
                codes[i] = 4
            elif w in PERIOD:
                codes[i] = 5
            elif w and w[0].isdigit():
                nex = words[i + 1] if i + 1 < len(words) else ""
                if nex in BEDS:
                    codes[i] = 11
                elif nex in ("sqft", "sq", "ft", "قدم", "sqm"):
                    codes[i] = 12
                elif nex in ("am", "pm"):
                    codes[i] = 13
                else:
                    codes[i] = 6
            elif w in PROPERTY_WORDS:
                codes[i] = 8
            elif w in TIMING_WORDS:
                codes[i] = 9
            elif w in AMENITY_WORDS:
                codes[i] = 10
            elif w in ("sqft", "sq", "ft", "قدم", "مربع"):
                codes[i] = 7
    return codes


def encode_words(text, parts):
    stop = int(opted_out(text))
    return [
        (*encode_token(w), hint, stop)
        for (w, _, _), hint in zip(parts, hints(parts), strict=True)
    ]


def encode_row(row, max_length):
    turns = row["turns"]
    last = tokens(turns[-1])
    if not last or len(last) > max_length - 2:
        raise ValueError("Latest message outside configured token limit")
    history = []
    for t in turns[:-1]:
        history.append((2, 0, 0, 0, 0, 0, 0))
        history.extend(encode_words(t, tokens(t)))
    budget = max_length - len(last) - 2
    history = history[-budget:] if budget else []
    seq = [
        (1, 0, 0, 0, 0, 0, 0),
        *history,
        (3, 0, 0, 0, 0, 0, 0),
        *encode_words(turns[-1], last),
    ]
    y = bio(turns[-1], row["spans"]) if "spans" in row else [-100] * len(last)
    return seq, [-100] * (len(seq) - len(last)) + y
