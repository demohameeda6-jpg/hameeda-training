import re
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from .areas import locations
from .language import norm, redact

PRICE = re.compile(
    r"(?<![\w.])(?P<number>\d{1,3}(?:,\d{3})+|\d{1,12}(?:\.\d{1,4})?)\s*(?P<unit>millions?|mn|m|k|thousand|مليون|الف|lakh|lac|crore|cr)?(?!\w|\.\d|,\d)"
)
SCALES = {
    "m": 1000000,
    "mn": 1000000,
    "million": 1000000,
    "millions": 1000000,
    "مليون": 1000000,
    "k": 1000,
    "thousand": 1000,
    "الف": 1000,
    "lac": 100000,
    "lakh": 100000,
    "crore": 10000000,
    "cr": 10000000,
}
RENT = re.compile(
    r"\b(?:rent(?:al|ing|s)?|lease|kiraye|اجار|ايجار|للايجار|استئجار|استاجر|شهريا|سنويا|monthly|yearly|annual(?:ly)?)\b"
)
BUY = re.compile(
    r"\b(?:buy(?:ing)?|for sale|purchase|off[ -]?plan|kharid\w*|للشراء|شراء|اشتري|للبيع)\b"
)
BEDS = re.compile(
    r"\b(\d{1,2}|one|two|three|four|five|six)\s*(\+)?[- ]*(?:beds?|bedrooms?|br|bhk|غرف(?:ة)?)(?:\b|$)"
)
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
TYPES = {
    "villa": r"villas?|فيلا|فلل",
    "house": r"houses?|تاون هاوس|town\s?houses?",
    "apartment": r"apts?|flats?|apartments?|penthouses?|studio[s]?|شقة|شقق|استوديو|ستوديو|بنتهاوس",
    "commercial": r"offices?|shops?|retail|commercial|warehouse|مكتب|محل",
    "plot": r"plots?|land|ارض",
}
MONTH = re.compile(r"(?:monthly|/mo\b|a month|per month|(?<=\d)pm\b|(?<=k )pm\b|شهري|بالشهر)")
YEAR = re.compile(r"(?:annual|yearly|/yr\b|/year|a year|per year|p\.?a\.?\b|سنوي|بالسنة)")
CURRENCY = re.compile(
    r"\b(?:usd|eur|inr|gbp|sar|qar|dollars?|rupees?|crore|lakh|دولار)\b|[$€£₹]"
)
LOWER = re.compile(
    r"(?:from|over|above|at least|min(?:imum)?|starting|اكثر من|من)\s*(?:aed)?\s*$"
)
RANGE = re.compile(r"(?:to|and|[-–—]|الي|و)\s*(?:aed)?\s*$")


def prices(text):
    text = re.sub(r"(?<!\d )\bمليون(?=\s+درهم|$)", "1 مليون", text)
    candidates = []
    for m in PRICE.finditer(text):
        raw = m["number"].replace(",", "")
        unit = m["unit"] or ""
        before, after = (
            text[max(0, m.start() - 22) : m.start()],
            text[m.end() : m.end() + 25],
        )
        if re.match(
            r"\s*(?:sq\.?\s*(?:ft|m)|sqft|feet|sqm|m2|m²|قدم|متر|bed|br\b|bhk|غرف|%|bath)",
            after,
        ):
            continue
        n = Decimal(raw)
        if (
            not unit
            and n < 1000
            and not re.search(r"(?:budget|aed|between|from|ميزانيتي)\s*$", before)
        ):
            continue
        if (
            not unit
            and re.match(r"(?:19|20)\d\d$", raw)
            and not re.search("budget|aed|درهم", before + after)
        ):
            continue
        candidates.append((n, unit, m.start(), m.end()))
    if not candidates:
        return {}
    n, u, start, end = candidates[-1]
    high = n * SCALES.get(u, 1)
    if high > 10**12 or high <= 0:
        return {"issue": "budget"}
    if len(candidates) > 1:
        a, v, s, e = candidates[-2]
        if RANGE.search(text[e:start]):
            low = a * SCALES.get(v or (u if a < 1000 else ""), 1)
            if low <= 0 or low > high:
                return {"issue": "budget"}
            return {"min_price": int(low), "max_price": int(high)}
    return {"min_price" if LOWER.search(text[:start]) else "max_price": int(high)}


def parse(turns):
    f = {}
    period = None
    excluded_city = False
    currency_bad = False
    for part in turns[-8:]:
        t = norm(redact(part))
        if re.search(r"\b(?:start over|reset search|new search|بحث جديد)\b", t):
            f = {}
            period = None
            currency_bad = False
        if re.search(
            r"\b(?:abu dhabi|sharjah|ajman|ras al khaimah|fujairah|ابوظبي|الشارقة)\b", t
        ):
            excluded_city = True
        elif re.search(r"\b(?:dubai|دبي|start over|reset search)\b", t):
            excluded_city = False
        districts = locations(t)
        if districts:
            f["areas"] = districts
            f.pop("unknown_area", None)
        elif re.search(
            r"\b(?:in|near|around|في)\s+[a-z\u0621-\u064a]{3,}", t
        ) and not re.search(r"\b(?:dubai|دبي|in cash|in a|in the|in person)\b", t):
            f["unknown_area"] = True
        if re.search(r"\b(?:any area|anywhere|كل المناطق)\b", t):
            f.pop("areas", None)
            f.pop("unknown_area", None)
        if re.search(r"\b(?:dubai|دبي)\b", t) or districts:
            f["city"] = "Dubai"
        op = "rent" if RENT.search(t) else "sale" if BUY.search(t) else None
        if re.search(r"\b(?:not rent(?:ing)?|not for rent)\b", t) and BUY.search(t):
            op = "sale"
        if op:
            if f.get("listing_type") and f["listing_type"] != op:
                for key in ("min_price", "max_price", "issue"):
                    f.pop(key, None)
                period = None
            f["listing_type"] = op
        if MONTH.search(t):
            period = "month"
        elif YEAR.search(t):
            period = "year"
        if CURRENCY.search(t):
            currency_bad = True
        elif re.search(r"\b(aed|درهم)\b", t):
            currency_bad = False
        for key, pattern in TYPES.items():
            if re.search(r"\b(?:" + pattern + r")\b", t):
                f["property_type"] = key
                break
        bed = None
        minimum = False
        if re.search(r"\b(?:studio|استوديو|ستوديو)\b", t):
            bed = 0
        elif "غرفتين" in t or "غرفتان" in t:
            bed = 2
        elif "غرفة وصالة" in t:
            bed = 1
        elif m := BEDS.search(t):
            word = m.group(1)
            bed = WORDS[word] if word in WORDS else int(word)
            minimum = bool(m.group(2) or re.search(r"(at least|minimum|min |علي الاقل)", t))
        if bed is not None:
            f.pop("min_bedrooms", None)
            f.pop("bedrooms", None)
            f["min_bedrooms" if minimum else "bedrooms"] = bed
        if re.search(r"\b(?:any budget|no budget limit|بدون ميزانية)\b", t):
            f.pop("min_price", None)
            f.pop("max_price", None)
        money = prices(t)
        if money:
            for key in ("min_price", "max_price", "issue"):
                f.pop(key, None)
            f.update(money)
        if m := re.search(r"(\d{2,6})\s*(?:sq\.?\s*ft|sqft|قدم مربع)", t):
            f["min_sqft"] = int(m[1])
        amenity_map = {
            "pool": r"\b(?:pool|مسبح)\b",
            "gym": r"\b(?:gym|جيم|صالة رياضية)\b",
            "balcony": r"\b(?:balcony|شرفة)\b",
            "parking": r"\b(?:parking|موقف)\b",
            "sea view": r"\b(?:sea view|اطلالة بحرية)\b",
            "near metro": r"\b(?:near (?:the )?metro|close to metro|قريب من المترو)\b",
            "off plan": r"\b(?:off[ -]?plan|علي المخطط)\b",
            "ready": r"\b(?:ready to move|move in ready|جاهز للسكن)\b",
        }
        for key, pattern in amenity_map.items():
            if re.search(pattern, t) and key not in f.get("amenities", []):
                f.setdefault("amenities", []).append(key)
        if re.search(r"\b(unfurnished|غير مفروش\w*)\b", t):
            f["furnishing"] = "unfurnished"
        elif re.search(r"\b(furnished|مفروش\w*)\b", t):
            f["furnishing"] = "furnished"
    if excluded_city:
        f["issue"] = "city"
    elif currency_bad:
        f["issue"] = "currency"
    elif f.get("unknown_area"):
        f["issue"] = "area"
    elif f.get("listing_type") == "rent" and ("max_price" in f or "min_price" in f):
        if not period:
            f["issue"] = "period"
        elif period == "year":
            for key, mode in (("max_price", ROUND_FLOOR), ("min_price", ROUND_CEILING)):
                if key in f:
                    f[key] = float(
                        (Decimal(f[key]) / 12).quantize(Decimal(".01"), rounding=mode)
                    )
        f["budget_period"] = period
    return f
