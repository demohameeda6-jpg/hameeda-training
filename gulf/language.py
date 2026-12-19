import re
import unicodedata

TRANSLATE = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬أإآى’", "01234567890123456789.,اااي'")
ARABIC = re.compile("[\u0621-\u064a]")
OPTOUT = re.compile(
    r"\b(?:stop(?:\s+(?:texting|messaging|calling|sending|contacting)(?: me)?)?|unsubscribe|remove me|wrong number|not interested|no more messages|do not contact|don'?t (?:call|text|contact|message)|leave me alone|no thanks|band karo|message mat (?:karna|karo)|غير مهتم|لا تتواصل|لا ترسل|الغاء الاشتراك|توقف)\b"
)
UNITS = re.compile(r"\b\d+(?:\.\d+)?\s*(?:k|m|mn|million|thousand|مليون|الف|lakh|crore)\b")
SIGNALS = [
    r"\b(?:buy|purchase|sale|own|kharid\w*|شراء|للبيع|اشتري)\b",
    r"\b(?:rent\w*|lease|kiraye|للايجار|ايجار|استاجر)\b",
    r"\b(?:villa|apartment|flat|house|townhouse|studio|penthouse|plot|office|شقه|شقة|فيلا|استوديو|unit)\b",
    r"\b(?:viewing|visit|tour|inspect|dekhna|معاينة|زياره|زيارة|اشوف)\b",
    r"\b(?:schedule|book|arrange|reserve|sign|deposit|offer|pay|cash|احجز|حجز|ادفع|عربون|finalise)\b",
    r"\b(?:tomorrow|today|urgent|immediately|asap|now|this week|aaj|kal|فورا|اليوم|بكره|غدا|الان)\b",
    r"\b(?:exploring|browse|browsing|curious|later|maybe|next year|not ready|just looking|فقط|لاحقا)\b",
    r"\b(?:ready|pre.?approved|confirmed|approved|serious|proof of funds|جاهز|موافقه)\b",
    r"\b(?:agent|call|phone|whatsapp|contact|broker|ka number|وسيط|اتصل|تواصل)\b",
    r"\b(?:price|cost|details|photos|available|availability|info|سعر|بكم|تفاصيل|متاح)\b",
    r"\b(?:budget|aed|درهم|ميزانيتي|\d+\s*(?:m|k|million|مليون|الف))\b",
    r"\b(?:\d+\s*(?:br|bed\w*|bhk|غرف)|studio|غرفتين|استوديو)\b",
    r"\b(?:not now|not ready|not yet|no rush|no hurry|not looking|لا اريد)\b",
    r"\b(?:hi|hello|salam|مرحبا|سلام|hey|thanks|ok|شكرا)\b",
]
RX = tuple(re.compile(x) for x in SIGNALS)


def norm(text):
    text = unicodedata.normalize("NFKC", str(text)[:4096]).translate(TRANSLATE).casefold()
    text = re.sub(r"[\u064B-\u065F\u0640\u200B-\u200F\u202A-\u202E]", "", text)
    return " ".join(text.split())


def opted_out(text):
    text = norm(text)
    text = re.sub(r"\b(?:bus|metro|tram) stop\b|\bstop (?:by|at|near)\b", "", text)
    return bool(OPTOUT.search(text))


def redact(text):
    text = re.sub(r"(?i)https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+|(?<!\w)@\w+", " ", text)
    text = re.sub(r"(?<!\w)(?:\+?\d[\s().-]?){9,16}(?!\w)", " ", text)
    return " ".join(text.split())


def user_turns(history):
    rows = []
    for row in (history or [])[-24:]:
        if row.get("role") != "user":
            continue
        text = str(row.get("content") or "")[-3000:]
        text = re.sub(
            r"^\[(?:Customer wrote again|Earlier in this conversation).*?\]\s*",
            "",
            text,
        )
        for part in text.splitlines():
            if part.strip():
                rows.append(part.strip()[:1200])
    return rows[-8:]
