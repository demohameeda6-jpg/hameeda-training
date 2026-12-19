from datetime import datetime, timedelta, timezone

from gulf.features import INTENTS, LEADS
from gulf.neural.spans import ENTITIES


def cases(count=960, offset=0):
    for i in range(offset, offset + count):
        intent = INTENTS[i % len(INTENTS)]
        lead = LEADS[i % len(LEADS)]
        marker = "field" + chr(97 + i % len(ENTITIES))
        yield {
            "owner": 33,
            "channel": "web",
            "at": (
                datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=i)
            ).isoformat(),
            "source": "human",
            "approved": True,
            "group": f"test_{i}",
            "turns": [f"{marker} {intent} {lead} token{i}"],
            "intent": intent,
            "lead": lead,
            "spans": [{"start": 0, "end": len(marker), "type": ENTITIES[i % len(ENTITIES)]}],
        }
