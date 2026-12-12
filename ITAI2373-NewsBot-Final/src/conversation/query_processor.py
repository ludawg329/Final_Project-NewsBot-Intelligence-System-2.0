"""Query understanding: filters, time windows, entities and multi-part questions (Module D).

``"Show me positive tech news from this week"`` ->
``{'tone': 'Bullish', 'topic': ..., 'time': (start, end, 'this week')}``.
Time phrases are resolved against a reference date (the newest article in the collection by
default, because the Reuters archive is from 1987; with live feeds it is today).
"""
import re
from datetime import timedelta

import pandas as pd

from ..analysis.ner_extractor import normalize_entity

TOPIC_WORDS = {
    "Earnings": ["earning", "profit", "quarter", "results", "revenue"],
    "Acquisitions (M&A)": ["merger", "acquisition", "takeover", "deal", "m&a", "buyout", "acquire"],
    "Crude Oil": ["oil", "crude", "opec", "energy", "petroleum"],
    "Interest Rates": ["interest rate", "rates", "fed ", "discount rate", "prime rate", "rate hike", "rate cut"],
    "Money/FX": ["currency", "dollar", "yen", "fx", "exchange rate", "forex", "mark"],
    "Trade": ["trade", "tariff", "export", "import", "gatt"],
}
TONE_WORDS = {"Bullish": ["positive", "bullish", "good news", "upbeat", "optimistic"],
              "Bearish": ["negative", "bearish", "bad news", "downbeat", "pessimistic"],
              "Neutral": ["neutral"]}
GENERIC = {"interest", "trade", "oil", "bank", "market", "rates", "rate", "dollar", "prices", "price", "news", "energy", "money",
           "exchange", "reserve", "central", "federal", "group", "company", "government", "world", "first", "national",
           # everyday words that also show up as "entities" in modern headlines ("Latest: ...", "Breaking: ...")
           "latest", "newest", "recent", "breaking", "update", "updates", "today", "week", "daily", "live", "markets",
           "stock", "stocks", "shares", "report", "says", "what's", "whats", "more", "here", "this", "that", "watch"}
STOP_CAPS = {"Show", "Find", "Give", "Compare", "How", "What", "Who", "Which", "Summarize", "Export", "Only", "The", "News", "Any",
             "Is", "Are", "Tell", "List", "Count", "I", "Me", "Articles", "Stories", "Latest", "Newest", "Recent", "Breaking"}


class QueryProcessor:
    """Turn a question into an intent-ready structure of filters.

    Args:
        reference_date: "today" for time phrases (defaults to now; the system passes the newest
            article date so "this week" means the last week of the collection).
        known_entities: optional set of entity names (e.g. graph nodes) for lowercase matching.
        nlp: optional spaCy pipeline for entity extraction from the question.
    """

    def __init__(self, reference_date=None, known_entities=None, nlp=None):
        self.ref = pd.Timestamp(reference_date) if reference_date is not None else pd.Timestamp.now().normalize()
        self.known = {e.lower(): e for e in (known_entities or []) if e.lower() not in GENERIC and not e.lower().split()[0] in GENERIC}
        self.nlp = nlp

    def topic_filter(self, q):
        ql = " " + q.lower() + " "
        hits = [t for t, kws in TOPIC_WORDS.items() if any(k in ql for k in kws)]
        return hits

    @staticmethod
    def tone_filter(q):
        ql = q.lower()
        return next((t for t, kws in TONE_WORDS.items() if any(re.search(rf"\b{k}\b", ql) for k in kws)), None)

    def time_filter(self, q):
        """``(start, end, phrase)`` for 'today', 'this week', 'last month', 'past N days', 'since <date>'."""
        ql, ref = q.lower(), self.ref
        m = re.search(r"\b(?:past|last)\s+(\d+)\s+(day|week|month)s?\b", ql)
        if m:
            n, unit = int(m.group(1)), m.group(2)
            delta = {"day": timedelta(days=n), "week": timedelta(weeks=n), "month": timedelta(days=30 * n)}[unit]
            return ref - delta, ref + timedelta(days=1), m.group(0)
        table = [("today", ref, ref + timedelta(days=1)),
                 ("yesterday", ref - timedelta(days=1), ref),
                 ("this week", ref - timedelta(days=ref.dayofweek), ref + timedelta(days=1)),
                 ("last week", ref - timedelta(days=ref.dayofweek + 7), ref - timedelta(days=ref.dayofweek)),
                 ("this month", ref.replace(day=1), ref + timedelta(days=1)),
                 ("last month", (ref.replace(day=1) - timedelta(days=1)).replace(day=1), ref.replace(day=1))]
        for phrase, a, b in table:
            if phrase in ql:
                return a, b, phrase
        m = re.search(r"\bsince\s+(\d{4}-\d{2}-\d{2}|[a-z]+ \d{1,2},? \d{4})", ql)
        if m:
            start = pd.to_datetime(m.group(1), errors="coerce")
            if pd.notna(start):
                return start, ref + timedelta(days=1), m.group(0)
        return None

    def entity_filter(self, q):
        ents = []
        if self.nlp is not None:
            ents = [normalize_entity(e.text) for e in self.nlp(q).ents if e.label_ in ("ORG", "GPE", "PERSON", "NORP")]
        if not ents:
            for w in re.findall(r"\b[A-Z][A-Za-z&.]+(?:\s+[A-Z][A-Za-z&.]+)*", q):
                words = w.split()                     # "Latest Tesla" -> "Tesla"
                while words and (words[0] in STOP_CAPS or words[0].lower() in GENERIC):
                    words.pop(0)
                w = " ".join(words)
                if w and w not in STOP_CAPS and w.lower() not in GENERIC:
                    ents.append(normalize_entity(w))
        ql = q.lower()
        ents += [v for k, v in self.known.items() if len(k) > 3 and re.search(rf"\b{re.escape(k)}\b", ql)]
        return list(dict.fromkeys(e for e in ents if e and e not in STOP_CAPS))

    @staticmethod
    def split_parts(q):
        """Split a multi-part question ('..., and also ...', '...; ...', '... then ...')."""
        parts = re.split(r"\s*(?:;|\band also\b|\bthen\b|\balso\b|\?\s+(?=\w))\s*", q.strip(), flags=re.I)
        return [p.strip(" ?") for p in parts if p and len(p.split()) >= 2] or [q.strip()]

    def process(self, q):
        """All filters for one question part."""
        topics = self.topic_filter(q)
        out = {"topics": topics}
        if len(topics) == 1:
            out["topic"] = topics[0]
        tone = self.tone_filter(q)
        if tone:
            out["tone"] = tone
        t = self.time_filter(q)
        if t:
            out["time"] = t
        ents = self.entity_filter(q)
        if ents:
            out["entities"] = ents
        return out
