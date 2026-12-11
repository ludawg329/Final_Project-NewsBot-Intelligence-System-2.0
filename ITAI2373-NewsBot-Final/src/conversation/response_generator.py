"""Response generation and the conversational interface with memory (Module D).

``ConversationalInterface.process_query`` runs one user turn:
intent -> filters (topic, tone, time, entities) -> follow-up context -> action -> answer text.
It remembers the last filters and results, so "only the bullish ones", "summarize the first one",
"who is in these" and "export them" work as follow-ups. Multi-part questions are split and each part
is answered in order.
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .intent_classifier import IntentClassifier
from .query_processor import QueryProcessor

FOLLOW_UP = r"\b(only|those|them|these|the first|first one|that one|it|same|instead)\b"
HELP_TEXT = ('Try: "show me bearish oil news", "only the bullish ones", "summarize the first one", "who is in these", '
             '"how many interest rate articles are bearish", "how did oil tone change over time", '
             '"compare oil and trade tone", "how is Japan connected to OPEC", "export them".')


class ResponseGenerator:
    """Format results as short, readable answers."""

    @staticmethod
    def describe_filters(f):
        parts = []
        if f.get("topic"):
            parts.append(f"topic={f['topic']}")
        if f.get("tone"):
            parts.append(f"tone={f['tone']}")
        if f.get("time"):
            parts.append(f"time={f['time'][2]}")
        if f.get("entities"):
            parts.append("mentions=" + ", ".join(f["entities"]))
        return "; ".join(parts) or "none"

    def search_results(self, res, f):
        if res is None or not len(res):
            return f"No articles match ({self.describe_filters(f)}). Try fewer filters."
        lines = [f"Top matches (filters: {self.describe_filters(f)}):"]
        for i, r in enumerate(res.itertuples(), 1):
            date = f" | {pd.Timestamp(r.date):%Y-%m-%d}" if hasattr(r, "date") and pd.notna(getattr(r, "date")) else ""
            lines.append(f"{i}. [{r.category} | {getattr(r, 'tone', '?')} | {r.score}{date}] {r.title}")
        return "\n".join(lines)

    @staticmethod
    def table(title, series):
        if series is None or not len(series):
            return f"{title}: no articles match. Try fewer filters."
        return f"{title}:\n{series.to_string()}"


class ConversationalInterface:
    """Natural-language front end for NewsBot.

    Args:
        df: article table with ``category``, ``tone``, ``title``, ``full_text``, ``content`` (``date`` optional).
        search: ``SemanticSearchEngine``.
        summarizer: ``IntelligentSummarizer`` (optional).
        entity_mapper / graph: for "who is in these" and "how is X connected to Y" (optional).
        results_dir: where exports are written.
    """

    def __init__(self, df, search, summarizer=None, entity_mapper=None, graph=None, results_dir="data/results",
                 intent_classifier=None, nlp=None):
        self.df = df.reset_index(drop=True)
        self.search, self.summ, self.em, self.graph = search, summarizer, entity_mapper, graph
        self.results_dir = Path(results_dir)
        ref = pd.to_datetime(self.df["date"]).max() if "date" in self.df and self.df["date"].notna().any() else None
        self.qp = QueryProcessor(reference_date=ref, known_entities=list(graph.nodes) if graph is not None else None, nlp=nlp)
        self.intents = intent_classifier or IntentClassifier()
        self.out = ResponseGenerator()
        self.memory = {"filters": {}, "results": None, "history": []}

    # --- helpers ----------------------------------------------------------------------------
    def classify_intent(self, q):
        return self.intents.classify(q)["intent"]

    def extract_query_entities(self, q):
        return self.qp.process(q)

    def _mask(self, f):
        m = np.ones(len(self.df), bool)
        if f.get("topic"):
            m &= (self.df["category"] == f["topic"]).values
        if f.get("tone") and "tone" in self.df:
            m &= (self.df["tone"] == f["tone"]).values
        if f.get("time") and "date" in self.df:
            d = pd.to_datetime(self.df["date"])
            m &= ((d >= f["time"][0]) & (d < f["time"][1])).fillna(False).values
        for e in f.get("entities", []):
            m &= self.df["full_text"].str.contains(re.escape(e), case=False, na=False).values
        return m

    @staticmethod
    def _clean_query(q):
        q = re.sub(r"\b(show me|find|give me|look for|any|news|articles|stories|about|only|the|ones|from|this week|last week|"
                   r"this month|last month|today|positive|negative|bullish|bearish|neutral)\b", " ", q.lower())
        return re.sub(r"\s+", " ", q).strip()

    # --- main entry point -------------------------------------------------------------------
    def process_query(self, user_query):
        """Answer one user message (possibly with several parts). Returns the answer text."""
        if not isinstance(user_query, str) or not user_query.strip():
            return "Please type a question. " + HELP_TEXT
        parts = self.qp.split_parts(user_query)
        answers = [self._answer(p) for p in parts]
        self.memory["history"].append({"user": user_query, "bot": answers})
        return "\n\n".join(answers) if len(answers) > 1 else answers[0]

    ask = process_query

    def handle_follow_up(self, follow_up_query):
        return self.process_query(follow_up_query)

    def _answer(self, q):
        intent = self.classify_intent(q)
        new = self.qp.process(q)
        follow = bool(re.search(FOLLOW_UP, q.lower())) and self.memory["results"] is not None
        f = {**self.memory["filters"], **{k: v for k, v in new.items() if k != "topics"}} if follow else {k: v for k, v in new.items() if k != "topics"}
        if follow and "entities" in new and intent in ("summarize", "entities", "export"):
            f.pop("entities", None)

        if intent == "help":
            return HELP_TEXT
        if intent == "export":
            return self._export(q)
        if intent == "summarize" and self.memory["results"] is not None and (follow or not new.get("topics")):
            return self._summarize(q)
        if intent == "entities" and self.memory["results"] is not None and (follow or not new.get("topics")):
            return self._entities()
        if intent == "connect":
            return self._connect(new.get("entities", []))
        if intent == "compare":
            return self._compare(q, new)
        sub = self.df[self._mask(f)]
        if intent == "count":
            self.memory["filters"] = f
            return self.out.table(f"Articles per topic (filters: {self.out.describe_filters(f)})", sub["category"].value_counts())
        if intent == "tone":
            self.memory["filters"] = f
            return self.out.table(f"Tone mix (filters: {self.out.describe_filters(f)})", sub["tone"].value_counts(normalize=True).round(2))
        if intent == "trend":
            return self._trend(sub, f)
        query = self._clean_query(q) or q
        latest = bool(re.search(r"\b(latest|newest|most recent|recent|what's new|whats new)\b", q.lower()))
        res = self.search.semantic_search(query, k=30 if latest else 5, mask=self._mask(f))
        if latest and res is not None and len(res) and "date" in res:   # "latest ...": newest of the good matches
            res = res.sort_values("date", ascending=False, na_position="last").head(5)
        self.memory.update(filters=f, results=res)
        return self.out.search_results(res, f)

    # --- actions ----------------------------------------------------------------------------
    def _summarize(self, q):
        res = self.memory["results"]
        if self.summ is None:
            return "Summaries are not available."
        n = 1 if re.search(r"first|that one|\bit\b", q.lower()) else min(3, len(res))
        return "\n".join(f"• {r.title}: {self.summ.summarize_article(r.content, 'brief')}" for r in res.head(n).itertuples())

    def _entities(self):
        if self.em is None:
            return "Entity extraction is not available."
        c = Counter((e["text"], e["label"]) for t in self.memory["results"]["full_text"]
                    for e in self.em.extract_entities(t, labels={"ORG", "PERSON", "GPE"}))
        return "Most mentioned: " + ", ".join(f"{n} ({k})" for (n, k), _ in c.most_common(8))

    def _connect(self, ents):
        if self.graph is None or self.em is None:
            return "The entity graph is not available."
        if len(ents) < 2:
            return "Name two companies, people or places, e.g. 'how is Japan connected to OPEC'."
        r = self.em.find_entity_connections(self.graph, ents[0], ents[1])
        if not r["connected"]:
            return f"I found no link between {ents[0]} and {ents[1]} ({r['reason']})."
        if len(r["path"]) == 2:
            rel = f"; typed links: {r['relations']}" if r.get("relations") else ""
            return f"{r['path'][0]} and {r['path'][1]} appear together in {r['articles_together']} articles{rel}."
        return f"{ents[0]} connects to {ents[1]} through: " + " -> ".join(r["path"])

    def _compare(self, q, new):
        topics = new.get("topics") or []
        ents = new.get("entities") or []
        groups = [("topic", t) for t in topics[:2]] + [("entity", e) for e in ents[:2 - min(len(topics), 2)]]
        if len(groups) < 2:
            return "Tell me two things to compare, e.g. 'compare oil and trade tone'."
        rows = {}
        for kind, val in groups:
            f = {"topic": val} if kind == "topic" else {"entities": [val]}
            sub = self.df[self._mask(f)]
            vc = sub["tone"].value_counts(normalize=True)
            rows[val] = {"articles": len(sub), "Bullish": round(vc.get("Bullish", 0), 2), "Bearish": round(vc.get("Bearish", 0), 2),
                         "Neutral": round(vc.get("Neutral", 0), 2)}
        t = pd.DataFrame(rows).T
        a, b = t.index[:2]
        diff = t.loc[a, "Bearish"] - t.loc[b, "Bearish"]
        verdict = f"{a if diff > 0 else b} coverage is more bearish by {abs(diff):.0%} points." if abs(diff) >= 0.01 else "Their tone is about the same."
        return "Comparison:\n" + t.to_string() + "\n" + verdict

    def _trend(self, sub, f):
        if "date" not in sub or sub["date"].isna().all():
            return "These articles have no dates, so I can't show a trend."
        d = sub.dropna(subset=["date"]).copy()
        d["month"] = pd.to_datetime(d["date"]).dt.to_period("M").astype(str)
        t = pd.crosstab(d["month"], d["tone"])
        t["net_tone"] = ((t.get("Bullish", 0) - t.get("Bearish", 0)) / t.sum(axis=1)).round(2)
        self.memory["filters"] = f
        return self.out.table(f"Tone by month (filters: {self.out.describe_filters(f)})", t)

    def _export(self, q):
        res = self.memory["results"]
        if res is None or not len(res):
            return "Nothing to export yet. Search first, then say 'export them'."
        self.results_dir.mkdir(parents=True, exist_ok=True)
        cols = [c for c in ["doc_id", "date", "category", "tone", "score", "title"] if c in res]
        p = self.results_dir / "newsbot_export.csv"
        res[cols].to_csv(p, index=False)
        msg = f"Saved {len(res)} articles to {p}"
        if re.search(r"\bchart|plot|graph\b", q.lower()):
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 3))
            res["category"].value_counts().plot.barh(ax=ax, color="#1f4e8c", title="Exported results by topic")
            fig.tight_layout()
            cp = self.results_dir / "newsbot_export_chart.png"
            fig.savefig(cp, dpi=110)
            plt.close(fig)
            msg += f" and a chart to {cp}"
        return msg


# Short name used in the notebook
ConversationManager = ConversationalInterface
