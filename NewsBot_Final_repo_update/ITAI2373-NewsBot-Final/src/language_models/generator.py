"""Content enhancement and automatic insight generation (Module B).

``ContentEnhancer`` adds context to an article: plain-English notes on market terms it uses,
the numbers it reports, background on the entities it names (from the knowledge graph), and the
closest related articles. ``generate_insights`` writes short findings from the system's results.
All text is built from the data and a fixed glossary, so nothing is invented.
"""
import re

import numpy as np
import pandas as pd

GLOSSARY = {
    "discount rate": "the rate a central bank charges banks for short-term loans; raising it tightens credit.",
    "prime rate": "the rate banks charge their best corporate borrowers; it usually follows central-bank moves.",
    "federal funds": "the overnight rate banks charge each other in the U.S.; the Fed's main policy target.",
    "tender offer": "a public offer to buy shareholders' stock at a set price, often a takeover step.",
    "leveraged buyout": "a takeover paid for mostly with borrowed money, secured by the target's own assets.",
    "poison pill": "a defence that makes a hostile takeover more expensive for the bidder.",
    "greenmail": "buying back a raider's shares at a premium so the raider goes away.",
    "opec": "the Organization of the Petroleum Exporting Countries, which sets production quotas for members.",
    "barrels per day": "the standard unit for oil output (bpd).",
    "trade deficit": "a country imports more than it exports.",
    "tariff": "a tax on imported goods.",
    "gatt": "the General Agreement on Tariffs and Trade, the forerunner of the WTO.",
    "money supply": "the total money in an economy (M1, M2, M3); central banks watch it for inflation.",
    "dividend": "cash a company pays its shareholders from profits.",
    "shr": "per-share figure in Reuters earnings tables ('shr' = per share, 'cts' = cents).",
    "intervention": "a central bank buying or selling currency to move its exchange rate.",
    "basis point": "one hundredth of a percentage point (0.01%).",
}
_NUM = re.compile(r"(\d[\d,.]*)\s*(mln|billion|bln|pct|%|dlrs?|cts|barrels?|bpd|yen|marks?)", re.I)


class ContentEnhancer:
    """Add context and generate insights.

    Args:
        search: a ``SemanticSearchEngine`` (for related articles); optional.
        graph: a knowledge graph from ``EntityRelationshipMapper``; optional.
        entity_mapper: used to find entities in new text; optional.
    """

    def __init__(self, search=None, graph=None, entity_mapper=None):
        self.search, self.graph, self.em = search, graph, entity_mapper

    @staticmethod
    def explain_terms(text):
        t = str(text).lower()
        return {k: v for k, v in GLOSSARY.items() if re.search(rf"\b{re.escape(k)}\b", t)}

    @staticmethod
    def key_numbers(text, n=6):
        """Figures the article reports, e.g. '370 mln dlrs', '5.5 pct'."""
        return [m.group(0).strip() for m in _NUM.finditer(str(text))][:n]

    def entity_background(self, text, n=5):
        """What the knowledge graph knows about each entity: mentions and closest partners."""
        if self.graph is None or self.em is None:
            return {}
        out = {}
        for e in self.em.extract_entities(text, labels={"ORG", "PERSON", "GPE"}):
            name = e["text"]
            if name in self.graph:
                nbrs = sorted(self.graph[name].items(), key=lambda kv: -kv[1]["weight"])[:3]
                out[name] = {"type": e["label"], "articles": self.graph.nodes[name].get("mentions", 0),
                             "often_with": [nb for nb, _ in nbrs]}
            if len(out) >= n:
                break
        return out

    def enhance_article(self, article_text, k_related=3):
        """Article context: glossary notes, key numbers, entity background, related articles."""
        text = str(article_text or "")
        related = []
        if self.search is not None and text.strip():
            hits = self.search.semantic_search(text, k_related + 1)
            related = [{"title": r.title, "category": getattr(r, "category", None), "score": r.score}
                       for r in hits.itertuples() if r.score < 0.999][:k_related]
        return {"terms_explained": self.explain_terms(text), "key_numbers": self.key_numbers(text),
                "entity_background": self.entity_background(text), "related_articles": related}

    @staticmethod
    def generate_insights(df, tone_share=None, graph=None, confidence=None, topic_trends=None):
        """Plain-English findings from the computed results (tone by topic, hubs, confidence, trends)."""
        f = []
        if tone_share is not None and len(tone_share):
            for col, word in (("Bearish", "most bearish"), ("Bullish", "most bullish"), ("Neutral", "most neutral")):
                if col in tone_share:
                    c = tone_share[col].idxmax()
                    f.append(f"{c} news is the {word} ({tone_share.loc[c, col]:.0%} of its articles).")
        if graph is not None and graph.number_of_nodes():
            hub = max(graph.degree(weight="weight"), key=lambda x: x[1])[0]
            f.append(f'"{hub}" is the most connected entity in the sample.')
        if confidence is not None and len(confidence):
            conf = np.asarray(confidence)
            f.append(f"The classifier is at least 90% sure on {np.mean(conf >= .9):.0%} of new articles.")
        if topic_trends is not None and len(topic_trends) >= 2:
            cols = [c for c in topic_trends.columns if c != "n_docs"]
            half = len(topic_trends) // 2
            delta = topic_trends[cols].iloc[half:].mean() - topic_trends[cols].iloc[:half].mean()
            up, down = delta.idxmax(), delta.idxmin()
            f.append(f'The topic "{up}" grew most over the period (+{delta[up]:.1%} share); "{down}" shrank most ({delta[down]:.1%}).')
        if "category" in df and len(df):
            vc = df["category"].value_counts(normalize=True)
            f.append(f"{vc.index[0]} is the largest category ({vc.iloc[0]:.0%} of articles).")
        return f

    @staticmethod
    def detect_information_gaps(df, topic, required=("who", "how much", "when")):
        """Simple coverage check for a topic: how many articles give an amount, a date and a named actor."""
        sub = df[df["category"] == topic] if "category" in df else df
        if sub.empty:
            return {}
        t = sub["full_text"].astype(str)
        return {"articles": int(len(sub)),
                "with_amount": round(float(t.str.contains(r"\d[\d,.]*\s*(?:mln|billion|dlrs|pct|%)", case=False).mean()), 3),
                "with_date_word": round(float(t.str.contains(r"\b(?:Jan|Feb|March|April|May|June|July|Aug|Sept|Oct|Nov|Dec|Monday|Tuesday|Wednesday|Thursday|Friday)", case=False).mean()), 3),
                "with_quote": round(float(t.str.contains(r"\bsaid\b").mean()), 3)}


def insights_table(findings):
    return pd.DataFrame({"finding": findings})
