"""Intent classification for user questions (Module D).

Hybrid design: high-precision regex rules decide clear cases ("export", "help"); everything else
goes to a small trained model (character n-gram TF-IDF + logistic regression on example queries),
which handles wording the rules never saw. ``classify`` reports which path decided and how sure it is.
"""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

INTENTS = ["search", "summarize", "tone", "count", "entities", "trend", "compare", "connect", "export", "help"]

RULES = [
    ("help", r"^\s*(help|what can you do|how do i use)\b"),
    ("export", r"^\s*(export|download|save)\b|\b(to|as) (a )?(csv|chart|report|file)\b"),
    ("connect", r"\b(how (is|are)|what links?|connection between|connected)\b.*\b(and|to|with)\b"),
    ("compare", r"\b(compare|versus|vs\.?|difference between)\b"),
    ("trend", r"\b(trend|over time|evolv|changed?|by (week|month|day)|timeline)\w*"),
    ("summarize", r"\b(summar|sum up|tl;?dr|brief me|recap|condense|gist|shorten|in short|key points)\w*"),
    ("count", r"\b(how many|count|number of|breakdown|distribution)\b"),
    ("tone", r"\b(tone|sentiment|mood|bullish or bearish|feel|optimistic|pessimistic|upbeat|gloomy|positive or negative)\b"),
    ("entities", r"\b(who|which (companies|firms|people|countries)|entities|names|list the people|organi[sz]ations)\b"),
    ("search", r"^\s*(only|just)\b.*\b(ones?|articles|stories|news|items)\b"),   # "only the bearish ones": narrow the last search
]

EXAMPLES = {
    "search": ["show me bearish oil news", "find articles about the yen", "news about japan and trade", "any stories on opec",
               "give me positive earnings news", "latest interest rate articles", "articles mentioning chevron", "look for mergers in banking",
               "what is happening with crude prices", "stories about the trade deficit", "positive tech news from this week",
               "fed rate news", "dollar news last month", "I want acquisition news"],
    "summarize": ["summarize the first one", "give me a summary", "sum up these articles", "what do they say in short",
                  "brief me on these", "tldr", "short version please", "recap the oil stories", "key points of that article"],
    "tone": ["what is the tone of oil news", "is the mood bullish or bearish", "sentiment of earnings articles",
             "how positive is the trade coverage", "are these mostly negative", "how do markets feel about rates"],
    "count": ["how many articles per topic", "count the bearish ones", "number of acquisition stories", "breakdown by category",
              "distribution of tone", "how many oil articles are there"],
    "entities": ["who is in these", "which companies are mentioned", "who are the main players", "list the people named",
                 "what organizations appear", "names in these stories"],
    "trend": ["how did oil tone change over time", "topic trends by week", "show the timeline of rate news",
              "has sentiment evolved", "what changed this month", "trend of trade coverage"],
    "compare": ["compare oil and trade tone", "earnings versus acquisitions", "difference between yen and dollar coverage",
                "oil vs interest rates", "compare japan and opec"],
    "connect": ["how is japan connected to opec", "what links the fed and the dollar", "connection between chevron and gulf",
                "how are opec and saudi arabia related"],
    "export": ["export them", "save these to csv", "download the results", "export a chart", "save a report"],
    "help": ["help", "what can you do", "how do i use this", "what questions can I ask"],
}


class IntentClassifier:
    """Rules first, then a trained model.

    Example:
        >>> IntentClassifier().classify("How many oil articles are bearish?")
        {'intent': 'count', 'confidence': 1.0, 'source': 'rule'}
    """

    def __init__(self, examples=None, min_model_conf=0.30):
        self.examples = examples or EXAMPLES
        self.min_conf = min_model_conf
        X = [q for qs in self.examples.values() for q in qs]
        y = [i for i, qs in self.examples.items() for _ in qs]
        self.model = Pipeline([
            ("f", FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                                ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True))])),
            ("clf", LogisticRegression(C=10, max_iter=2000)),
        ]).fit(X, y)

    def classify(self, query):
        """``{'intent', 'confidence', 'source'}`` for one query ('rule' or 'model')."""
        q = str(query or "").lower().strip()
        if not q:
            return {"intent": "help", "confidence": 1.0, "source": "empty"}
        for name, pat in RULES:
            if re.search(pat, q):
                return {"intent": name, "confidence": 1.0, "source": "rule"}
        p = self.model.predict_proba([q])[0]
        i = p.argmax()
        intent = self.model.classes_[i] if p[i] >= self.min_conf else "search"
        return {"intent": intent, "confidence": round(float(p[i]), 3), "source": "model"}

    def __call__(self, query):
        return self.classify(query)["intent"]
