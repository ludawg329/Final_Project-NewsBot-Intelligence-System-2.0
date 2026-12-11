"""Market tone (Bullish / Bearish / Neutral) with emotions and tracking over time.

The tone model is the midterm's: TF-IDF + logistic regression trained on Financial PhraseBank
(sentences labeled by finance experts, 66% agreement subset). If the download fails it falls back to
VADER (NLTK), and if NLTK is missing too, to a small finance word list, so the system always runs.
New in 2.0: per-label confidence, finance emotion scores, tone over time and anomaly detection.
"""
import io
import logging
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .._compat import optional_import, warn_once

log = logging.getLogger("newsbot2")
FPB_URL = "https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip"

EMOTION_LEX = {
    "fear": ["fear", "panic", "crash", "plunge", "selloff", "recession", "default", "risk", "worry", "slump", "tumble"],
    "greed": ["rally", "surge", "soar", "record", "beat", "boom", "jump", "upgrade", "bull", "gain"],
    "uncertainty": ["may", "could", "uncertain", "volatile", "volatility", "unclear", "probe", "investigation", "delay"],
    "trust": ["guidance", "reaffirm", "stable", "dividend", "approve", "approved", "agreement"],
}
_POS = {"rise", "rose", "gain", "gains", "up", "higher", "increase", "increased", "profit", "record", "beat", "strong", "growth", "improve", "surge", "rally"}
_NEG = {"fall", "fell", "drop", "dropped", "down", "lower", "decrease", "loss", "losses", "weak", "decline", "declined", "cut", "plunge", "deficit", "slump"}


def load_phrasebank(timeout=60):
    """Download Financial PhraseBank (66% agreement) as a DataFrame with ``text`` and ``tone``."""
    raw = urllib.request.urlopen(FPB_URL, timeout=timeout).read()
    z = zipfile.ZipFile(io.BytesIO(raw))
    lines = z.read("FinancialPhraseBank-v1.0/Sentences_66Agree.txt").decode("latin-1").splitlines()
    s = pd.DataFrame([l.rsplit("@", 1) for l in lines if "@" in l], columns=["text", "label"])
    s["tone"] = s.label.str.strip().map({"negative": "Bearish", "positive": "Bullish", "neutral": "Neutral"})
    return s.dropna().drop_duplicates("text")[["text", "tone"]].reset_index(drop=True)


class SentimentEvolutionTracker:
    """Bullish/Bearish/Neutral tone with confidence, emotions, trends and anomalies.

    Args:
        preprocessor: callable used inside the TF-IDF model (the shared ``TextPreprocessor``).
        training_data: optional DataFrame with ``text``/``tone``; downloads PhraseBank when None.
        download: set False to skip the download (uses VADER / word-list fallback).
    """

    def __init__(self, preprocessor=None, training_data=None, download=True, random_state=42):
        self.model = None
        self.accuracy = self.vader_accuracy = None
        self.backend = "wordlist"
        self._vader = None
        nltk = optional_import("nltk")
        if nltk is not None:
            try:
                from nltk.sentiment import SentimentIntensityAnalyzer
                try:
                    self._vader = SentimentIntensityAnalyzer()
                except LookupError:
                    nltk.download("vader_lexicon", quiet=True)
                    self._vader = SentimentIntensityAnalyzer()
                self.backend = "vader"
            except Exception:
                self._vader = None
        data = training_data
        if data is None and download:
            try:
                data = load_phrasebank()
            except Exception as e:
                warn_once("fpb", "Financial PhraseBank unavailable (%s); tone falls back to %s", e, self.backend)
        if data is not None and len(data) >= 30:
            tr, te = train_test_split(data, test_size=0.2, random_state=random_state, stratify=data.tone)
            self.model = Pipeline([("tfidf", TfidfVectorizer(preprocessor=preprocessor, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                                   ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]).fit(tr.text, tr.tone)
            self.accuracy = accuracy_score(te.tone, self.model.predict(te.text))
            self.vader_accuracy = accuracy_score(te.tone, self._rule_labels(te.text.tolist()))
            self.backend = "phrasebank-logreg"

    # --- fallback labels ---------------------------------------------------------------------
    def _rule_score(self, text):
        if self._vader is not None:
            return self._vader.polarity_scores(str(text))["compound"]
        toks = str(text).lower().split()
        p, n = sum(t in _POS for t in toks), sum(t in _NEG for t in toks)
        return 0.0 if p + n == 0 else (p - n) / (p + n)

    def _rule_labels(self, texts):
        return ["Bullish" if c >= 0.05 else "Bearish" if c <= -0.05 else "Neutral" for c in map(self._rule_score, texts)]

    # --- public API ---------------------------------------------------------------------------
    def predict(self, texts):
        """Tone labels for a list of texts."""
        texts = [str(t) for t in texts]
        return list(self.model.predict(texts)) if self.model is not None else self._rule_labels(texts)

    @staticmethod
    def emotion_scores(text):
        """Share of words that signal fear / greed / uncertainty / trust."""
        toks = str(text).lower().split()
        n = max(len(toks), 1)
        return {e: round(sum(t.strip(".,;:") in ws for t in toks) / n, 4) for e, ws in EMOTION_LEX.items()}

    def analyze_sentiment(self, article_text):
        """Tone, confidence, emotions and the sentences that drive the tone."""
        text = str(article_text or "")
        if not text.strip():
            return {"tone": "Neutral", "confidence": 0.0, "emotions": self.emotion_scores(""), "drivers": []}
        if self.model is not None:
            p = self.model.predict_proba([text])[0]
            tone, conf = self.model.classes_[p.argmax()], float(p.max())
        else:
            score = self._rule_score(text)
            tone, conf = self._rule_labels([text])[0], min(1.0, 0.5 + abs(score) / 2)
        import re
        sents = [s for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) > 3][:30]
        drivers = []
        if sents and tone != "Neutral":
            labs = self.predict(sents)
            drivers = [s for s, l in zip(sents, labs) if l == tone][:2]
        return {"tone": tone, "confidence": round(conf, 3), "emotions": self.emotion_scores(text), "drivers": drivers}

    def track_sentiment_over_time(self, df, date_col="date", tone_col="tone", freq="W", group_col=None):
        """Share of Bullish/Bearish/Neutral per period (optionally per topic) plus a net-tone index.

        ``net_tone`` = Bullish share minus Bearish share, from -1 (all bearish) to +1 (all bullish).
        """
        d = df.dropna(subset=[date_col]).copy()
        if d.empty:
            return pd.DataFrame()
        if tone_col not in d:
            d[tone_col] = self.predict(d["full_text"] if "full_text" in d else d["title"])
        d["period"] = pd.to_datetime(d[date_col]).dt.to_period(freq).dt.start_time
        keys = ["period"] + ([group_col] if group_col else [])
        out = pd.crosstab([d[k] for k in keys], d[tone_col], normalize="index")
        for c in ("Bullish", "Bearish", "Neutral"):
            if c not in out:
                out[c] = 0.0
        out["n_docs"] = d.groupby(keys).size()
        out["net_tone"] = out["Bullish"] - out["Bearish"]
        return out.round(3)

    @staticmethod
    def detect_sentiment_anomalies(timeline, col="net_tone", z=2.0, min_docs=3):
        """Periods whose net tone is more than ``z`` standard deviations from the mean."""
        if timeline is None or len(timeline) < 4 or col not in timeline:
            return pd.DataFrame()
        t = timeline[timeline.get("n_docs", min_docs) >= min_docs] if "n_docs" in timeline else timeline
        mu, sd = t[col].mean(), t[col].std()
        if not sd or np.isnan(sd):
            return pd.DataFrame()
        res = t.assign(z_score=((t[col] - mu) / sd).round(2))
        return res[res.z_score.abs() >= z]


# Shorter name used in the notebook
ToneAnalyzer = SentimentEvolutionTracker
