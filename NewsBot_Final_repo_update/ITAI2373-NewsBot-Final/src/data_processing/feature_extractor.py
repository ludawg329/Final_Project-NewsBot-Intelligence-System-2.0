"""Feature extraction: TF-IDF, word counts, and hand-made market features.

Sentence embeddings live in ``src/language_models/embeddings.py``; this module covers the
classic sparse features used by topic modeling, query expansion and explanations.
"""
import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

PCT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?\s?(?:%|pct\b)", re.I)
MONEY_RE = re.compile(r"\$\s?\d[\d,.]*|\d[\d,.]*\s?(?:mln|billion|million|bn)?\s?dlrs?", re.I)


class FeatureExtractor:
    """Build TF-IDF / count matrices and simple numeric features for news text.

    Example:
        >>> fx = FeatureExtractor().fit(processed_texts)
        >>> X = fx.tfidf_transform(processed_texts)
        >>> fx.top_terms(X[0], n=5)
    """

    def __init__(self, max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.9):
        self.tfidf = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, min_df=min_df,
                                     max_df=max_df, sublinear_tf=True)
        self.counts = CountVectorizer(max_features=max_features, min_df=min_df, max_df=max_df)
        self.fitted = False

    def fit(self, processed_texts):
        """Learn the vocabularies from preprocessed texts."""
        texts = list(processed_texts)
        if not texts:
            raise ValueError("no texts to fit")
        self.tfidf.fit(texts)
        self.counts.fit(texts)
        self.fitted = True
        return self

    def tfidf_transform(self, processed_texts):
        self._check()
        return self.tfidf.transform(list(processed_texts))

    def count_transform(self, processed_texts):
        self._check()
        return self.counts.transform(list(processed_texts))

    def top_terms(self, row, n=10):
        """Highest-weighted terms of one TF-IDF row (or a dense vector)."""
        self._check()
        v = np.asarray(row.todense()).ravel() if hasattr(row, "todense") else np.asarray(row).ravel()
        names = self.tfidf.get_feature_names_out()
        idx = v.argsort()[::-1][:n]
        return [names[i] for i in idx if v[i] > 0]

    @staticmethod
    def market_features(text):
        """Counts of percentages, money amounts, numbers and words for one raw text."""
        t = str(text or "")
        words = t.split()
        return {"n_words": len(words), "n_percent": len(PCT_RE.findall(t)), "n_money": len(MONEY_RE.findall(t)),
                "n_numbers": len(re.findall(r"\d+(?:\.\d+)?", t)),
                "share_upper": round(sum(w[:1].isupper() for w in words) / max(len(words), 1), 3)}

    def _check(self):
        if not self.fitted:
            raise RuntimeError("call fit() first")
