"""Enhanced classification with confidence scoring (builds on the midterm topic model).

Level 1: the midterm's best model (mpnet sentence vectors -> logistic regression) predicts one of the
six Reuters market topics, now with a calibrated-style confidence score, runner-up alternatives and
a review flag for anything under ``low_confidence``.
Level 2: keyword rules add market themes (Fed/rates, energy, deal terms, currency, trade policy) on
top of the topic, so one article can carry several labels.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

THEMES = {
    "Fed / rates": ["federal reserve", "fed ", "discount rate", "prime rate", "interest rate", "central bank"],
    "Energy": ["oil", "opec", "crude", "barrel", "gas "],
    "Deal terms": ["tender offer", "merger", "acquire", "buyout", "stake"],
    "Currency": ["dollar", "yen", "mark ", "currency", "exchange rate"],
    "Trade policy": ["tariff", "export", "import", "trade deficit", "gatt"],
}


class AdvancedNewsClassifier:
    """Two-level news classifier with confidence scores and explanations.

    Works on meaning vectors. Pass an ``Embedder`` to classify raw text directly.

    Example:
        >>> clf = AdvancedNewsClassifier(embedder=emb).train(X_train, y_train)
        >>> clf.predict_with_confidence("The Fed raised the discount rate")
        {'topic': 'Interest Rates', 'confidence': 0.97, 'review': False, 'alternatives': [...], 'themes': [...]}
    """

    def __init__(self, embedder=None, low_confidence=0.60, C=10, random_state=42):
        self.embedder = embedder
        self.low = low_confidence
        self.model = LogisticRegression(C=C, max_iter=3000, random_state=random_state)
        self._train_X = self._train_y = self._train_titles = None

    # --- training -------------------------------------------------------------------------
    def train(self, X, y, titles=None):
        """Fit on vectors ``X`` (n, d) and labels ``y``. ``titles`` enable nearest-example explanations."""
        X = np.asarray(X)
        if len(X) != len(y):
            raise ValueError("X and y have different lengths")
        if len(set(y)) < 2:
            raise ValueError("need at least two classes")
        self.model.fit(X, y)
        self._train_X, self._train_y = X, np.asarray(y)
        self._train_titles = list(titles) if titles is not None else None
        return self

    fit = train

    @property
    def classes_(self):
        return self.model.classes_

    # --- prediction -----------------------------------------------------------------------
    def _vectors(self, X_or_texts):
        if isinstance(X_or_texts, str):
            X_or_texts = [X_or_texts]
        if len(X_or_texts) and isinstance(X_or_texts[0], str):
            if self.embedder is None:
                raise ValueError("pass vectors, or create the classifier with an embedder to use raw text")
            return self.embedder.encode(list(X_or_texts))
        return np.asarray(X_or_texts)

    def predict_proba(self, X_or_texts):
        return self.model.predict_proba(self._vectors(X_or_texts))

    def predict(self, X_or_texts, n_alternatives=2):
        """Return one dict per item: topic, confidence, review flag and runner-up topics."""
        P = self.predict_proba(X_or_texts)
        out = []
        for p in P:
            order = p.argsort()[::-1]
            out.append({"topic": self.model.classes_[order[0]], "confidence": round(float(p[order[0]]), 3),
                        "review": bool(p[order[0]] < self.low),
                        "alternatives": [(self.model.classes_[i], round(float(p[i]), 3)) for i in order[1:1 + n_alternatives]]})
        return out

    def predict_with_confidence(self, article_text):
        """Full two-level label for one raw article text."""
        res = self.predict([article_text])[0]
        res["themes"] = self.themes(article_text)
        return res

    @staticmethod
    def themes(text):
        """Level-2 market themes found by keyword rules (an article can have several)."""
        t = " " + str(text).lower() + " "
        return [k for k, kws in THEMES.items() if any(w in t for w in kws)]

    def explain_prediction(self, article_text, k=3):
        """Explain a label with the most similar training articles and their labels."""
        if self._train_X is None:
            raise RuntimeError("train() first")
        v = self._vectors([article_text])[0]
        sims = self._train_X @ v
        idx = sims.argsort()[::-1][:k]
        pred = self.predict_with_confidence(article_text)
        return {**pred, "similar_training_articles": [
            {"label": self._train_y[i], "similarity": round(float(sims[i]), 3),
             "title": self._train_titles[i] if self._train_titles else None} for i in idx]}
