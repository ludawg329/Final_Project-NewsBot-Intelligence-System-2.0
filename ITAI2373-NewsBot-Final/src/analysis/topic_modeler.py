"""Topic discovery with LDA and NMF (Module A).

* LDA works on word counts and models each article as a mix of topics.
* NMF works on TF-IDF weights and usually gives sharper topics.

Beyond fitting, the engine scores topic quality (UMass coherence and diversity), helps choose the
number of topics, tracks topic shares over time, compares topics to known labels (purity), and
draws static or interactive charts.
"""
import logging

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

log = logging.getLogger("newsbot2")


class TopicModeler:
    """LDA or NMF topic model with quality metrics, trends and visualization.

    Args:
        n_topics: number of topics.
        method: ``'lda'`` or ``'nmf'``.
        max_df, min_df, max_features: vocabulary settings.

    Example:
        >>> tm = TopicModeler(8, 'nmf'); W = tm.fit_transform(processed_texts)
        >>> tm.get_topic_words(0)
    """

    def __init__(self, n_topics=8, method="nmf", max_df=0.5, min_df=5, max_features=5000, random_state=42):
        if method not in ("lda", "nmf"):
            raise ValueError("method must be 'lda' or 'nmf'")
        self.n_topics, self.method, self.random_state = n_topics, method, random_state
        vec_cls = CountVectorizer if method == "lda" else TfidfVectorizer
        self.vectorizer = vec_cls(max_df=max_df, min_df=min_df, max_features=max_features)
        self.model = (LatentDirichletAllocation(n_components=n_topics, learning_method="batch", max_iter=20, random_state=random_state)
                      if method == "lda" else NMF(n_components=n_topics, init="nndsvda", max_iter=400, random_state=random_state))
        self.doc_topic_ = None
        self._X = None

    @staticmethod
    def _normalize(W):
        return W / np.clip(W.sum(1, keepdims=True), 1e-12, None)

    def fit_transform(self, documents):
        """Train the topic model and return the article-by-topic share matrix (rows sum to 1)."""
        docs = [d for d in documents]
        if len(docs) < self.n_topics:
            raise ValueError("need at least as many documents as topics")
        self._X = self.vectorizer.fit_transform(docs)
        self.doc_topic_ = self._normalize(self.model.fit_transform(self._X))
        return self.doc_topic_

    def transform(self, documents):
        """Topic shares for new documents."""
        return self._normalize(self.model.transform(self.vectorizer.transform(list(documents))))

    def get_article_topics(self, article_text, top=3):
        """``[(topic_id, share, label), ...]`` for one preprocessed article."""
        w = self.transform([article_text])[0]
        return [(int(k), round(float(w[k]), 3), self.topic_label(k)) for k in w.argsort()[::-1][:top]]

    def get_topic_words(self, topic_id, n_words=10):
        terms = self.vectorizer.get_feature_names_out()
        return [terms[i] for i in self.model.components_[topic_id].argsort()[::-1][:n_words]]

    def topic_label(self, topic_id, n=3):
        return " / ".join(self.get_topic_words(topic_id, n))

    def topics_table(self, n_words=8):
        """One row per topic: id, label, top words, share of articles where it is the main topic."""
        main = self.doc_topic_.argmax(1) if self.doc_topic_ is not None else np.array([])
        return pd.DataFrame([{"topic": k, "label": self.topic_label(k), "top_words": ", ".join(self.get_topic_words(k, n_words)),
                              "main_topic_share": round(float(np.mean(main == k)), 3) if len(main) else None}
                             for k in range(self.n_topics)])

    # --- quality ----------------------------------------------------------------------------
    def coherence_umass(self, n_words=10):
        """Mean UMass coherence over topics (closer to 0 is better), from document co-occurrence."""
        if self._X is None:
            raise RuntimeError("fit first")
        B = (self._X > 0).astype(np.float64).tocsc()
        vocab = {t: i for i, t in enumerate(self.vectorizer.get_feature_names_out())}
        scores = []
        for k in range(self.n_topics):
            ids = [vocab[w] for w in self.get_topic_words(k, n_words)]
            s = 0.0
            for i in range(1, len(ids)):
                for j in range(i):
                    co = B[:, ids[i]].multiply(B[:, ids[j]]).sum()
                    s += np.log((co + 1.0) / max(B[:, ids[j]].sum(), 1.0))
            scores.append(s / max(len(ids) * (len(ids) - 1) / 2, 1))
        return float(np.mean(scores))

    def diversity(self, n_words=10):
        """Share of unique words across all topics' top words (1.0 = no overlap)."""
        words = [w for k in range(self.n_topics) for w in self.get_topic_words(k, n_words)]
        return len(set(words)) / max(len(words), 1)

    @classmethod
    def choose_n_topics(cls, documents, candidates=(6, 8, 10, 12), method="nmf", **kw):
        """Fit one model per candidate and report coherence and diversity to pick ``n_topics``."""
        rows = []
        for n in candidates:
            tm = cls(n, method, **kw)
            tm.fit_transform(documents)
            rows.append({"n_topics": n, "coherence_umass": round(tm.coherence_umass(), 3), "diversity": round(tm.diversity(), 3)})
        return pd.DataFrame(rows)

    def purity(self, labels):
        """Share of articles whose main topic's most common real label matches their own label."""
        ct = pd.crosstab(self.doc_topic_.argmax(1), np.asarray(labels))
        return float(ct.max(axis=1).sum() / ct.values.sum())

    # --- time -------------------------------------------------------------------------------
    def track_topic_trends(self, dates, freq="W", min_docs=5):
        """Average topic share per period (``freq`` 'D', 'W', 'M') for dated articles.

        Returns a DataFrame indexed by period with one column per topic label, plus ``n_docs``.
        Periods with fewer than ``min_docs`` articles are dropped as too noisy.
        """
        if self.doc_topic_ is None:
            raise RuntimeError("fit first")
        d = pd.to_datetime(pd.Series(list(dates)), errors="coerce")
        ok = d.notna().values
        if not ok.any():
            return pd.DataFrame()
        T = pd.DataFrame(self.doc_topic_[ok], columns=[self.topic_label(k) for k in range(self.n_topics)])
        T["period"] = d[ok].dt.to_period(freq).dt.start_time.values
        g = T.groupby("period")
        out = g.mean()
        out["n_docs"] = g.size()
        return out[out.n_docs >= min_docs]

    @staticmethod
    def emerging_topics(trends, top=3):
        """Topics whose share rose most between the first and last half of the timeline."""
        if trends is None or len(trends) < 2:
            return []
        cols = [c for c in trends.columns if c != "n_docs"]
        half = len(trends) // 2
        delta = trends[cols].iloc[half:].mean() - trends[cols].iloc[:half].mean()
        return [(c, round(float(v), 3)) for c, v in delta.sort_values(ascending=False).head(top).items()]

    # --- charts -----------------------------------------------------------------------------
    def visualize_topics(self, path=None, n_words=8):
        """Interactive bar chart of topic words (plotly HTML if installed, else matplotlib).

        Returns the figure; writes HTML/PNG to ``path`` when given.
        """
        rows = [(f"T{k}: {self.topic_label(k, 2)}", w, float(self.model.components_[k][i]))
                for k in range(self.n_topics)
                for w, i in [(self.vectorizer.get_feature_names_out()[i], i) for i in self.model.components_[k].argsort()[::-1][:n_words]]]
        df = pd.DataFrame(rows, columns=["topic", "word", "weight"])
        try:
            import plotly.express as px
            fig = px.bar(df, x="weight", y="word", facet_col="topic", facet_col_wrap=4, orientation="h", height=250 * ((self.n_topics + 3) // 4),
                         title=f"{self.method.upper()} topics: top words")
            fig.update_yaxes(matches=None, showticklabels=True)
            if path:
                fig.write_html(str(path))
            return fig
        except ImportError:
            import matplotlib.pyplot as plt
            cols = 4
            fig, axes = plt.subplots((self.n_topics + cols - 1) // cols, cols, figsize=(14, 3 * ((self.n_topics + cols - 1) // cols)))
            for ax, (t, g) in zip(np.ravel(axes), df.groupby("topic", sort=False)):
                ax.barh(g.word[::-1], g.weight[::-1], color="#1f4e8c")
                ax.set_title(t, fontsize=9)
            for ax in np.ravel(axes)[self.n_topics:]:
                ax.axis("off")
            fig.suptitle(f"{self.method.upper()} topics: top words")
            fig.tight_layout()
            if path:
                from pathlib import Path
                p = Path(path)
                fig.savefig(p.with_suffix(".png") if p.suffix.lower() in (".html", ".htm") else p, dpi=110)
            return fig


# Name used in the course guidance notebook
TopicDiscoveryEngine = TopicModeler
