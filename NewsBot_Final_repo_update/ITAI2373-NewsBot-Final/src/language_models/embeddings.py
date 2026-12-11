"""Semantic embeddings and search by meaning.

``Embedder`` turns text into unit-length meaning vectors with the mpnet sentence-transformer
(the midterm's best model) and caches them by MD5 so the 1,703 Reuters articles are never
re-encoded. Without sentence-transformers it falls back to TF-IDF + truncated SVD (LSA), which is
weaker but keeps every module runnable (used by the unit tests).

``SemanticSearchEngine`` ranks articles by cosine similarity, supports filter masks, query
expansion, "more like this" and clustering of similar content.
"""
import hashlib
import logging
from pathlib import Path

import numpy as np

from .._compat import optional_import, warn_once

log = logging.getLogger("newsbot2")


def md5(text):
    return hashlib.md5(str(text).encode("utf-8")).hexdigest()


class Embedder:
    """Encode texts as L2-normalized vectors (mpnet if available, LSA fallback otherwise).

    Args:
        model_name: sentence-transformers model id.
        cache_path: ``.npz`` file with ``keys`` (MD5 of text) and ``vecs`` (precomputed vectors).
        fallback_corpus: texts used to fit the LSA fallback when mpnet is unavailable.
        force_fallback: skip sentence-transformers (fast tests).
    """

    def __init__(self, model_name="sentence-transformers/all-mpnet-base-v2", cache_path=None,
                 fallback_corpus=None, force_fallback=False, max_seq_length=256):
        self.model_name, self.cache_path = model_name, Path(cache_path) if cache_path else None
        self.cache, self.model, self.lsa = {}, None, None
        st = None if force_fallback else optional_import("sentence_transformers")
        if st is not None:
            try:
                self.model = st.SentenceTransformer(model_name, device="cpu")
                self.model.max_seq_length = max_seq_length
            except Exception as e:  # offline, blocked download, ...
                warn_once("st-load", "Could not load %s (%s); using the LSA fallback", model_name, e)
        elif not force_fallback:
            warn_once("st", "sentence-transformers not installed; using the LSA fallback")
        if self.model is not None and self.cache_path and self.cache_path.exists():
            z = np.load(self.cache_path)
            self.cache = dict(zip(z["keys"], z["vecs"]))
        if self.model is None:
            self._fit_lsa(fallback_corpus or [])

    @property
    def backend(self):
        return "mpnet" if self.model is not None else "lsa-fallback"

    def _fit_lsa(self, corpus):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        corpus = [c for c in corpus if isinstance(c, str) and c.strip()] or ["news market price rate oil trade"]
        self._tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=1, max_features=20000).fit(corpus)
        X = self._tfidf.transform(corpus)
        k = max(2, min(128, X.shape[1] - 1, X.shape[0] - 1)) if X.shape[0] > 2 else 2
        self.lsa = TruncatedSVD(n_components=k, random_state=42).fit(X) if X.shape[1] > k else None

    def refit_fallback(self, corpus):
        """Re-fit the LSA fallback on a new corpus (no effect when mpnet is loaded)."""
        if self.model is None:
            self._fit_lsa(corpus)
        return self

    def encode(self, texts, batch_size=32):
        """Return an ``(n, d)`` array of unit vectors for ``texts``."""
        texts = ["" if t is None else str(t) for t in texts]
        if not texts:
            return np.zeros((0, 1))
        if self.model is not None:
            todo = list(dict.fromkeys(t for t in texts if md5(t) not in self.cache))
            if todo:
                vecs = self.model.encode(todo, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
                self.cache.update({md5(t): v for t, v in zip(todo, vecs)})
            return np.vstack([self.cache[md5(t)] for t in texts]).astype(np.float32)
        X = self._tfidf.transform(texts)
        V = self.lsa.transform(X) if self.lsa is not None else X.toarray()
        n = np.linalg.norm(V, axis=1, keepdims=True)
        return (V / np.clip(n, 1e-12, None)).astype(np.float32)

    def save_cache(self, path=None):
        """Write the vector cache to ``.npz`` (only meaningful for the mpnet backend)."""
        p = Path(path or self.cache_path)
        if self.cache:
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p, keys=np.array(list(self.cache)), vecs=np.vstack(list(self.cache.values())).astype(np.float32))
        return p


class SemanticSearchEngine:
    """Search articles by meaning instead of exact keywords.

    Args:
        df: article table (needs ``title``, ``full_text``; ``processed`` enables query expansion).
        embedder: an ``Embedder``.
        vectors: optional precomputed article vectors (same order as ``df``).
    """

    def __init__(self, df, embedder, vectors=None):
        self.df = df.reset_index(drop=True)
        self.embedder = embedder
        self.E = vectors if vectors is not None else self.encode_documents(self.df["full_text"].tolist())
        self._tfidf = None

    def encode_documents(self, documents):
        """Encode a list of documents into meaning vectors."""
        return self.embedder.encode(documents)

    def semantic_search(self, query_text, k=5, mask=None, min_score=None, dedupe=True):
        """Return the ``k`` closest articles to a natural-language query, with a ``score`` column.

        ``mask`` is a boolean array that limits the search (e.g. topic or tone filters).
        ``dedupe`` drops repeated headlines (Reuters often re-sent a story with small edits).
        """
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("query must be a non-empty string")
        q = self.embedder.encode([query_text])[0]
        s = self.E @ q
        if mask is not None:
            s = np.where(np.asarray(mask, bool), s, -np.inf)
        order, seen = [], set()
        for i in np.argsort(s)[::-1]:
            if not np.isfinite(s[i]) or (min_score is not None and s[i] < min_score) or len(order) == k:
                break
            key = str(self.df["title"].iat[i]).lower() if dedupe and "title" in self.df else i
            if key in seen:
                continue
            seen.add(key)
            order.append(i)
        return self.df.iloc[order].assign(score=[round(float(s[i]), 3) for i in order])

    search = semantic_search  # short alias used by the notebook

    def find_similar_articles(self, index, k=5):
        """Articles most similar to the article at row ``index`` (excluding itself)."""
        s = self.E @ self.E[index]
        s[index] = -np.inf
        order = np.argsort(s)[::-1][:k]
        return self.df.iloc[order].assign(score=[round(float(s[i]), 3) for i in order])

    def expand_query(self, query, k=5, n_terms=4):
        """Pseudo-relevance feedback: add the most telling words from the top hits.

        Returns ``(expanded_query, added_terms)``.
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        col = "processed" if "processed" in self.df else "full_text"
        if self._tfidf is None:
            self._tfidf = TfidfVectorizer(stop_words="english", max_features=3000).fit(self.df[col])
        hits = self.semantic_search(query, k)
        w = np.asarray(self._tfidf.transform(hits[col]).mean(0)).ravel()
        terms = self._tfidf.get_feature_names_out()
        ql = query.lower()
        extra = [t for t in terms[w.argsort()[::-1]] if t not in ql and not t.endswith("num") and not t.startswith("ticker_")][:n_terms]
        return (query + " " + " ".join(extra)).strip(), extra

    def cluster_similar_content(self, n_clusters=8, random_state=42):
        """Group articles into story clusters with k-means on the meaning vectors."""
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state).fit(self.E)
        return km.labels_

    def near_duplicates(self, threshold=0.95):
        """Pairs of articles whose vectors are almost identical (possible re-sends)."""
        S = self.E @ self.E.T
        i, j = np.where(np.triu(S, 1) >= threshold)
        return list(zip(i.tolist(), j.tolist(), np.round(S[i, j], 3).tolist()))
