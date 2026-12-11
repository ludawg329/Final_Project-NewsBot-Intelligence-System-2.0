"""Article summarization with quality checks (Module B).

Default is **extractive**: every sentence becomes a meaning vector and the sentences closest to the
article's overall meaning are kept (with a small bonus for the lead, since news puts the main point
first). Picking real sentences means the summary cannot invent facts.
Optional **abstractive** mode uses a small free model (distilBART) when transformers is installed.
Quality is measured with ROUGE (implemented here, no extra package), compression and a
"grounding" score: the share of summary words that appear in the article.
"""
import logging
import re
from collections import Counter

import numpy as np

from .._compat import optional_import, warn_once
from ..data_processing.text_preprocessor import TextPreprocessor

log = logging.getLogger("newsbot2")
LENGTHS = {"brief": 1, "balanced": 2, "detailed": 4}


def _tok(t):
    return re.findall(r"[a-z0-9]+", str(t).lower())


def rouge_n(reference, candidate, n=1):
    """ROUGE-N precision/recall/F1 between two texts."""
    r, c = _tok(reference), _tok(candidate)
    R = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
    C = Counter(tuple(c[i:i + n]) for i in range(len(c) - n + 1))
    overlap = sum((R & C).values())
    p = overlap / max(sum(C.values()), 1)
    rec = overlap / max(sum(R.values()), 1)
    return {"precision": round(p, 3), "recall": round(rec, 3), "f1": round(2 * p * rec / (p + rec), 3) if p + rec else 0.0}


def rouge_l(reference, candidate):
    """ROUGE-L F1 (longest common subsequence)."""
    r, c = _tok(reference), _tok(candidate)
    if not r or not c:
        return 0.0
    dp = [0] * (len(c) + 1)
    for x in r:
        prev = 0
        for j, y in enumerate(c, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[-1]
    p, rec = lcs / len(c), lcs / len(r)
    return round(2 * p * rec / (p + rec), 3) if p + rec else 0.0


class IntelligentSummarizer:
    """Extractive (default) or abstractive summaries, headlines and quality scores.

    Args:
        embedder: an ``Embedder`` for sentence vectors.
        abstractive_model: Hugging Face model id used by ``summarize_article(..., method='abstractive')``.
    """

    def __init__(self, embedder, abstractive_model="sshleifer/distilbart-cnn-12-6"):
        self.embedder = embedder
        self.abstractive_model = abstractive_model
        self._pipe = None

    def _rank(self, sents, lead_bonus=0.05):
        V = self.embedder.encode(sents)
        centroid = V.mean(0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-12)
        return V @ centroid + np.r_[lead_bonus, np.zeros(len(sents) - 1)]

    def summarize_article(self, article_text, summary_type="balanced", method="extractive", n=None):
        """Summarize one article. ``summary_type`` is 'brief' (1 sentence), 'balanced' (2) or 'detailed' (4)."""
        text = str(article_text or "").strip()
        if not text:
            return ""
        n = n or LENGTHS.get(summary_type, 2)
        if method == "abstractive":
            out = self._abstractive(text, n)
            if out:
                return out
        sents = [s for s in TextPreprocessor.sentences(text) if len(s.split()) > 4]
        if len(sents) <= n:
            return " ".join(sents) or text[:300]
        keep = sorted(np.argsort(self._rank(sents))[::-1][:n])
        return " ".join(sents[i] for i in keep)

    summarize = summarize_article

    def _abstractive(self, text, n):
        tr = optional_import("transformers")
        if tr is None:
            warn_once("abs", "transformers not installed; using extractive summaries")
            return None
        try:
            if self._pipe is None:
                self._pipe = tr.pipeline("summarization", model=self.abstractive_model, device=-1)
            words = len(text.split())
            out = self._pipe(text[:3500], max_length=min(40 * n + 20, max(30, words)), min_length=min(15 * n, max(5, words // 3)), do_sample=False)
            return out[0]["summary_text"].strip()
        except Exception as e:
            warn_once("abs-run", "abstractive summary failed (%s); using extractive", e)
            return None

    def summarize_multiple_articles(self, articles, n=3, focus_topic=None):
        """One summary for several articles: pick the most central sentences across all of them,
        skipping near-duplicates (different articles often repeat the same fact)."""
        sents = [s for a in articles for s in TextPreprocessor.sentences(str(a)) if len(s.split()) > 5]
        if focus_topic:
            V_focus = self.embedder.encode([focus_topic])[0]
        if not sents:
            return ""
        V = self.embedder.encode(sents)
        target = V_focus if focus_topic else V.mean(0)
        score = V @ (target / max(np.linalg.norm(target), 1e-12))
        chosen = []
        for i in np.argsort(score)[::-1]:
            if all(float(V[i] @ V[j]) < 0.85 for j in chosen):
                chosen.append(i)
            if len(chosen) == n:
                break
        return " ".join(sents[i] for i in chosen)

    def generate_headlines(self, article_text, max_words=10):
        """Short informative headline from the most central sentence.

        Drops the attribution ("Bentsen said that ...", "..., the company said"), keeps the main
        clause and trims it to ``max_words``.
        """
        best = self.summarize_article(article_text, n=1)
        s = re.sub(r'^\s*(?:[A-Z][\w.&\-]*\s+){0,5}(?:said|added|told reporters|stated|announced)\s+(?:that\s+)?', "", best)
        s = re.sub(r",?\s+(?:it|he|she|they|the (?:company|bank|ministry|group|spokesman)|[A-Z][\w.\-]*(?:\s+[A-Z][\w.\-]*){0,2})\s+(?:said|added)\.?\s*$", "", s)
        s = re.split(r";| - |, (?:but|while|although|which) ", s)[0].strip(" .\"'")
        words = s.split()
        if len(words) < 3:  # attribution stripping went too far: fall back to the sentence start
            words = best.strip(" .\"'").split()
        head = " ".join(words[:max_words]) + ("..." if len(words) > max_words else "")
        return head[:1].upper() + head[1:]

    @staticmethod
    def assess_summary_quality(original_text, summary, reference=None):
        """Compression, grounding (share of summary words found in the article) and ROUGE.

        ROUGE is computed against ``reference`` when given (e.g. a human summary or the headline),
        otherwise against the article's lead sentence as a cheap proxy.
        """
        o, s = _tok(original_text), _tok(summary)
        ref = reference or (TextPreprocessor.sentences(original_text) or [original_text])[0]
        grounded = sum(w in set(o) for w in s) / max(len(s), 1)
        return {"compression": round(len(s) / max(len(o), 1), 3), "grounding": round(grounded, 3),
                "rouge1": rouge_n(ref, summary, 1)["f1"], "rouge2": rouge_n(ref, summary, 2)["f1"], "rougeL": rouge_l(ref, summary)}


# Short name used in the notebook
Summarizer = IntelligentSummarizer
