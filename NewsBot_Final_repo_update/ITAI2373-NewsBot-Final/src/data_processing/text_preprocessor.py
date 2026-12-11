"""Text cleaning and normalization (enhanced from the midterm).

Market-aware cleaning: links are removed, ``$TSLA`` becomes ``ticker_tsla``, ``5.2%`` becomes
``pctnum`` and ``$1.2 billion`` becomes ``moneynum``. Words that carry direction in market news
("up", "down", "not", ...) are kept even though generic stop lists drop them.

Uses NLTK when installed; otherwise falls back to a regex tokenizer and scikit-learn's stop list.
"""
import re

from .._compat import optional_import, warn_once

KEEP_WORDS = {"up", "down", "above", "below", "over", "under", "no", "not", "more", "most", "off"}
EXTRA_STOP = {"rt", "amp", "via", "say", "says", "said", "reuter"}
_SENT_RE = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')]))\s+(?=[A-Z\"'(<])")


def _stopwords():
    nltk = optional_import("nltk")
    if nltk is not None:
        try:
            from nltk.corpus import stopwords
            return set(stopwords.words("english"))
        except LookupError:
            try:
                nltk.download("stopwords", quiet=True)
                from nltk.corpus import stopwords
                return set(stopwords.words("english"))
            except Exception:
                pass
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    warn_once("nltk-stop", "NLTK stopwords unavailable; using scikit-learn's English stop list")
    return set(ENGLISH_STOP_WORDS)


class TextPreprocessor:
    """Clean, tokenize, drop stop words and lemmatize market news text.

    Example:
        >>> prep = TextPreprocessor()
        >>> prep("$TSLA jumps 8.5% after a $1.2 billion deal")
        'ticker_tsla jump pctnum moneynum deal'
    """

    def __init__(self, lemmatize=True):
        self.stop = (_stopwords() - KEEP_WORDS) | EXTRA_STOP
        self._lem = None
        self._tokenize = None
        nltk = optional_import("nltk")
        if nltk is not None:
            try:
                from nltk.tokenize import word_tokenize
                word_tokenize("test")
                self._tokenize = word_tokenize
            except LookupError:
                for pkg in ("punkt", "punkt_tab"):
                    try:
                        nltk.download(pkg, quiet=True)
                    except Exception:
                        pass
                try:
                    from nltk.tokenize import word_tokenize
                    word_tokenize("test")
                    self._tokenize = word_tokenize
                except Exception:
                    self._tokenize = None
            if lemmatize:
                try:
                    from nltk.stem import WordNetLemmatizer
                    lem = WordNetLemmatizer()
                    lem.lemmatize("tests")
                    self._lem = lem
                except LookupError:
                    try:
                        nltk.download("wordnet", quiet=True)
                        from nltk.stem import WordNetLemmatizer
                        self._lem = WordNetLemmatizer()
                        self._lem.lemmatize("tests")
                    except Exception:
                        self._lem = None
        if self._tokenize is None:
            warn_once("nltk-tok", "NLTK tokenizer unavailable; using a regex tokenizer")
            self._tokenize = lambda t: re.findall(r"[a-z_]+", t)
        if lemmatize and self._lem is None:
            warn_once("nltk-lem", "WordNet lemmatizer unavailable; using a simple plural rule")

    @staticmethod
    def clean(text):
        """Lowercase and normalize one text; returns '' for empty or non-string input."""
        if not isinstance(text, str) or not text.strip():
            return ""
        t = text.replace("&amp;", "&")
        t = re.sub(r"https?://\S+|www\.\S+", " ", t)
        t = re.sub(r"\$([A-Za-z]{1,5})\b", r" ticker_\1 ", t)
        t = re.sub(r"(\d+(\.\d+)?)\s?%", " pctnum ", t)
        t = re.sub(r"\$\s?\d[\d,.]*\s?(billion|million|bn|mln|b|m|k)?", " moneynum ", t, flags=re.I)
        t = re.sub(r"[@#]\w+", " ", t)
        t = re.sub(r"[^a-z_\s]", " ", t.lower())
        return re.sub(r"\s+", " ", t).strip()

    def _lemma(self, w):
        if self._lem is not None:
            return self._lem.lemmatize(w)
        # minimal fallback: plural nouns -> singular ("shares" -> "share"), leave short words alone
        if len(w) > 4 and w.endswith("ies"):
            return w[:-3] + "y"
        if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            return w[:-1]
        return w

    def tokens(self, text):
        """Return the cleaned, filtered and lemmatized tokens of one text."""
        return [self._lemma(w) for w in self._tokenize(self.clean(text)) if len(w) > 1 and w not in self.stop]

    def __call__(self, text):
        return " ".join(self.tokens(text))

    def transform(self, texts):
        """Preprocess a list of texts."""
        return [self(t) for t in texts]

    @staticmethod
    def sentences(text):
        """Split text into sentences (NLTK punkt if available, regex otherwise)."""
        if not isinstance(text, str) or not text.strip():
            return []
        nltk = optional_import("nltk")
        if nltk is not None:
            try:
                from nltk.tokenize import sent_tokenize
                return [s.strip() for s in sent_tokenize(text) if s.strip()]
            except LookupError:
                pass
        return [s.strip() for s in _SENT_RE.split(text) if s.strip()]
