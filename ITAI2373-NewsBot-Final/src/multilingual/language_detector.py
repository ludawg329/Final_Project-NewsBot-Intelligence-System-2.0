"""Language identification with confidence (Module C).

Uses ``langdetect`` (seeded, so results are repeatable). When it is missing, a built-in detector
scores the text against stop-word profiles for English, Spanish, French, German, Italian and
Portuguese, which is reliable for full sentences. Mixed-language text is handled by detecting each
sentence separately (``detect_mixed``).
"""
import re
from collections import Counter

from .._compat import optional_import, warn_once

PROFILES = {
    "en": ("the and of to in is that for on with as by at from this be are was it an said has will its which after before "
           "than were had have into over about their also but or not would could after up down rose fell").split(),
    "es": "el la de que y en los las del se por un una con para es al su lo como más pero sus le ya o este".split(),
    "fr": "le la les de des et en du un une est que pour dans qui au sur par pas plus ses son a été avec ce".split(),
    "de": "der die das und den von zu mit sich des auf für ist im dem nicht ein eine als auch es an werden aus".split(),
    "it": "il la di che e in un una per non del della le gli con sono si da al dei nel più".split(),
    "pt": "o a de que e do da em um uma para com não os as dos das no na por mais se ao".split(),
}
_ACCENTS = {"es": "ñ¿¡áéíóú", "fr": "çàâêèëîïôûù", "de": "äöüß", "pt": "ãõçâêô", "it": "àèìòù"}
NAMES = {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese"}


class LanguageDetector:
    """Detect the language of a text with a confidence score.

    Example:
        >>> LanguageDetector().detect("La Reserva Federal mantuvo las tasas")
        ('es', 0.99)
    """

    def __init__(self, seed=0, force_fallback=False):
        self._ld = None if force_fallback else optional_import("langdetect")
        if self._ld is not None:
            self._ld.DetectorFactory.seed = seed
        elif not force_fallback:
            warn_once("langdetect", "langdetect not installed; using the built-in stop-word detector")
        self.backend = "langdetect" if self._ld is not None else "stopword-profiles"

    @staticmethod
    def _profile_scores(text):
        toks = re.findall(r"[a-zàâäçéèêëîïñôöùûüßãõáíóú]+", text.lower())
        if not toks:
            return {}
        c = Counter(toks)
        scores = {lang: sum(c[w] for w in words) / len(toks) for lang, words in PROFILES.items()}
        for lang, chars in _ACCENTS.items():
            scores[lang] += 0.02 * sum(text.lower().count(ch) for ch in chars)
        return scores

    def detect(self, text):
        """Return ``(language_code, confidence)``; ``('unknown', 0.0)`` for empty or symbol-only text."""
        text = str(text or "").strip()
        if len(re.findall(r"[^\W\d_]", text)) < 3:
            return "unknown", 0.0
        if self._ld is not None:
            try:
                best = self._ld.detect_langs(text)[0]
                return best.lang, round(best.prob, 3)
            except Exception:
                return "unknown", 0.0
        s = self._profile_scores(text)
        if not s or max(s.values()) == 0:
            return "unknown", 0.0
        ranked = sorted(s.items(), key=lambda kv: -kv[1])
        total = sum(v for _, v in ranked) or 1
        return ranked[0][0], round(ranked[0][1] / total, 3)

    def detect_mixed(self, text):
        """Per-sentence languages for code-switched text: ``[(sentence, lang, conf), ...]``."""
        sents = [s for s in re.split(r"(?<=[.!?])\s+", str(text)) if s.strip()]
        return [(s, *self.detect(s)) for s in sents]

    @staticmethod
    def name(code):
        return NAMES.get(code, code)
