"""Translation to English with a quality check (Module C).

Uses free Helsinki-NLP MarianMT models (Spanish, French, German -> English), loaded once and cached.
If transformers or the model download is unavailable, ``to_english`` returns None and the caller
keeps the original text, so the pipeline never crashes. ``assess_quality`` checks that numbers and
names survive translation and that the length is plausible (a cheap, reference-free check).
"""
import logging
import re

from .._compat import optional_import, warn_once

log = logging.getLogger("newsbot2")
DEFAULT_MODELS = {"es": "Helsinki-NLP/opus-mt-es-en", "fr": "Helsinki-NLP/opus-mt-fr-en", "de": "Helsinki-NLP/opus-mt-de-en"}


class Translator:
    """Translate supported languages to English.

    Args:
        models: mapping of language code -> MarianMT model id.
    """

    def __init__(self, models=None):
        self.names = dict(models or DEFAULT_MODELS)
        self.cache = {}
        self.available = optional_import("transformers") is not None
        self.ok = self.available
        if not self.available:
            warn_once("mt", "transformers not installed; translation is off (texts are analyzed untranslated)")

    def supports(self, lang):
        return lang == "en" or lang in self.names

    def _load(self, src):
        if src not in self.cache:
            from transformers import MarianMTModel, MarianTokenizer
            name = self.names[src]
            self.cache[src] = (MarianTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name))
        return self.cache[src]

    def to_english(self, text, src):
        """English translation of ``text`` from language ``src``; None if unsupported or unavailable."""
        if src == "en":
            return text
        if src not in self.names or not self.available:
            return None
        try:
            tok, model = self._load(src)
            batch = tok([text], return_tensors="pt", truncation=True, max_length=512)
            out = model.generate(**batch, max_new_tokens=256)
            return tok.batch_decode(out, skip_special_tokens=True)[0]
        except Exception as e:
            self.ok = False
            warn_once("mt-run", "translation failed (%s); keeping the original text", type(e).__name__)
            return None

    translate_text = to_english

    @staticmethod
    def assess_quality(source, translation):
        """Reference-free checks: numbers kept, capitalized names kept, length ratio in range.

        Returns a dict with each check and an overall ``score`` from 0 to 1.
        """
        if not isinstance(translation, str) or not translation.strip():
            return {"numbers_kept": 0.0, "names_kept": 0.0, "length_ratio": 0.0, "score": 0.0}
        nums = re.findall(r"\d+(?:[.,]\d+)?", source)
        nums_t = re.findall(r"\d+(?:[.,]\d+)?", translation)
        norm = lambda x: x.replace(",", ".").replace(".000", "000")
        kept_n = sum(norm(n) in {norm(m) for m in nums_t} for n in nums) / len(nums) if nums else 1.0
        names = [w for w in re.findall(r"\b[A-Z][A-Za-z]{2,}\b", source)[1:] if w.isupper() or len(w) > 3]
        kept_w = sum(w.lower() in translation.lower() for w in names) / len(names) if names else 1.0
        ratio = len(translation.split()) / max(len(source.split()), 1)
        ratio_ok = 1.0 if 0.6 <= ratio <= 1.6 else 0.5
        return {"numbers_kept": round(kept_n, 2), "names_kept": round(kept_w, 2), "length_ratio": round(ratio, 2),
                "score": round((kept_n + kept_w + ratio_ok) / 3, 2)}
