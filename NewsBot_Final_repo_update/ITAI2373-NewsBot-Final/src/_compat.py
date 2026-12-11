"""Optional-dependency helpers.

NewsBot 2.0 uses heavy libraries (spaCy, sentence-transformers, transformers, langdetect, NLTK).
Each module imports them through these helpers so that a missing library degrades to a simpler,
documented fallback instead of crashing. Every fallback is logged once so it is never silent.
"""
import importlib
import logging

log = logging.getLogger("newsbot2")
_warned = set()


def optional_import(name):
    """Return the imported module, or None if it is not installed."""
    try:
        return importlib.import_module(name)
    except Exception:  # ImportError, or a broken install raising something else
        return None


def warn_once(key, msg, *args):
    """Log a fallback warning only the first time it happens."""
    if key not in _warned:
        _warned.add(key)
        log.warning(msg, *args)


_NLP = {}


def load_spacy(model="en_core_web_sm"):
    """Load (and cache) a spaCy pipeline, or return None if spaCy or the model is missing."""
    if model in _NLP:
        return _NLP[model]
    spacy = optional_import("spacy")
    nlp = None
    if spacy is not None:
        try:
            nlp = spacy.load(model, disable=["lemmatizer"])
        except OSError:
            warn_once("spacy-model", "spaCy model %s not installed; run: python -m spacy download %s", model, model)
    else:
        warn_once("spacy", "spaCy not installed; using the regex entity fallback")
    _NLP[model] = nlp
    return nlp
