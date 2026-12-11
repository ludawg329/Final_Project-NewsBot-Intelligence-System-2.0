"""Cross-language comparison and regional context (Module C).

Translate-then-analyze: non-English items are translated to English and run through the same topic
and tone models, so coverage can be compared across languages without retraining anything.
``extract_cultural_context`` flags regional references (central banks, currencies, institutions)
that shape how a story reads in each market.

The ``SAMPLE_ITEMS`` below were written for testing (the same kinds of events told in several
languages). They are NOT real news; real foreign-language feeds can be passed in the same format.
"""
import re
from collections import Counter

import pandas as pd

from .language_detector import LanguageDetector
from .translator import Translator

# event, language, text  (written for testing, not real news)
SAMPLE_ITEMS = [
    ("rates", "en", "The Federal Reserve left interest rates unchanged and signaled patience on future cuts."),
    ("rates", "es", "La Reserva Federal mantuvo sin cambios las tasas de interés y pidió paciencia sobre futuros recortes."),
    ("rates", "fr", "La Banque centrale européenne a relevé ses taux directeurs pour lutter contre l'inflation."),
    ("rates", "de", "Die Bundesbank warnte, dass die Inflation trotz höherer Zinsen hartnäckig bleibt."),
    ("oil", "en", "Oil prices rose after OPEC announced deeper production cuts."),
    ("oil", "es", "El precio del petróleo subió después de que la OPEP anunciara recortes de producción."),
    ("oil", "fr", "Les cours du pétrole ont reculé malgré la décision de l'OPEP de réduire sa production."),
    ("oil", "de", "Die Ölpreise fielen deutlich, nachdem die OPEC eine höhere Förderung angekündigt hatte."),
    ("deal", "en", "The company agreed to acquire its rival for 2 billion dollars in cash."),
    ("deal", "es", "El grupo petrolero anunció la compra de su rival por 3.000 millones de dólares."),
    ("deal", "fr", "Le groupe a annoncé l'acquisition de son concurrent pour 2 milliards d'euros."),
    ("deal", "de", "Das Unternehmen meldete einen Rekordgewinn im dritten Quartal und hob seine Prognose an."),
]

REGIONAL_CONTEXT = {
    "Euro area": ["banque centrale européenne", "bce", "europäische zentralbank", "ezb", "banco central europeo", "ecb", "euro", "euros"],
    "Germany": ["bundesbank", "dax", "deutsche mark", "berlin", "frankfurt"],
    "France": ["banque de france", "cac 40", "paris", "bercy"],
    "Spain / Latin America": ["banco de españa", "ibex", "peso", "pesos", "banxico", "méxico", "argentina"],
    "United States": ["federal reserve", "reserva federal", "réserve fédérale", "fed", "dollar", "dólares", "dollars", "wall street"],
    "Oil producers": ["opec", "opep", "arabia saudí", "arabie saoudite", "saudi"],
}


class CrossLingualAnalyzer:
    """Compare topic and tone coverage across languages.

    Args:
        detector: ``LanguageDetector``; translator: ``Translator``;
        classify: function ``list[str] -> list[dict]`` (topic + confidence) for English text;
        tone: function ``list[str] -> list[str]`` for English text.
    """

    def __init__(self, classify, tone, detector=None, translator=None):
        self.detector = detector or LanguageDetector()
        self.translator = translator or Translator()
        self.classify, self.tone = classify, tone

    def process(self, items):
        """Detect, translate and analyze items.

        ``items``: list of strings, ``(event, text)`` or ``(event, lang, text)`` tuples, or a DataFrame
        with a ``text`` column (optional ``event``/``true_lang``).
        """
        if isinstance(items, pd.DataFrame):
            df = items.copy()
        else:
            rows = []
            for it in items:
                if isinstance(it, str):
                    rows.append({"event": None, "true_lang": None, "text": it})
                elif len(it) == 2:
                    rows.append({"event": it[0], "true_lang": None, "text": it[1]})
                else:
                    rows.append({"event": it[0], "true_lang": it[1], "text": it[2]})
            df = pd.DataFrame(rows)
        det = [self.detector.detect(t) for t in df.text]
        df["lang"], df["lang_conf"] = [d[0] for d in det], [d[1] for d in det]
        df["english"] = [self.translator.to_english(t, l) for t, l in zip(df.text, df.lang)]
        df["translated"] = df.english.notna() & (df.lang != "en")
        df["quality"] = [self.translator.assess_quality(t, e)["score"] if l != "en" else 1.0 for t, e, l in zip(df.text, df.english, df.lang)]
        analyzed = df.english.fillna(df.text).tolist()   # untranslated text still gets a (weaker) analysis
        labs = self.classify(analyzed)
        df["topic"] = [x["topic"] for x in labs]
        df["confidence"] = [x["confidence"] for x in labs]
        df["tone"] = self.tone(analyzed)
        df["regions"] = [", ".join(self.extract_cultural_context(t)) for t in df.text]
        return df

    @staticmethod
    def compare_coverage(processed):
        """Per language: items, topics found, tone mix and average confidence."""
        g = processed.groupby("lang")
        return pd.DataFrame({
            "items": g.size(),
            "topics": g.topic.agg(lambda s: ", ".join(sorted(set(s)))),
            "tones": g.tone.agg(lambda s: ", ".join(f"{k} {v}" for k, v in Counter(s).most_common())),
            "avg_confidence": g.confidence.mean().round(3),
            "translated": g.translated.sum(),
        })

    @staticmethod
    def compare_event(processed, event):
        """Side-by-side view of one event across languages (where coverage agrees or differs)."""
        sub = processed[processed.event == event][["lang", "english", "topic", "tone", "regions"]]
        agree = sub.tone.nunique() == 1 if len(sub) else None
        return sub, {"event": event, "languages": int(sub.lang.nunique()), "tone_agrees": agree,
                     "tones": dict(Counter(sub.tone))}

    @staticmethod
    def extract_cultural_context(text, source_language=None):
        """Regions whose institutions, currencies or markets the text refers to."""
        t = " " + str(text).lower() + " "
        return [region for region, kws in REGIONAL_CONTEXT.items() if any(re.search(rf"(?<![a-zà-ÿ]){re.escape(k)}(?![a-zà-ÿ])", t) for k in kws)]


class MultilingualProcessor:
    """One object for Module C: detection, translation, cross-language analysis and context."""

    def __init__(self, classify, tone, translation_models=None):
        self.detector = LanguageDetector()
        self.translator = Translator(translation_models)
        self.analyzer = CrossLingualAnalyzer(classify, tone, self.detector, self.translator)

    def detect_language(self, text):
        return self.detector.detect(text)

    def translate_text(self, text, target_language="en"):
        if target_language != "en":
            raise ValueError("only translation into English is supported")
        lang, _ = self.detector.detect(text)
        en = self.translator.to_english(text, lang)
        return {"source_language": lang, "translation": en, "quality": self.translator.assess_quality(text, en) if lang != "en" else None}

    def analyze_cross_lingual(self, items):
        df = self.analyzer.process(items)
        return df, self.analyzer.compare_coverage(df)

    def extract_cultural_context(self, text, source_language=None):
        return self.analyzer.extract_cultural_context(text, source_language)
