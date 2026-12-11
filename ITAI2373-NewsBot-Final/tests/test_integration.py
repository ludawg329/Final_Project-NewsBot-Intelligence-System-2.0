"""End-to-end tests: the integrated system, language modules and the conversational interface."""
import pandas as pd
import pytest

from src.conversation.intent_classifier import IntentClassifier
from src.conversation.query_processor import QueryProcessor
from src.language_models.summarizer import IntelligentSummarizer, rouge_l, rouge_n
from src.multilingual.cross_lingual_analyzer import SAMPLE_ITEMS, CrossLingualAnalyzer
from src.multilingual.language_detector import LanguageDetector
from src.multilingual.translator import Translator


def test_comprehensive_analysis(bot):
    r = bot.comprehensive_analysis("The central bank raised its discount rate by half a point to fight inflation, "
                                   "and bond prices fell sharply. Japan said the yen would weaken.")
    assert {"language", "classification", "sentiment", "entities", "topics", "summary", "enhancements"} <= set(r)
    assert r["classification"]["topic"] == "Interest Rates"
    assert "discount rate" in r["enhancements"]["terms_explained"]


@pytest.mark.parametrize("bad", ["", "hi", None, 123])
def test_bad_input_is_handled(bot, bad):
    assert "error" in bot.comprehensive_analysis(bad)


def test_batch_continues_after_bad_item(bot):
    out = bot.batch_analysis(["OPEC cut oil output to lift crude prices.", "", "The company agreed to buy its rival for 50 mln dlrs."])
    assert len(out) == 3 and out["error"].notna().sum() == 1


def test_spanish_item_is_detected(bot):
    r = bot.comprehensive_analysis("El precio del petróleo subió después de que la OPEP anunciara recortes de producción.")
    assert r["language"]["code"] == "es"


def test_language_detector_fallback():
    det = LanguageDetector(force_fallback=True)
    wrong = [(t, lang, det.detect(t)[0]) for _, lang, t in SAMPLE_ITEMS if det.detect(t)[0] != lang]
    assert len(wrong) <= 1, wrong
    assert det.detect("1234 !!!") == ("unknown", 0.0)


def test_translation_quality_check():
    q = Translator.assess_quality("El grupo compró a su rival por 3.000 millones de dólares.",
                                  "The group bought its rival for 3,000 million dollars.")
    assert q["numbers_kept"] == 1.0 and q["score"] > 0.6
    assert Translator.assess_quality("x", None)["score"] == 0.0


def test_cross_lingual_with_stub_models():
    stub_cls = lambda texts: [{"topic": "Crude Oil" if "oil" in t.lower() or "petr" in t.lower() or "öl" in t.lower() else "Other",
                               "confidence": 0.9} for t in texts]
    stub_tone = lambda texts: ["Neutral"] * len(texts)
    tr = Translator()
    tr.available = False
    cla = CrossLingualAnalyzer(stub_cls, stub_tone, LanguageDetector(force_fallback=True), tr)
    df = cla.process(SAMPLE_ITEMS)
    cov = cla.compare_coverage(df)
    assert set(cov.index) == {"en", "es", "fr", "de"}
    sub, info = cla.compare_event(df, "oil")
    assert info["languages"] == 4
    assert "Oil producers" in CrossLingualAnalyzer.extract_cultural_context("La OPEP anunció recortes")


def test_summaries_and_rouge(bot):
    text = bot.df.content[bot.df.words.idxmax()]
    s = bot.summarizer.summarize_article(text, "balanced")
    q = IntelligentSummarizer.assess_summary_quality(text, s)
    assert len(s) < len(text) and q["grounding"] == 1.0 and q["compression"] < 0.5
    assert bot.summarizer.generate_headlines(text)
    assert bot.summarizer.summarize_multiple_articles(bot.df.content[:5].tolist(), n=2)
    assert rouge_n("the fed cut rates", "the fed cut rates")["f1"] == 1.0 and rouge_l("a b c", "x y") == 0.0


def test_semantic_search_and_expansion(bot):
    res = bot.search.semantic_search("central bank raises borrowing costs", 5)
    assert len(res) == 5 and res.score.is_monotonic_decreasing and res.title.is_unique
    q2, extra = bot.search.expand_query("central bank raises borrowing costs")
    assert len(extra) == 4 and q2.startswith("central bank")
    with pytest.raises(ValueError):
        bot.search.semantic_search("  ")


def test_intent_classifier_generalizes():
    held_out = [("pull up stories on the yen", "search"), ("can you condense these", "summarize"),
                ("is coverage upbeat or gloomy", "tone"), ("tally articles by category", "count"),
                ("which firms appear here", "entities"), ("how did rate news change over time", "trend"),
                ("oil versus trade", "compare"), ("save these to csv", "export"), ("help", "help"),
                ("what links the fed and the dollar", "connect")]
    ic = IntentClassifier()
    acc = sum(ic.classify(q)["intent"] == g for q, g in held_out) / len(held_out)
    assert acc >= 0.8


def test_time_filters():
    qp = QueryProcessor(reference_date="2026-12-10")
    a, b, phrase = qp.time_filter("positive tech news from this week")
    assert phrase == "this week" and a == pd.Timestamp("2026-12-07")
    assert qp.time_filter("last 3 days")[2] == "last 3 days"
    assert qp.time_filter("oil news") is None
    assert len(QueryProcessor.split_parts("show oil news; then summarize them")) == 2


def test_conversation_with_memory(bot):
    chat = bot.chat
    first = chat.process_query("Show me bearish oil news")
    assert "Crude Oil" in first and "Bearish" in first
    follow = chat.process_query("Only the bullish ones")
    assert "tone=Bullish" in follow and "topic=Crude Oil" in follow
    assert chat.process_query("Summarize the first one").startswith("•")
    assert "Most mentioned" in chat.process_query("Who is in these?")
    assert "Saved" in chat.process_query("export them")
    assert "Comparison" in chat.process_query("compare oil and trade tone")
    assert "Tone by month" in chat.process_query("how did oil tone change over time")
    assert "Try" in chat.process_query("")


def test_multi_part_question(bot):
    ans = bot.query_interface("find yen news; then summarize them")
    assert "Top matches" in ans and "•" in ans


def test_time_filtered_query(bot):
    ans = bot.query_interface("show me oil news from last month")
    assert "time=last month" in ans


def test_insights_report(bot, tmp_path):
    rep = bot.generate_insights_report(path=tmp_path / "report.md")
    assert len(rep["findings"]) >= 4 and (tmp_path / "report.md").read_text().startswith("# NewsBot 2.0")
