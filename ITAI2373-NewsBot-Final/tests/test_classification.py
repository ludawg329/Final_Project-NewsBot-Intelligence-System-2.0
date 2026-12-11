"""Tests for the two-level classifier, tone model and evaluation helpers."""
import numpy as np
import pandas as pd
import pytest

from src.analysis.classifier import AdvancedNewsClassifier
from src.analysis.sentiment_analyzer import SentimentEvolutionTracker
from src.utils.evaluation import calibration_table, expected_calibration_error, review_tradeoff


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (40, 5)) + 3, rng.normal(0, 1, (40, 5)) - 3])
    y = np.array(["A"] * 40 + ["B"] * 40)
    return X, y


def test_confidence_and_alternatives(toy):
    X, y = toy
    clf = AdvancedNewsClassifier(low_confidence=0.6).train(X, y, titles=[f"t{i}" for i in range(80)])
    out = clf.predict(X[:5])
    assert all(0 <= p["confidence"] <= 1 for p in out)
    assert all(p["topic"] == "A" and not p["review"] for p in out)
    assert out[0]["alternatives"][0][0] == "B"


def test_bad_training_input(toy):
    X, y = toy
    with pytest.raises(ValueError):
        AdvancedNewsClassifier().train(X, y[:-1])
    with pytest.raises(ValueError):
        AdvancedNewsClassifier().train(X, ["A"] * len(X))


def test_themes_multi_label():
    t = AdvancedNewsClassifier.themes("OPEC raised oil output while the central bank cut its discount rate")
    assert "Energy" in t and "Fed / rates" in t


def test_real_accuracy_and_explanation(bot):
    ev = bot.evaluate()
    assert ev["accuracy"] > 0.90            # the LSA fallback; mpnet scores about 0.95
    ex = bot.classifier.explain_prediction("OPEC agreed to cut crude oil production to support prices")
    assert ex["topic"] == "Crude Oil" and len(ex["similar_training_articles"]) == 3


def test_confidence_is_informative(bot):
    ev = bot.evaluate()
    conf, right = ev["confidence"], ev["correct"]
    assert right[conf >= 0.9].mean() > right[conf < 0.6].mean()
    assert 0 <= expected_calibration_error(conf, right) < 0.2
    tab = review_tradeoff(conf, right)
    assert tab.sent_to_review.is_monotonic_increasing
    assert calibration_table(conf, right)["articles"].sum() == len(conf)


def test_tone_model_with_training_data():
    pos = [f"Company profit rose strongly in quarter {i} and sales grew" for i in range(30)]
    neg = [f"Company reported a loss in quarter {i} as sales fell sharply" for i in range(30)]
    neu = [f"The company will hold its annual meeting in city {i}" for i in range(30)]
    data = pd.DataFrame({"text": pos + neg + neu, "tone": ["Bullish"] * 30 + ["Bearish"] * 30 + ["Neutral"] * 30})
    t = SentimentEvolutionTracker(training_data=data, download=False)
    assert t.backend == "phrasebank-logreg" and t.accuracy > 0.9
    r = t.analyze_sentiment("Net profit rose and sales grew strongly.")
    assert r["tone"] == "Bullish" and 0 <= r["confidence"] <= 1 and set(r["emotions"]) == {"fear", "greed", "uncertainty", "trust"}


def test_tone_over_time_and_anomalies(bot):
    tl = bot.tone.track_sentiment_over_time(bot.df, freq="W")
    assert {"Bullish", "Bearish", "Neutral", "net_tone", "n_docs"} <= set(tl.columns)
    assert tl.net_tone.between(-1, 1).all()
    spike = tl.copy()
    spike.iloc[3, spike.columns.get_loc("net_tone")] = 5.0
    an = SentimentEvolutionTracker.detect_sentiment_anomalies(spike, z=2.0)
    assert spike.index[3] in an.index


def test_empty_sentiment_input(bot):
    assert bot.tone.analyze_sentiment("")["tone"] == "Neutral"
