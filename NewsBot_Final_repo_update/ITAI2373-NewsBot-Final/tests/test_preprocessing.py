"""Tests for cleaning, features, data validation and the feed parser."""
import pandas as pd
import pytest

from src.data_processing.data_validator import DataValidator
from src.data_processing.feature_extractor import FeatureExtractor
from src.data_processing.feed_reader import parse_rss
from src.data_processing.text_preprocessor import TextPreprocessor

prep = TextPreprocessor()


def test_keeps_direction_words():
    assert "not" in prep("Profits did not rise").split()
    assert "down" in prep("Shares went down sharply").split()


def test_market_tokens():
    out = prep("$TSLA jumps 8.5% after a $1.2 billion deal https://t.co/x")
    assert "ticker_tsla" in out and "pctnum" in out and "moneynum" in out
    assert "http" not in out


@pytest.mark.parametrize("bad", ["", None, "   ", 42])
def test_empty_or_bad_input(bad):
    assert prep(bad) == ""


def test_sentence_split():
    s = TextPreprocessor.sentences("Oil rose. OPEC met on Friday. Prices fell again!")
    assert len(s) == 3


def test_validator_finds_problems():
    df = pd.DataFrame({"doc_id": [1, 2, 3], "title": ["a", "b", "c"], "content": ["x", "y", None],
                       "category": ["A", "A", "B"], "full_text": ["same text here", "same text here", "short"]})
    rep = DataValidator(min_words=2).validate(df)
    assert not rep["ok"]
    assert any("duplicate" in i for i in rep["issues"]) and any("missing values" in i for i in rep["issues"])


def test_validator_missing_columns():
    rep = DataValidator().validate(pd.DataFrame({"title": ["x"]}))
    assert not rep["ok"] and "missing columns" in rep["issues"][0]


def test_real_dataset_is_clean(articles):
    rep = DataValidator().validate(articles)
    assert rep["stats"]["rows"] == 1703 and rep["stats"]["duplicates"] == 0
    assert set(rep["stats"]["categories"]) == {"Earnings", "Acquisitions (M&A)", "Crude Oil", "Trade", "Money/FX", "Interest Rates"}


def test_feature_extractor(articles):
    texts = prep.transform(articles.full_text[:200])
    fx = FeatureExtractor(min_df=2).fit(texts)
    X = fx.tfidf_transform(texts)
    assert X.shape[0] == 200 and len(fx.top_terms(X[0], 5)) > 0
    f = FeatureExtractor.market_features("Profit rose 12 pct to 5.5 mln dlrs")
    assert f["n_percent"] == 1 and f["n_money"] >= 1
    with pytest.raises(RuntimeError):
        FeatureExtractor().tfidf_transform(["x"])


def test_parse_rss():
    xml = """<rss><channel><item><title><![CDATA[Fed issues FOMC statement]]></title>
    <link>https://example.org/a</link><pubDate>Wed, 09 Dec 2026 19:00:00 GMT</pubDate></item>
    <item><title>Second item</title><pubDate>bad date</pubDate></item></channel></rss>"""
    rows = parse_rss(xml, "Fed")
    assert rows[0]["title"] == "Fed issues FOMC statement" and rows[0]["date"].year == 2026
    assert pd.isna(rows[1]["date"])
