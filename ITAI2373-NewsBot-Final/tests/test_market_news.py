"""Tests for ticker news, the feed catalog, lite helpers and the news collector (no network needed)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

from config.settings import FEED_CATALOG, NewsBot2Config
from src.data_processing.feed_reader import parse_rss
from src.data_processing.market_news import clean_ticker, fetch_company_news, parse_company_news
from src.lite import flatten_catalog, net_tone_by_day

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import collect_news  # noqa: E402


def test_clean_ticker():
    assert clean_ticker(" tsla ") == "TSLA"
    assert clean_ticker("$brk.b") == "BRK.B"
    with pytest.raises(ValueError):
        clean_ticker("not a ticker!")


def test_parse_company_news_dedupes_and_sorts():
    items = [{"headline": "Old", "datetime": 1765200000, "source": "A", "url": "u1", "summary": ""},
             {"headline": "New", "datetime": 1765400000, "source": "B", "url": "u2", "summary": "s"},
             {"headline": "New", "datetime": 1765300000, "source": "C", "url": "u3", "summary": ""},
             {"headline": "", "datetime": 1765300000}]
    df = parse_company_news(items, "TSLA")
    assert df["headline"].tolist() == ["New", "Old"]
    assert set(df.columns) >= {"date", "ticker", "source", "headline", "summary", "url"}


def test_fetch_company_news_needs_key(monkeypatch):
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    df, err = fetch_company_news("TSLA", api_key=None)
    assert len(df) == 0 and "key" in err.lower()
    df, err = fetch_company_news("??", api_key="x")
    assert len(df) == 0 and "ticker" in err.lower()


def test_feed_catalog_and_html_titles():
    cfg = NewsBot2Config()
    flat = flatten_catalog(cfg.feed_catalog)
    assert flat == flatten_catalog(FEED_CATALOG) and len(flat) >= 8
    assert all(u.startswith("https://") for u in flat.values())
    rows = parse_rss("<item><title>Fed&#39;s &amp; Bank</title><link>x</link><pubDate>Wed, 09 Dec 2026 15:00:00 Z</pubDate></item>", "t")
    assert rows[0]["title"] == "Fed's & Bank" and pd.notna(rows[0]["date"])


def test_net_tone_by_day():
    df = pd.DataFrame({"date": ["2026-12-09 10:00", "2026-12-09 11:00", "2026-12-10 09:00"],
                       "tone": ["Bullish", "Bearish", "Bullish"]})
    out = net_tone_by_day(df)
    assert out["net_tone"].tolist() == [0.0, 1.0] and out["items"].tolist() == [2, 1]


def test_collector_merge_skips_duplicates():
    cols = collect_news.COLUMNS
    old = pd.DataFrame([{**dict.fromkeys(cols, ""), "date": "2026-12-09", "source": "SEC", "title": "A", "link": "l1"}])
    new = pd.DataFrame([{**dict.fromkeys(cols, ""), "date": "2026-12-10", "source": "SEC", "title": "A again", "link": "l1"},
                        {**dict.fromkeys(cols, ""), "date": "2026-12-10", "source": "Fed", "title": "B", "link": ""}])
    merged = collect_news.merge(old, new, keep_days=100000)
    assert merged["title"].tolist() == ["B", "A"]


def test_rss_description_becomes_plain_summary():
    rows = parse_rss("<item><title>T</title><description>&lt;p&gt;Rates &amp;amp; jobs&lt;/p&gt;</description></item>", "s")
    assert rows[0]["summary"] == "Rates & jobs"


def test_current_news_chat(bot):
    from src.lite import current_news_chat, current_news_frame, current_news_index
    feed = pd.DataFrame({"source": ["MarketWatch", "MarketWatch", "Federal Reserve"],
                         "title": ["Oil prices tumble as OPEC output fears return", "Oil jumps after Saudi cuts",
                                   "Federal Reserve holds interest rates steady"],
                         "summary": ["Crude futures fell.", "", "The FOMC kept rates unchanged."],
                         "link": ["a", "b", "c"], "date": pd.to_datetime(["2026-12-11", "2026-12-09", "2026-12-10"]),
                         "topic": ["Crude Oil", "Crude Oil", "Interest Rates"], "tone": ["Bearish", "Bullish", "Neutral"]})
    older = feed.iloc[[2]].drop(columns="summary")            # same item collected earlier: kept once
    df = current_news_frame(older, feed)
    assert len(df) == 3 and df["full_text"].str.startswith(("MarketWatch:", "Federal Reserve:")).all()
    chat = current_news_chat(bot, current_news_index(bot, df))
    assert "Oil prices tumble" in chat.process_query("show me oil news")
    narrowed = chat.process_query("only the bearish ones")
    assert "Oil prices tumble" in narrowed and "Saudi" not in narrowed
    assert "Federal Reserve holds" in chat.process_query("latest Federal Reserve news")
    latest_oil = chat.process_query("latest oil news")
    assert latest_oil.index("Oil prices tumble") < latest_oil.index("Saudi")      # newest first


def test_detect_tickers():
    from src.lite import detect_tickers
    assert detect_tickers("what's the latest Tesla news?") == ["TSLA"]
    assert detect_tickers("any news on $crwv and NVDA") == ["CRWV", "NVDA"]
    assert detect_tickers("show me Cerebras, Apple, Ford and Dell") == ["CBRS", "AAPL", "F"]   # capped at 3
    assert detect_tickers("SEC and Fed news on AI") == []                                       # not tickers
    assert detect_tickers("how is HOOD doing", extra=["HOOD"]) == ["HOOD"]
    # "latest" is never an entity filter, even if a headline made "Latest" a graph node
    from src.conversation.query_processor import QueryProcessor
    qp = QueryProcessor(known_entities=["Latest", "Breaking", "Anthropic", "Federal Reserve"])
    assert qp.entity_filter("latest Anthropic news") == ["Anthropic"]
    assert qp.entity_filter("Latest Tesla news") == ["Tesla"]


def test_on_demand_company_news_joins_the_chat(bot):
    from src.lite import (add_to_chat, company_news_frame, current_news_chat, current_news_frame,
                          current_news_index, label_headlines)
    base = pd.DataFrame({"source": ["Federal Reserve"], "title": ["Federal Reserve holds interest rates steady"],
                         "summary": ["The FOMC kept rates unchanged."], "link": ["c"],
                         "date": pd.to_datetime(["2026-12-10"]),
                         "topic": ["Interest Rates"], "tone": ["Neutral"]})
    chat = current_news_chat(bot, current_news_index(bot, current_news_frame(base)))
    news = pd.DataFrame({"date": pd.to_datetime(["2026-12-11"]), "ticker": ["TSLA"], "source": ["Reuters"],
                         "headline": ["Musk's EV maker beats delivery forecasts"], "summary": ["Shares rose."],
                         "url": ["t1"]})
    rows = company_news_frame(label_headlines(bot, news, text_col="headline"))
    assert rows["source"].iloc[0].startswith("Tesla (TSLA)")
    assert add_to_chat(bot, chat, rows) == 1
    assert add_to_chat(bot, chat, rows) == 0                                   # same link: not added twice
    assert "EV maker beats" in chat.process_query("latest Tesla news")
    assert chat.df["content"].str.contains("FOMC kept rates").any()            # older summaries kept


def test_marketaux_fallback(monkeypatch):
    from src.data_processing.market_news import COLUMNS, fetch_news_with_fallback, parse_marketaux
    monkeypatch.delenv("MARKETAUX_API_KEY", raising=False)
    payload = {"data": [{"title": "Anthropic shares rise after Claude launch", "description": "Up 4%.",
                         "url": "m1", "source": "reuters.com", "published_at": "2026-12-11T15:00:00.000000Z"},
                        {"title": ""}]}
    df = parse_marketaux(payload, "ANT")
    assert df["headline"].tolist() == ["Anthropic shares rise after Claude launch"] and df["ticker"][0] == "ANT"
    empty = lambda *a, **k: (pd.DataFrame(columns=COLUMNS), None)          # noqa: E731
    found = lambda *a, **k: (df, None)                                    # noqa: E731
    assert fetch_news_with_fallback("ANT", finnhub=found, marketaux=empty)[2] == "Finnhub"
    assert fetch_news_with_fallback("ANT", finnhub=empty, marketaux=found)[2] == "Finnhub"     # no fallback key
    out, err, provider = fetch_news_with_fallback("ANT", marketaux_key="k", finnhub=empty, marketaux=found)
    assert provider == "Marketaux" and len(out) == 1 and err is None
