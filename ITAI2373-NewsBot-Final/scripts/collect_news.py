"""Collect, analyze and save market news (run by GitHub Actions every 30 minutes).

    python scripts/collect_news.py --out news_history.csv

Each run reads every feed in ``FEED_CATALOG`` (plus Finnhub company news for the tickers in the
``WATCHLIST`` environment variable when ``FINNHUB_API_KEY`` is set), labels new headlines with
topic, confidence and tone, and appends them to the CSV. Duplicates are skipped and the history is
trimmed to the most recent ``--keep-days`` days.
"""
import argparse
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import NewsBot2Config  # noqa: E402
from src.data_processing.feed_reader import fetch_feed_items  # noqa: E402
from src.data_processing.market_news import fetch_company_news  # noqa: E402
from src.lite import build_lite_bot, flatten_catalog, label_headlines  # noqa: E402

COLUMNS = ["collected_at", "date", "kind", "source", "ticker", "title", "summary", "link",
           "topic", "confidence", "review", "tone"]
log = logging.getLogger("collect_news")


def gather(cfg, per_feed=30, days=3):
    """New items from every RSS feed and watchlist ticker. Returns (DataFrame, errors)."""
    feed, errors = fetch_feed_items(flatten_catalog(cfg.feed_catalog), cfg.user_agent, per_feed)
    feed = feed.assign(kind="rss", ticker="")
    parts = [feed]
    tickers = [t.strip() for t in os.getenv("WATCHLIST", "").replace(";", ",").split(",") if t.strip()]
    if tickers and os.getenv("FINNHUB_API_KEY"):
        for t in tickers[:25]:
            news, err = fetch_company_news(t, days=days, limit=30)
            if err:
                errors[f"Finnhub {t}"] = err
                continue
            parts.append(news.rename(columns={"headline": "title", "url": "link"})
                         .assign(kind="ticker")[["date", "kind", "source", "ticker", "title", "summary", "link"]])
    items = pd.concat(parts, ignore_index=True)
    items = items[items["title"].fillna("").str.strip() != ""]
    return items, errors


def merge(history, new, keep_days=180):
    """Append new rows, drop duplicates (same link, or same source and title), keep recent days."""
    allrows = pd.concat([history, new], ignore_index=True)
    allrows["date"] = pd.to_datetime(allrows["date"], errors="coerce")
    allrows["_key"] = allrows["link"].fillna("").where(allrows["link"].fillna("") != "",
                                                        allrows["source"].fillna("") + "|" + allrows["title"].fillna(""))
    allrows = allrows.drop_duplicates("_key", keep="first").drop(columns="_key")
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=keep_days)
    allrows = allrows[allrows["date"].isna() | (allrows["date"] >= cutoff)]
    return allrows.sort_values("date", ascending=False, na_position="last").reset_index(drop=True)[COLUMNS]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="news_history.csv", help="CSV file to append to")
    ap.add_argument("--per-feed", type=int, default=30)
    ap.add_argument("--keep-days", type=int, default=180)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    out = Path(args.out)
    history = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=COLUMNS)
    cfg = NewsBot2Config()
    items, errors = gather(cfg, args.per_feed)
    for src, err in errors.items():
        log.warning("skipped %s: %s", src, err)

    known = set(history["link"].dropna()) | set(history["source"].fillna("") + "|" + history["title"].fillna(""))
    keys = items["link"].fillna("").where(items["link"].fillna("") != "", items["source"] + "|" + items["title"])
    fresh = items[~keys.isin(known)]
    log.info("%d items fetched, %d new", len(items), len(fresh))
    if len(fresh):
        bot = build_lite_bot(cfg, with_dates=False)
        fresh = label_headlines(bot, fresh).assign(
            collected_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"))
    merged = merge(history, fresh.reindex(columns=COLUMNS), args.keep_days)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out, index=False)
    log.info("saved %d rows to %s", len(merged), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
