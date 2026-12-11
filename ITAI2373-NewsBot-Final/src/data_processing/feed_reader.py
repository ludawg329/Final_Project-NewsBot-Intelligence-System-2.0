"""Live, dated news from RSS feeds (Federal Reserve and SEC by default; more in ``FEED_CATALOG``).

Feeds are read with a declared User-Agent; only the headline, a short description, the date and the link are kept.
A failed feed is reported and skipped, never fatal.
"""
import html
import logging
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

log = logging.getLogger("newsbot2")


def _tag(item, tag):
    m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", item, re.S)
    return html.unescape(re.sub(r"<!\[CDATA\[|\]\]>", "", m.group(1)).strip()) if m else ""


def _plain(fragment, max_chars=400):
    """Description HTML -> short plain text."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", html.unescape(fragment or "")))
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + "..."


def parse_rss(xml, source, limit=None):
    """Parse RSS ``<item>`` elements into rows with source, title, summary, date and link."""
    rows = []
    for item in re.findall(r"<item>(.*?)</item>", xml, re.S)[:limit]:
        rows.append({"source": source, "title": _tag(item, "title"), "summary": _plain(_tag(item, "description")),
                     "link": _tag(item, "link"), "date": pd.to_datetime(_tag(item, "pubDate"), errors="coerce", utc=True)})
    return rows


def _fetch_one(src, url, user_agent, limit, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept": "application/rss+xml, application/xml, text/xml"})
    xml = urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "ignore")
    return parse_rss(xml, src, limit)


def fetch_feed_items(feeds, user_agent, limit=20, timeout=20, workers=8):
    """Download and parse each feed (several at once). Returns ``(DataFrame, errors)``."""
    rows, errors = [], {}
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(feeds) or 1))) as pool:
        futures = {pool.submit(_fetch_one, src, url, user_agent, limit, timeout): src for src, url in feeds.items()}
        for fut, src in futures.items():
            try:
                rows += fut.result()
            except Exception as e:
                errors[src] = f"{type(e).__name__}: {e}"
                log.warning("Feed unavailable (%s): %s", src, e)
    df = pd.DataFrame(rows, columns=["source", "title", "summary", "link", "date"])
    if len(df):
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("America/Chicago").dt.tz_localize(None)
    return df, errors
