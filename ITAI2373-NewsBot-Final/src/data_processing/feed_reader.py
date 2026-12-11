"""Live, dated news from official RSS feeds (Federal Reserve, SEC).

Only official feeds are used, with a declared User-Agent; only headline, date and link are kept.
A failed feed is reported and skipped, never fatal.
"""
import logging
import re
import urllib.request

import pandas as pd

log = logging.getLogger("newsbot2")


def _tag(item, tag):
    m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", item, re.S)
    return re.sub(r"<!\[CDATA\[|\]\]>", "", m.group(1)).strip() if m else ""


def parse_rss(xml, source, limit=None):
    """Parse RSS ``<item>`` elements into rows with source, title, date and link."""
    rows = []
    for item in re.findall(r"<item>(.*?)</item>", xml, re.S)[:limit]:
        rows.append({"source": source, "title": _tag(item, "title"), "link": _tag(item, "link"),
                     "date": pd.to_datetime(_tag(item, "pubDate"), errors="coerce", utc=True)})
    return rows


def fetch_feed_items(feeds, user_agent, limit=20, timeout=20):
    """Download and parse each feed. Returns ``(DataFrame, errors)``."""
    rows, errors = [], {}
    for src, url in feeds.items():
        try:
            req = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept": "application/rss+xml, application/xml, text/xml"})
            xml = urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "ignore")
            rows += parse_rss(xml, src, limit)
        except Exception as e:
            errors[src] = f"{type(e).__name__}: {e}"
            log.warning("Feed unavailable (%s): %s", src, e)
    df = pd.DataFrame(rows, columns=["source", "title", "link", "date"])
    if len(df):
        df["date"] = df["date"].dt.tz_convert("America/Chicago").dt.tz_localize(None)
    return df, errors
