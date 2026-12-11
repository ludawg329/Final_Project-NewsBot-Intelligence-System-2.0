"""Recent company news by stock ticker, from Finnhub's company-news API.

Needs a free Finnhub API key (https://finnhub.io), passed in or read from the ``FINNHUB_API_KEY``
environment variable. Never put the key in code or in the repository. The free plan is for
personal use and is rate limited (about 60 calls a minute); check Finnhub's terms before sharing
the data in a public service.
"""
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta

import pandas as pd

API_URL = "https://finnhub.io/api/v1/company-news"
COLUMNS = ["date", "ticker", "source", "headline", "summary", "url"]
_TICKER = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


def clean_ticker(symbol):
    """Upper-case and check a ticker such as ``tsla`` -> ``TSLA``. Raises ValueError if it looks wrong."""
    s = str(symbol or "").strip().upper().lstrip("$")
    if not _TICKER.match(s):
        raise ValueError(f"'{symbol}' doesn't look like a stock ticker (for example TSLA or BRK.B).")
    return s


def parse_company_news(items, ticker, limit=50):
    """Turn Finnhub's JSON list into a tidy DataFrame (newest first, duplicates removed)."""
    rows = []
    for it in items or []:
        headline = str(it.get("headline") or "").strip()
        if not headline:
            continue
        ts = it.get("datetime")
        when = pd.to_datetime(ts, unit="s", utc=True, errors="coerce") if ts else pd.NaT
        rows.append({"date": when, "ticker": ticker, "source": it.get("source") or "",
                     "headline": headline, "summary": str(it.get("summary") or "").strip(), "url": it.get("url") or ""})
    df = pd.DataFrame(rows, columns=COLUMNS)
    if len(df):
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("America/Chicago").dt.tz_localize(None)
        df = df.drop_duplicates("headline").sort_values("date", ascending=False).head(limit).reset_index(drop=True)
    return df


def fetch_company_news(symbol, days=7, api_key=None, limit=50, timeout=20):
    """Recent news for one ticker.

    Args:
        symbol: stock ticker, e.g. ``"TSLA"``.
        days: how far back to look (1-30).
        api_key: Finnhub key; defaults to the ``FINNHUB_API_KEY`` environment variable.
        limit: maximum number of articles returned.

    Returns:
        ``(DataFrame, error)``: ``error`` is None on success or a short message to show the user.
    """
    try:
        ticker = clean_ticker(symbol)
    except ValueError as e:
        return pd.DataFrame(columns=COLUMNS), str(e)
    key = api_key or os.getenv("FINNHUB_API_KEY", "")
    if not key:
        return pd.DataFrame(columns=COLUMNS), "No Finnhub API key is set (FINNHUB_API_KEY)."
    days = max(1, min(int(days), 30))
    to, frm = date.today(), date.today() - timedelta(days=days)
    query = urllib.parse.urlencode({"symbol": ticker, "from": frm.isoformat(), "to": to.isoformat(), "token": key})
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{API_URL}?{query}", headers={"Accept": "application/json"}),
                                    timeout=timeout) as resp:
            items = json.loads(resp.read().decode("utf-8", "ignore"))
    except urllib.error.HTTPError as e:
        msg = {401: "Finnhub rejected the API key.", 403: "This ticker or data needs a paid Finnhub plan.",
               429: "Finnhub rate limit reached; wait a minute and try again."}.get(e.code, f"Finnhub error (HTTP {e.code}).")
        return pd.DataFrame(columns=COLUMNS), msg
    except Exception as e:  # network problems, bad JSON
        return pd.DataFrame(columns=COLUMNS), f"Could not reach Finnhub ({type(e).__name__})."
    if isinstance(items, dict):  # Finnhub sends {"error": "..."} for some problems
        return pd.DataFrame(columns=COLUMNS), str(items.get("error") or "Unexpected response from Finnhub.")
    return parse_company_news(items, ticker, limit), None
