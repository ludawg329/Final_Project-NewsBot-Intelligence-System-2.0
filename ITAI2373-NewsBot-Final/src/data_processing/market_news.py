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


# --- Fallback: Marketaux -------------------------------------------------------------------------
# Used only when Finnhub returns nothing for a ticker (for example a very recent listing). The free
# Marketaux plan allows about 100 requests a day and 3 articles per request, so it is not used by the
# scheduled news job, only for on-demand lookups. Key: ``MARKETAUX_API_KEY`` (never in code).
MARKETAUX_URL = "https://api.marketaux.com/v1/news/all"


def parse_marketaux(payload, ticker, limit=50):
    """Turn Marketaux's ``{"data": [...]}`` response into the same table as ``parse_company_news``."""
    rows = []
    for it in (payload or {}).get("data", []) or []:
        title = str(it.get("title") or "").strip()
        if not title:
            continue
        summary = str(it.get("description") or it.get("snippet") or "").strip()
        rows.append({"date": pd.to_datetime(it.get("published_at"), utc=True, errors="coerce"), "ticker": ticker,
                     "source": it.get("source") or "", "headline": title, "summary": summary, "url": it.get("url") or ""})
    df = pd.DataFrame(rows, columns=COLUMNS)
    if len(df):
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("America/Chicago").dt.tz_localize(None)
        df = df.drop_duplicates("headline").sort_values("date", ascending=False).head(limit).reset_index(drop=True)
    return df


def fetch_marketaux_news(symbol, days=7, api_key=None, limit=3, timeout=20):
    """Recent news for one ticker from Marketaux. Returns ``(DataFrame, error)`` like ``fetch_company_news``."""
    try:
        ticker = clean_ticker(symbol)
    except ValueError as e:
        return pd.DataFrame(columns=COLUMNS), str(e)
    key = api_key or os.getenv("MARKETAUX_API_KEY", "")
    if not key:
        return pd.DataFrame(columns=COLUMNS), "No Marketaux API key is set (MARKETAUX_API_KEY)."
    since = (date.today() - timedelta(days=max(1, min(int(days), 30)))).isoformat()
    query = urllib.parse.urlencode({"symbols": ticker, "filter_entities": "true", "language": "en",
                                    "published_after": since, "limit": limit, "api_token": key})
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{MARKETAUX_URL}?{query}",
                                                           headers={"Accept": "application/json"}),
                                    timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", "ignore"))
    except urllib.error.HTTPError as e:
        msg = {401: "Marketaux rejected the API key.", 402: "Marketaux daily limit reached.",
               429: "Marketaux rate limit reached; wait a minute and try again."}.get(e.code, f"Marketaux error (HTTP {e.code}).")
        return pd.DataFrame(columns=COLUMNS), msg
    except Exception as e:
        return pd.DataFrame(columns=COLUMNS), f"Could not reach Marketaux ({type(e).__name__})."
    return parse_marketaux(payload, ticker, limit), None


def fetch_news_with_fallback(symbol, days=7, finnhub_key=None, marketaux_key=None, limit=50,
                             finnhub=None, marketaux=None):
    """Finnhub first; Marketaux only if Finnhub has no articles (or fails) and a Marketaux key is set.

    Returns ``(DataFrame, error, provider)`` where ``provider`` is ``"Finnhub"``, ``"Marketaux"`` or ``None``.
    ``finnhub`` and ``marketaux`` let tests pass fake fetchers.
    """
    finnhub = finnhub or fetch_company_news
    marketaux = marketaux or fetch_marketaux_news
    df, err = finnhub(symbol, days, api_key=finnhub_key, limit=limit)
    if len(df):
        return df, None, "Finnhub"
    mkey = marketaux_key or os.getenv("MARKETAUX_API_KEY", "")
    if not mkey or (err and "ticker" in err.lower()):        # no fallback key, or not a real ticker
        return df, err, ("Finnhub" if not err else None)
    df2, err2 = marketaux(symbol, days, api_key=mkey)
    if len(df2):
        return df2, None, "Marketaux"
    return df2, (err2 or err), None
