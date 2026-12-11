"""NewsBot "lite" build for small servers (the Streamlit web app and the GitHub news collector).

Lite mode keeps everything that needs no large model download: LSA embeddings instead of mpnet,
no MarianMT translation and a regex entity finder instead of spaCy. Tone still uses the Financial
PhraseBank model when it can be downloaded (VADER or a word list otherwise).
"""
import pandas as pd

from config.settings import NewsBot2Config

from .analysis.sentiment_analyzer import SentimentEvolutionTracker
from .conversation.response_generator import ConversationalInterface
from .data_processing.data_validator import attach_reuters_dates, load_articles
from .language_models.embeddings import SemanticSearchEngine
from .language_models.generator import ContentEnhancer
from .multilingual.cross_lingual_analyzer import MultilingualProcessor
from .newsbot_system import NewsBot2IntegratedSystem


def build_lite_bot(config=None, with_dates=True):
    """Train NewsBot in lite mode (about a minute on a small server)."""
    cfg = config or NewsBot2Config()
    df = load_articles(cfg.data_csv)
    if with_dates:
        try:                                # 1987 dates let the chat answer "how did tone change over time"
            df = attach_reuters_dates(df, cfg.dates_csv)
        except Exception:
            pass
    bot = NewsBot2IntegratedSystem(cfg).build(df=df, fast=True)
    tone = SentimentEvolutionTracker(bot.prep, download=True)
    if tone.backend != bot.tone.backend:    # PhraseBank (or VADER) beats the word list: rebuild what uses tone
        bot.tone = tone
        bot.df["tone"] = tone.predict(bot.df["full_text"].tolist())
        bot.search = SemanticSearchEngine(bot.df, bot.embedder, bot.E)
        bot.enhancer = ContentEnhancer(bot.search, bot.graph, bot.entities)
        classify = lambda texts: bot.classifier.predict(list(texts))  # noqa: E731
        bot.multilingual = MultilingualProcessor(classify, tone.predict, None)
    bot.multilingual.translator.available = False
    return bot


def label_headlines(bot, df, text_col="title"):
    """Add topic, confidence, review flag and tone columns to a table of headlines."""
    out = df.copy()
    if not len(out):
        return out.assign(topic=[], confidence=[], review=[], tone=[])
    texts = out[text_col].fillna("").astype(str).tolist()
    labs = bot.classifier.predict(texts)
    out["topic"] = [x["topic"] for x in labs]
    out["confidence"] = [round(float(x["confidence"]), 3) for x in labs]
    out["review"] = [bool(x["review"]) for x in labs]
    out["tone"] = bot.tone.predict(texts)
    return out


def flatten_catalog(catalog):
    """``{group: {name: url}}`` -> ``{name: url}``."""
    return {name: url for group in catalog.values() for name, url in group.items()}


def net_tone_by_day(df, date_col="date", tone_col="tone"):
    """Daily share of bullish minus bearish items (a simple market-mood line)."""
    if not len(df):
        return pd.DataFrame(columns=["net_tone", "items"])
    d = df.dropna(subset=[date_col]).copy()
    d["day"] = pd.to_datetime(d[date_col]).dt.floor("D")
    score = d[tone_col].map({"Bullish": 1, "Bearish": -1}).fillna(0)
    g = score.groupby(d["day"])
    return pd.DataFrame({"net_tone": g.mean().round(3), "items": g.size()})


def current_news_frame(*tables):
    """Combine collected history and live feed tables into one de-duplicated article table.

    Each input needs ``title``, ``source``, ``date``, ``topic``, ``tone`` and optionally ``summary``
    and ``link``. The result has the columns the chat expects (``title``, ``full_text``, ``category``,
    ``tone``, ``date``, ``content``), newest first. ``full_text`` starts with the source name, so questions such
    as "SEC news" or "only the Bank of England" match it.
    """
    parts = [t for t in tables if t is not None and len(t)]
    if not parts:
        return pd.DataFrame(columns=["title", "content", "full_text", "category", "tone", "date", "source", "link"])
    df = pd.concat(parts, ignore_index=True)
    for col in ("summary", "link", "source"):
        if col not in df:
            df[col] = ""
    df = df[df["title"].fillna("").str.strip() != ""].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["key"] = df["link"].fillna("").where(df["link"].fillna("") != "", df["source"].fillna("") + "|" + df["title"])
    df = df.sort_values("date", ascending=False, na_position="last").drop_duplicates("key").drop(columns="key")
    summary = df["summary"].fillna("").astype(str).str.strip()
    df["content"] = (df["title"].str.strip().str.rstrip(".") + ". " + summary).str.strip()
    df["full_text"] = (df["source"].fillna("") + ": " + df["content"]).str.strip()
    df["category"] = df["topic"]
    cols = ["title", "content", "full_text", "category", "tone", "date", "source", "link"]
    return df[cols].reset_index(drop=True)


def current_news_index(bot, df, graph_sample=600):
    """Vectors, search engine and entity graph for a current-news table (built once, then shared)."""
    vectors = bot.embedder.encode(df["full_text"].tolist())
    search = SemanticSearchEngine(df, bot.embedder, vectors)
    graph = bot.entities.build_knowledge_graph(df["full_text"].head(graph_sample).tolist()) if len(df) else None
    return {"df": df, "search": search, "graph": graph}


def current_news_chat(bot, index, results_dir=None):
    """A conversation over current news, with its own memory."""
    return ConversationalInterface(index["df"], index["search"], bot.summarizer, bot.entities, index["graph"],
                                   results_dir=results_dir or bot.cfg.results_dir)


# --- On-demand company news for the chat ------------------------------------------------------
# Company names people type -> ticker. Bare upper-case tickers are only trusted when they appear in
# this map or in the WATCHLIST; anything written as $XYZ is always treated as a ticker.
COMPANY_TICKERS = {
    "tesla": "TSLA", "nvidia": "NVDA", "apple": "AAPL", "microsoft": "MSFT", "google": "GOOGL",
    "alphabet": "GOOGL", "amazon": "AMZN", "meta platforms": "META", "facebook": "META",
    "anthropic": "ANT", "cerebras": "CBRS", "coreweave": "CRWV", "spacex": "SPCX", "palantir": "PLTR",
    "oracle": "ORCL", "intel": "INTC", "micron": "MU", "broadcom": "AVGO", "qualcomm": "QCOM",
    "tsmc": "TSM", "taiwan semiconductor": "TSM", "asml": "ASML", "applied materials": "AMAT",
    "robinhood": "HOOD", "coinbase": "COIN", "microstrategy": "MSTR", "texas instruments": "TXN",
    "netflix": "NFLX", "paypal": "PYPL", "arm holdings": "ARM", "super micro": "SMCI",
    "supermicro": "SMCI", "marvell": "MRVL", "dell": "DELL", "vertiv": "VRT", "salesforce": "CRM",
    "snowflake": "SNOW", "uber": "UBER", "disney": "DIS", "boeing": "BA", "ford": "F",
    "general motors": "GM", "walmart": "WMT", "jpmorgan": "JPM", "berkshire": "BRK.B",
    "shopify": "SHOP", "sofi": "SOFI", "rivian": "RIVN", "gamestop": "GME", "starbucks": "SBUX",
    "nike": "NKE", "costco": "COST", "exxon": "XOM", "chevron": "CVX", "ast spacemobile": "ASTS",
}
_NOT_TICKERS = {"AI", "SEC", "FED", "CEO", "CFO", "US", "USA", "ECB", "IPO", "ETF", "GDP", "CPI", "OPEC",
                "EU", "UK", "FOMC", "BLS", "CFTC", "BOE", "API", "AND", "OR", "THE", "NEWS", "I", "A"}


def detect_tickers(question, extra=(), limit=3):
    """Tickers a chat question asks about: ``$TSLA``, a known ticker such as ``NVDA``, or a name such as "Tesla".

    Args:
        question: the user's text.
        extra: more tickers to trust when written bare (e.g. the WATCHLIST).
        limit: at most this many tickers (each one is an API call).
    """
    import re
    q = str(question or "")
    found = []                                  # (position in the question, ticker)
    known = set(COMPANY_TICKERS.values()) | {str(t).strip().upper() for t in extra if str(t).strip()}
    for m in re.finditer(r"\$([A-Za-z][A-Za-z0-9.\-]{0,9})", q):
        found.append((m.start(), m.group(1).upper()))
    for m in re.finditer(r"\b([A-Z][A-Z0-9]{0,4}(?:\.[AB])?)\b", q):
        tok = m.group(1)
        if tok in known and tok not in _NOT_TICKERS and q[max(m.start() - 1, 0)] != "$":
            found.append((m.start(), tok))
    low = q.lower()
    for name, tick in COMPANY_TICKERS.items():
        for m in re.finditer(rf"\b{re.escape(name)}\b", low):
            found.append((m.start(), tick))
    out = []
    for _, t in sorted(found):
        if t not in out:
            out.append(t)
    return out[:limit]


def company_news_frame(labeled, names=None):
    """Turn labeled Finnhub rows into rows ``current_news_frame`` accepts.

    The ticker and company name go into ``source``, so "Tesla news" still matches a headline that
    only says "Musk" or "the EV maker".
    """
    if labeled is None or not len(labeled):
        return pd.DataFrame(columns=["title", "summary", "source", "date", "link", "topic", "tone"])
    rev = {v: k.title() for k, v in COMPANY_TICKERS.items()}
    if names:
        rev.update(names)
    who = labeled["ticker"].map(lambda t: f"{rev[t]} ({t})" if t in rev else t)
    return pd.DataFrame({"title": labeled["headline"], "summary": labeled["summary"],
                         "source": who + " · " + labeled["source"].fillna(""), "date": labeled["date"],
                         "link": labeled["url"], "topic": labeled["topic"], "tone": labeled["tone"]})


def add_to_chat(bot, chat, rows):
    """Add new articles to a running chat (its memory is kept). Returns how many were new."""
    if rows is None or not len(rows):
        return 0
    new = current_news_frame(rows)
    links = set(chat.df["link"].fillna("")) - {""}
    new = new[~new["link"].fillna("").isin(links) & ~new["title"].isin(set(chat.df["title"]))]
    if not len(new):
        return 0
    df = pd.concat([chat.df, new], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    chat.df = df.sort_values("date", ascending=False, na_position="last").reset_index(drop=True)
    chat.search = SemanticSearchEngine(chat.df, bot.embedder, bot.embedder.encode(chat.df["full_text"].tolist()))
    return len(new)
