"""NewsBot 2.0 web app (Streamlit).

Run locally from the ITAI2373-NewsBot-Final folder:
    pip install -r app/requirements.txt
    streamlit run app/streamlit_app.py

Live app: https://newsbot-waynelu-v2.streamlit.app/ (Streamlit Community Cloud, free tier).
The web version runs in "lite" mode so it fits the free hosting memory (see ``src/lite.py``).

Optional secrets (Streamlit app Settings > Secrets):  FINNHUB_API_KEY = "your free finnhub.io key"
enables the Ticker news tab and company lookups in the chat; MARKETAUX_API_KEY = "your free marketaux.com key"
adds a fallback for tickers Finnhub has no news for. The News history tab reads the CSV that the GitHub Actions job
(.github/workflows/collect-news.yml) saves to the ``news-data`` branch every 30 minutes.
"""
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]          # .../ITAI2373-NewsBot-Final
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import DISCLAIMER, FEED_CATALOG  # noqa: E402
from src.conversation.response_generator import ConversationalInterface  # noqa: E402
from src.data_processing.feed_reader import fetch_feed_items  # noqa: E402
from src.data_processing.market_news import fetch_news_with_fallback  # noqa: E402
from src.lite import (add_to_chat, build_lite_bot, company_news_frame, current_news_chat,  # noqa: E402
                      current_news_frame, current_news_index, detect_tickers, flatten_catalog,
                      label_headlines, net_tone_by_day)

REPO_URL = "https://github.com/ludawg329/Final_Project-NewsBot-Intelligence-System-2.0"
HISTORY_URL = ("https://raw.githubusercontent.com/ludawg329/Final_Project-NewsBot-Intelligence-System-2.0/"
               "news-data/news_history.csv")
st.set_page_config(page_title="NewsBot 2.0", page_icon="📰", layout="wide")


# ----------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training NewsBot on 1,703 Reuters articles (about a minute on first load)...")
def load_bot():
    """Build NewsBot once per server and share it between visitors (read-only use)."""
    return build_lite_bot()


def secret(name):
    try:
        return st.secrets.get(name, "") or os.getenv(name, "")
    except Exception:          # no secrets file (e.g. running locally)
        return os.getenv(name, "")


def finnhub_key():
    return secret("FINNHUB_API_KEY")


@st.cache_data(show_spinner=False)
def held_out_accuracy(_bot):
    return _bot.evaluate()["accuracy"]


@st.cache_data(ttl=600, show_spinner="Fetching feeds...")
def cached_feed(feeds_items, limit):
    """Feeds are cached for 10 minutes so many visitors don't hammer the publishers' servers."""
    bot = load_bot()
    feed, errors = fetch_feed_items(dict(feeds_items), bot.cfg.user_agent, limit)
    return label_headlines(bot, feed), errors


@st.cache_data(ttl=600, show_spinner="Fetching company news...")
def cached_ticker_news(symbol, days):
    """Finnhub first, Marketaux as a fallback. Returns (labeled news, error, provider)."""
    news, err, provider = fetch_news_with_fallback(symbol, days, finnhub_key=finnhub_key(),
                                                   marketaux_key=secret("MARKETAUX_API_KEY"))
    if err or not len(news):
        return news, err, provider
    bot = load_bot()
    text = (news["headline"] + ". " + news["summary"]).str.strip(". ")
    labeled = label_headlines(bot, news.assign(text=text), text_col="text").drop(columns="text")
    return labeled, None, provider


@st.cache_data(ttl=600, show_spinner="Loading collected news...")
def load_history():
    try:
        h = pd.read_csv(HISTORY_URL)
        h["date"] = pd.to_datetime(h["date"], errors="coerce")
        return h, None
    except Exception as e:
        return pd.DataFrame(), type(e).__name__


@st.cache_resource(ttl=1800, show_spinner="Indexing current news (collected history + live feeds)...")
def current_index():
    """Search index over the collected history plus the latest items from every feed (rebuilt every 30 min)."""
    bot = load_bot()
    hist, _ = load_history()
    feed, _ = cached_feed(tuple(sorted(flatten_catalog(FEED_CATALOG).items())), 20)
    df = current_news_frame(hist, feed)
    return current_news_index(bot, df) if len(df) else None


def chat_for_session(bot, mode):
    """One conversation memory per visitor and per source, so follow-ups don't mix between users."""
    if mode == "current":
        index = current_index()
        if index is None:
            return None
        if st.session_state.get("chat_current_index") is not index:      # data refreshed: start a new memory
            st.session_state.chat_current = current_news_chat(bot, index)
            st.session_state.chat_current_index = index
            st.session_state.history_current = []
            st.session_state.fetched_tickers = set()
        return st.session_state.chat_current
    if "chat_archive" not in st.session_state:
        st.session_state.chat_archive = ConversationalInterface(bot.df, bot.search, bot.summarizer, bot.entities,
                                                                bot.graph, results_dir=bot.cfg.results_dir)
        st.session_state.history_archive = []
    return st.session_state.chat_archive


def pull_company_news(bot, chat, question):
    """On demand: when a question names a company or ticker, add its last 7 days of news to the chat."""
    tickers = detect_tickers(question)
    if not tickers:
        return ""
    if not finnhub_key():
        return "(Company lookup is off: no Finnhub key is set, so this answer uses collected news only.)"
    done = st.session_state.setdefault("fetched_tickers", set())
    notes = []
    for t in tickers:
        if t in done:
            continue
        done.add(t)
        news, err, provider = cached_ticker_news(t, 7)
        if err:
            notes.append(f"{t}: {err}")
        elif not len(news):
            notes.append(f"{t}: no headlines in the last 7 days")
        else:
            added = add_to_chat(bot, chat, company_news_frame(news))
            notes.append(f"{t}: {len(news)} headlines from {provider} ({added} new)")
    return ("Fetched company news. " + "; ".join(notes) + ".") if notes else ""


TONE_ICON = {"Bullish": "🟢 Bullish", "Bearish": "🔴 Bearish", "Neutral": "⚪ Neutral"}


def show_analysis(r):
    if "error" in r:
        st.error(r["error"])
        return
    c, s, lang = r["classification"], r["sentiment"], r["language"]
    a, b, d, e = st.columns([3, 2, 2, 1])
    a.markdown(f"**Topic**  \n### {c['topic']}")
    b.markdown(f"**Confidence**  \n### {c['confidence']:.0%}")
    d.markdown(f"**Tone**  \n### {TONE_ICON.get(s['tone'], s['tone'])}")
    e.markdown(f"**Language**  \n### {lang['code']}")
    if c["review"]:
        st.warning("Low confidence: this label should be checked by a person (the review flag).")
    if lang["code"] not in ("en", "unknown"):
        st.info("Translation is turned off in the web version, so non-English text is analyzed as written. "
                "Run the notebooks for MarianMT translation.")
    st.markdown(f"**Summary:** {r['summary']}")
    left, right = st.columns(2)
    with left:
        if c.get("alternatives"):
            st.markdown("**Other possible topics:** " + ", ".join(f"{t} ({p:.0%})" for t, p in c["alternatives"]))
        if c.get("themes"):
            st.markdown("**Themes:** " + ", ".join(c["themes"]))
        if r["entities"]:
            st.markdown("**Entities**")
            st.dataframe(pd.DataFrame(r["entities"]), hide_index=True)
        if r["relationships"]:
            st.markdown("**Relationships found:** " + "; ".join(" → ".join(map(str, x)) for x in r["relationships"]))
    with right:
        if s.get("drivers"):
            st.markdown("**Sentences behind the tone**")
            for dr in s["drivers"][:3]:
                st.caption(str(dr))
        if r["topics"]:
            st.markdown("**Hidden topics (NMF):** " + ", ".join(f"{name} ({w:.0%})" for _, w, name in r["topics"] if w > 0))
        enh = r.get("enhancements") or {}
        if enh.get("terms_explained"):
            st.markdown("**Terms explained**")
            for term, meaning in enh["terms_explained"].items():
                st.caption(f"**{term}**: {meaning}")
        if enh.get("key_numbers"):
            st.markdown("**Key numbers:** " + ", ".join(enh["key_numbers"]))
        if enh.get("related_articles"):
            st.markdown("**Related articles in the 1987 set**")
            for x in enh["related_articles"]:
                st.caption(f"{x['title']} · {x['category']} · similarity {x['score']:.2f}")


# ----------------------------------------------------------------------------------------------
bot = load_bot()

with st.sidebar:
    st.title("📰 NewsBot 2.0")
    st.caption("NLP news intelligence: topics with confidence, tone, entities, summaries, live feeds, "
               "ticker news, a collected news history and a question-and-answer interface.")
    st.markdown(f"[Source code on GitHub]({REPO_URL})")
    st.divider()
    st.markdown("**Web (lite) mode**")
    st.caption(f"Embeddings: {bot.embedder.backend} · Tone: {bot.tone.backend} · "
               f"Held-out topic accuracy: {held_out_accuracy(bot):.1%}")
    st.caption("Trained on 1987 Reuters business news in six market topics, so modern topics "
               "(AI chips, crypto, EVs) can be mislabeled. Check anything flagged for review.")
    st.divider()
    st.caption(f"⚠️ {DISCLAIMER} Tone is a signal, not a trading trigger.")
    st.caption("ITAI 2373 Final Project · Wayne Lu · MIT License")

tab_one, tab_batch, tab_ticker, tab_feed, tab_hist, tab_chat, tab_about = st.tabs(
    ["🔎 Analyze an article", "📋 Batch headlines", "🏷️ Ticker news", "📡 Live feeds", "🗂️ News history",
     "💬 Ask NewsBot", "ℹ️ About"])

with tab_one:
    st.subheader("Analyze any article or headline")
    title = st.text_input("Title (optional)")
    text = st.text_area("Article text", height=200,
                        placeholder="Paste a news article or headline, e.g. 'Oil prices jumped 4% after OPEC "
                                    "agreed to extend output cuts, lifting energy shares.'")
    if st.button("Analyze", type="primary"):
        show_analysis(bot.comprehensive_analysis(text, title))

with tab_batch:
    st.subheader("Analyze many headlines at once")
    st.caption("One headline per line, or upload a CSV with a `title` column (up to 500 rows).")
    lines = st.text_area("Headlines", height=180,
                         placeholder="Fed holds rates steady, signals two cuts next year\n"
                                     "Oil jumps 4% after OPEC+ extends output cuts\n"
                                     "Tesla shares slide as deliveries miss estimates")
    upload = st.file_uploader("…or upload a CSV", type="csv")
    if st.button("Analyze batch", type="primary"):
        items = [x.strip() for x in lines.splitlines() if x.strip()]
        if upload is not None:
            up = pd.read_csv(upload)
            col = "title" if "title" in up.columns else up.columns[0]
            items += up[col].dropna().astype(str).tolist()
        items = items[:500]
        if not items:
            st.warning("Add at least one headline.")
        else:
            out = bot.batch_analysis(items)
            st.dataframe(out, hide_index=True)
            if "tone" in out:
                st.markdown("**Tone mix**")
                st.bar_chart(out["tone"].value_counts())
            st.download_button("Download results (CSV)", out.to_csv(index=False), "newsbot_batch.csv", "text/csv")

with tab_ticker:
    st.subheader("Recent news for a stock ticker")
    st.caption("Company news from Finnhub's free API (Marketaux as a fallback when set up), labeled with topic and "
               "tone. Personal use; check each provider's terms.")
    c1, c2 = st.columns([2, 1])
    symbol = c1.text_input("Ticker", placeholder="e.g. TSLA, AAPL, NVDA").strip()
    days = c2.slider("Days back", 1, 30, 7)
    if not finnhub_key():
        st.info("Ticker news needs a free Finnhub API key. The app owner adds it in the Streamlit app settings "
                "under Secrets as FINNHUB_API_KEY (see docs/deployment_guide.md).")
    elif symbol:
        news, err, provider = cached_ticker_news(symbol.upper(), days)
        if err:
            st.warning(err)
        elif not len(news):
            st.info(f"No news for {symbol.upper()} in the last {days} days.")
        else:
            st.markdown(f"**{len(news)} articles** from {provider} · tone mix")
            st.bar_chart(news["tone"].value_counts())
            daily = net_tone_by_day(news)
            if len(daily) > 1:
                st.markdown("**Net tone by day** (share bullish minus share bearish)")
                st.line_chart(daily["net_tone"])
            cols = ["date", "source", "headline", "topic", "confidence", "review", "tone", "url"]
            st.dataframe(news[cols], hide_index=True, column_config={"url": st.column_config.LinkColumn("url")})
            st.download_button("Download (CSV)", news.to_csv(index=False), f"{symbol.upper()}_news.csv", "text/csv")
            pick = st.selectbox("Analyze one article in depth", news["headline"].tolist(), index=None)
            if pick:
                row = news[news["headline"] == pick].iloc[0]
                show_analysis(bot.comprehensive_analysis(f"{row['headline']}. {row['summary']}", row["headline"]))

with tab_feed:
    st.subheader("Live RSS feeds")
    st.caption("Latest items from free RSS feeds, labeled with topic and tone. Refreshed at most every 10 minutes. "
               "Headlines link back to the publisher.")
    picked = {}
    cols = st.columns(len(FEED_CATALOG))
    for col, (group, feeds_in_group) in zip(cols, FEED_CATALOG.items()):
        default = list(feeds_in_group) if group != "Market news" else list(feeds_in_group)[:1]
        chosen = col.multiselect(group, list(feeds_in_group), default=default)
        picked.update({name: feeds_in_group[name] for name in chosen})
    with st.expander("Add another RSS feed"):
        name = st.text_input("Feed name", placeholder="e.g. Company investor relations")
        url = st.text_input("RSS URL", placeholder="https://...")
        if name and url.startswith(("http://", "https://")):
            picked[name] = url
    limit = st.slider("Items per feed", 5, 30, 10)
    if not picked:
        st.info("Pick at least one feed.")
    else:
        feed, errors = cached_feed(tuple(sorted(picked.items())), limit)
        for src, err in (errors or {}).items():
            st.warning(f"{src} feed unavailable right now ({err.split(':')[0]}).")
        if len(feed):
            f1, f2 = st.columns(2)
            tones = f1.multiselect("Tone", sorted(feed["tone"].unique()), default=sorted(feed["tone"].unique()))
            words = f2.text_input("Search headlines", placeholder="e.g. inflation")
            view = feed[feed["tone"].isin(tones)]
            if words:
                view = view[view["title"].str.contains(words, case=False, na=False, regex=False)]
            cols = [c for c in ["source", "date", "title", "topic", "confidence", "review", "tone", "link"] if c in view]
            st.dataframe(view.sort_values("date", ascending=False)[cols], hide_index=True,
                         column_config={"link": st.column_config.LinkColumn("link")})
            st.markdown("**Tone by source**")
            st.bar_chart(pd.crosstab(feed["source"], feed["tone"]))
        else:
            st.info("No feed items right now. Try again in a few minutes.")

with tab_hist:
    st.subheader("Collected news history")
    st.caption("Saved every 30 minutes by the GitHub Actions news job (.github/workflows/collect-news.yml), "
               "so you can search past headlines and watch tone over time.")
    hist, err = load_history()
    if err or not len(hist):
        st.info("No collected news yet. The GitHub news job creates the history on its first run.")
    else:
        h1, h2, h3 = st.columns(3)
        sources = h1.multiselect("Source", sorted(hist["source"].dropna().unique()))
        topics = h2.multiselect("Topic", sorted(hist["topic"].dropna().unique()))
        words = h3.text_input("Search", placeholder="e.g. rates, TSLA")
        view = hist
        if sources:
            view = view[view["source"].isin(sources)]
        if topics:
            view = view[view["topic"].isin(topics)]
        if words:
            hay = view["title"].fillna("") + " " + view["ticker"].fillna("")
            view = view[hay.str.contains(words, case=False, regex=False)]
        st.markdown(f"**{len(view):,} items** (of {len(hist):,} collected, "
                    f"{hist['date'].min():%b %d} to {hist['date'].max():%b %d})")
        daily = net_tone_by_day(view)
        if len(daily) > 1:
            st.markdown("**Net tone by day** (share bullish minus share bearish)")
            st.line_chart(daily["net_tone"])
        st.markdown("**Topic mix**")
        st.bar_chart(view["topic"].value_counts())
        cols = [c for c in ["date", "source", "ticker", "title", "topic", "confidence", "tone", "link"] if c in view]
        st.dataframe(view[cols].head(500), hide_index=True, column_config={"link": st.column_config.LinkColumn("link")})
        st.download_button("Download history (CSV)", view.to_csv(index=False), "news_history.csv", "text/csv")

with tab_chat:
    st.subheader("Ask NewsBot")
    source = st.radio("Search in", ["Current news", "1987 Reuters archive"], horizontal=True,
                      help="Current news = every headline the GitHub job has collected plus the latest items from "
                           "all feeds. The archive = the 1,703 Reuters articles NewsBot was trained on.")
    mode = "current" if source == "Current news" else "archive"
    if mode == "current":
        st.caption('Try: "latest Tesla news", "any news on $CRWV", "show me bearish oil news this week", '
                   '"only the bullish ones", "summarize the first one", "what\'s new from the SEC". '
                   'Name a company or ticker and NewsBot fetches its last 7 days of news first.')
    else:
        st.caption('Try: "show me bearish oil news", "only the bullish ones", "summarize the first one", '
                   '"compare oil and trade tone", "how did oil tone change over time", "how is Japan connected to OPEC".')
    chat = chat_for_session(bot, mode)
    if chat is None:
        st.info("No current news is available yet. Try again in a few minutes.")
    else:
        if mode == "current":
            n = len(chat.df)
            st.caption(f"Searching {n:,} current headlines (titles and short descriptions, not full articles).")
        key = f"history_{mode}"
        for role, msg in st.session_state[key]:
            with st.chat_message(role):
                st.markdown(msg if role == "user" else f"```\n{msg}\n```")
        question = st.chat_input("Ask a question")
        if question:
            note = ""
            if mode == "current":
                with st.spinner("Checking for company news..."):
                    note = pull_company_news(bot, chat, question)
            answer = chat.process_query(question)
            if note:
                answer = note + "\n\n" + answer
            st.session_state[key] += [("user", question), ("assistant", answer)]
            st.rerun()
        if st.session_state[key] and st.button("Clear conversation"):
            for k in (f"chat_{mode}", key, "chat_current_index", "fetched_tickers"):
                st.session_state.pop(k, None)
            st.rerun()

with tab_about:
    st.subheader("About NewsBot 2.0")
    st.markdown(f"""
NewsBot 2.0 is my final project for **ITAI 2373 Natural Language Processing** (Houston City College).
It combines four modules:

- **Content analysis:** two-level topic classifier with confidence scores and a review flag, NMF topic discovery,
  tone analysis and an entity relationship graph.
- **Language understanding:** extractive summaries, search by meaning and automatic related-article suggestions.
- **Multilingual:** language detection (translation runs in the notebooks; it is off here to fit free hosting).
- **Conversation:** plain-English questions with filters and follow-ups, over current news or the 1987 archive.
- **Live market news:** free RSS feeds (central banks, regulators, economic data, market news), company news by
  ticker (Finnhub, with Marketaux as a backup), on-demand company lookups in the chat, and a news history
  collected every 30 minutes by a GitHub Actions job.

**Data:** 1,703 Reuters-21578 business articles (1987) in six market topics; Financial PhraseBank
(CC BY-NC-SA 3.0, non-commercial) for the tone model; free RSS feeds and Finnhub/Marketaux company news for live items.

**Full version:** the notebooks in the [GitHub repository]({REPO_URL}) run the full models
(mpnet sentence embeddings, MarianMT translation, spaCy entities).

*{DISCLAIMER}*
""")
