"""NewsBot 2.0 web app (Streamlit).

Run locally from the ITAI2373-NewsBot-Final folder:
    pip install -r app/requirements.txt
    streamlit run app/streamlit_app.py

Deploy free on Streamlit Community Cloud: point it at this file (app/streamlit_app.py).
The web version runs in "lite" mode so it fits the free hosting memory: LSA embeddings instead of
mpnet, no MarianMT translation and a regex entity finder instead of spaCy. Tone still uses the
Financial PhraseBank model (downloaded at start-up) when it is reachable.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]          # .../ITAI2373-NewsBot-Final
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import DISCLAIMER, NewsBot2Config  # noqa: E402
from src.analysis.sentiment_analyzer import SentimentEvolutionTracker  # noqa: E402
from src.conversation.response_generator import ConversationalInterface  # noqa: E402
from src.data_processing.data_validator import attach_reuters_dates, load_articles  # noqa: E402
from src.data_processing.feed_reader import fetch_feed_items  # noqa: E402
from src.language_models.embeddings import SemanticSearchEngine  # noqa: E402
from src.language_models.generator import ContentEnhancer  # noqa: E402
from src.multilingual.cross_lingual_analyzer import MultilingualProcessor  # noqa: E402
from src.newsbot_system import NewsBot2IntegratedSystem  # noqa: E402

REPO_URL = "https://github.com/ludawg329/Final_Project-NewsBot-Intelligence-System-2.0"
st.set_page_config(page_title="NewsBot 2.0", page_icon="📰", layout="wide")


# ----------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training NewsBot on 1,703 Reuters articles (about a minute on first load)...")
def load_bot():
    """Build NewsBot once per server and share it between visitors (read-only use)."""
    cfg = NewsBot2Config()
    df = load_articles(cfg.data_csv)
    try:                                   # 1987 dates make "how did tone change over time" work
        df = attach_reuters_dates(df, cfg.dates_csv)
    except Exception:
        pass
    bot = NewsBot2IntegratedSystem(cfg).build(df=df, fast=True)
    tone = SentimentEvolutionTracker(bot.prep, download=True)   # PhraseBank model if reachable
    if tone.backend != bot.tone.backend:
        bot.tone = tone
        bot.df["tone"] = tone.predict(bot.df["full_text"].tolist())
        bot.search = SemanticSearchEngine(bot.df, bot.embedder, bot.E)
        bot.enhancer = ContentEnhancer(bot.search, bot.graph, bot.entities)
        classify = lambda texts: bot.classifier.predict(list(texts))  # noqa: E731
        bot.multilingual = MultilingualProcessor(classify, tone.predict, None)
    bot.multilingual.translator.available = False
    return bot


@st.cache_data(show_spinner=False)
def held_out_accuracy(_bot):
    return _bot.evaluate()["accuracy"]


@st.cache_data(ttl=600, show_spinner="Fetching feeds...")
def cached_feed(feeds_items, limit):
    """Feeds are cached for 10 minutes so many visitors don't hammer the Fed/SEC servers."""
    bot = load_bot()
    cfg = bot.cfg
    feed, errors = fetch_feed_items(dict(feeds_items), cfg.user_agent, limit)
    if len(feed):
        labs = bot.classifier.predict(feed["title"].tolist())
        feed["topic"] = [x["topic"] for x in labs]
        feed["confidence"] = [round(x["confidence"], 2) for x in labs]
        feed["review"] = [x["review"] for x in labs]
        feed["tone"] = bot.tone.predict(feed["title"].tolist())
    return feed, errors


def chat_for_session(bot):
    """One conversation memory per visitor, so follow-up questions don't mix between users."""
    if "chat" not in st.session_state:
        st.session_state.chat = ConversationalInterface(bot.df, bot.search, bot.summarizer, bot.entities,
                                                        bot.graph, results_dir=bot.cfg.results_dir)
        st.session_state.history = []
    return st.session_state.chat


TONE_ICON = {"Bullish": "🟢 Bullish", "Bearish": "🔴 Bearish", "Neutral": "⚪ Neutral"}


def show_analysis(r):
    if "error" in r:
        st.error(r["error"])
        return
    c, s, lang = r["classification"], r["sentiment"], r["language"]
    a, b, d, e = st.columns(4)
    a.metric("Topic", c["topic"])
    b.metric("Confidence", f"{c['confidence']:.0%}")
    d.metric("Tone", TONE_ICON.get(s["tone"], s["tone"]))
    e.metric("Language", lang["code"])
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
            st.dataframe(pd.DataFrame(r["entities"]), hide_index=True, use_container_width=True)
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
    st.caption("NLP news intelligence: topics with confidence, tone, entities, summaries, live feeds "
               "and a question-and-answer interface.")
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

tab_one, tab_batch, tab_feed, tab_chat, tab_about = st.tabs(
    ["🔎 Analyze an article", "📋 Batch headlines", "📡 Live feeds", "💬 Ask NewsBot", "ℹ️ About"])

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
            st.dataframe(out, hide_index=True, use_container_width=True)
            if "tone" in out:
                st.markdown("**Tone mix**")
                st.bar_chart(out["tone"].value_counts())
            st.download_button("Download results (CSV)", out.to_csv(index=False), "newsbot_batch.csv", "text/csv")

with tab_feed:
    st.subheader("Live official news feeds")
    st.caption("Latest dated items from official RSS feeds, labeled with topic and tone. Refreshed at most every 10 minutes.")
    feeds = dict(bot.cfg.feeds)
    with st.expander("Add another RSS feed"):
        name = st.text_input("Feed name", placeholder="e.g. Company investor relations")
        url = st.text_input("RSS URL", placeholder="https://...")
        if name and url.startswith(("http://", "https://")):
            feeds[name] = url
    limit = st.slider("Items per feed", 5, 30, 10)
    feed, errors = cached_feed(tuple(sorted(feeds.items())), limit)
    for src, err in (errors or {}).items():
        st.warning(f"{src} feed unavailable right now ({err.split(':')[0]}).")
    if len(feed):
        tones = st.multiselect("Tone", sorted(feed["tone"].unique()), default=sorted(feed["tone"].unique()))
        view = feed[feed["tone"].isin(tones)]
        cols = [c for c in ["source", "date", "title", "topic", "confidence", "review", "tone", "link"] if c in view]
        st.dataframe(view[cols], hide_index=True, use_container_width=True,
                     column_config={"link": st.column_config.LinkColumn("link")} if "link" in cols else None)
        st.markdown("**Tone by source**")
        st.bar_chart(pd.crosstab(feed["source"], feed["tone"]))
    else:
        st.info("No feed items right now. Try again in a few minutes.")

with tab_chat:
    st.subheader("Ask NewsBot about the 1987 Reuters archive")
    st.caption('Try: "show me bearish oil news", "only the bullish ones", "summarize the first one", '
               '"compare oil and trade tone", "how did oil tone change over time", "how is Japan connected to OPEC".')
    chat = chat_for_session(bot)
    for role, msg in st.session_state.history:
        with st.chat_message(role):
            st.markdown(msg if role == "user" else f"```\n{msg}\n```")
    question = st.chat_input("Ask a question")
    if question:
        answer = chat.process_query(question)
        st.session_state.history += [("user", question), ("assistant", answer)]
        st.rerun()
    if st.session_state.history and st.button("Clear conversation"):
        del st.session_state["chat"]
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
- **Conversation:** plain-English questions with filters and follow-ups.

**Data:** 1,703 Reuters-21578 business articles (1987) in six market topics; Financial PhraseBank
(CC BY-NC-SA 3.0, non-commercial) for the tone model; official Federal Reserve and SEC RSS feeds for live items.

**Full version:** the notebooks in the [GitHub repository]({REPO_URL}) run the full models
(mpnet sentence embeddings, MarianMT translation, spaCy entities).

*{DISCLAIMER}*
""")
