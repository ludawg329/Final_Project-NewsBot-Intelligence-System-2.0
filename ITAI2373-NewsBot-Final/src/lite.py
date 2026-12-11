"""NewsBot "lite" build for small servers (the Streamlit web app and the GitHub news collector).

Lite mode keeps everything that needs no large model download: LSA embeddings instead of mpnet,
no MarianMT translation and a regex entity finder instead of spaCy. Tone still uses the Financial
PhraseBank model when it can be downloaded (VADER or a word list otherwise).
"""
import pandas as pd

from config.settings import NewsBot2Config

from .analysis.sentiment_analyzer import SentimentEvolutionTracker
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
