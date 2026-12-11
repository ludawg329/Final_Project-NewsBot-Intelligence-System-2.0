"""Central configuration for NewsBot 2.0.

Every tunable value lives here so nothing is hard-coded inside the modules.
Real secrets go in environment variables (see ``api_keys_template.txt``), never in this file.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR = (DATA_DIR / d for d in ("raw", "processed", "models", "results"))
RANDOM_STATE = 42
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
HF_TOKEN = os.getenv("HF_TOKEN", "")

DISCLAIMER = "Informational only, not investment, tax, or legal advice."
FEED_CATALOG = {
    "Central banks & regulators": {
        "Federal Reserve": "https://www.federalreserve.gov/feeds/press_all.xml",
        "Fed speeches": "https://www.federalreserve.gov/feeds/speeches.xml",
        "SEC": "https://www.sec.gov/news/pressreleases.rss",
        "CFTC": "https://www.cftc.gov/RSS/RSSGP/rssgp.xml",
        "European Central Bank": "https://www.ecb.europa.eu/rss/press.html",
        "Bank of England": "https://www.bankofengland.co.uk/rss/news",
    },
    "Economic data": {
        "BLS indicators": "https://www.bls.gov/feed/bls_latest.rss",
    },
    "Market news": {
        "MarketWatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
        "Seeking Alpha": "https://seekingalpha.com/market_currents.xml",
        "Investing.com": "https://www.investing.com/rss/news.rss",
    },
}
WEB_APP_URL = "https://newsbot-waynelu-v2.streamlit.app/"
REPO_RAW = "https://raw.githubusercontent.com/ludawg329/Final_Project-NewsBot-Intelligence-System-2.0/main/ITAI2373-NewsBot-Final"


@dataclass
class NewsBot2Config:
    """All NewsBot 2.0 settings in one object (paths, model names, thresholds).

    Change a value here (or pass keyword arguments) instead of editing module code, e.g.
    ``NewsBot2Config(n_topics=10, low_confidence=0.7)``.
    """
    root: Path = ROOT
    data_csv: Path = RAW_DIR / "reuters_newsbot_dataset.csv"
    embedding_cache: Path = PROCESSED_DIR / "reuters_mpnet_embeddings.npz"
    dates_csv: Path = PROCESSED_DIR / "reuters_dates.csv"
    results_dir: Path = RESULTS_DIR
    models_dir: Path = MODELS_DIR
    repo_raw: str = REPO_RAW
    embedding_model: str = EMBEDDING_MODEL
    random_state: int = RANDOM_STATE
    n_topics: int = 8
    low_confidence: float = 0.60          # labels below this go to manual review
    summary_sentences: dict = field(default_factory=lambda: {"brief": 1, "balanced": 2, "detailed": 4})
    translation_models: dict = field(default_factory=lambda: {
        "es": "Helsinki-NLP/opus-mt-es-en", "fr": "Helsinki-NLP/opus-mt-fr-en", "de": "Helsinki-NLP/opus-mt-de-en"})
    feeds: dict = field(default_factory=lambda: {
        "Federal Reserve": "https://www.federalreserve.gov/feeds/press_all.xml",
        "SEC": "https://www.sec.gov/news/pressreleases.rss"})
    # Wider set of free RSS feeds for the web app and live_feed(feeds=...). Official sources are
    # public; publisher feeds (market news) are for personal use and link back to the original site.
    feed_catalog: dict = field(default_factory=lambda: {k: dict(v) for k, v in FEED_CATALOG.items()})
    # The SEC asks automated clients to name themselves and give a contact address.
    user_agent: str = os.getenv("NEWSBOT_USER_AGENT", "Mozilla/5.0 (NewsBot2 student project, HCC ITAI 2373)")
    entity_sample: int = 400              # articles used for the entity graph (keeps run time short)
    disclaimer: str = DISCLAIMER

    def ensure_dirs(self):
        """Create the data/results/models folders if they are missing."""
        for d in (self.results_dir, self.models_dir, self.dates_csv.parent):
            Path(d).mkdir(parents=True, exist_ok=True)
        return self
