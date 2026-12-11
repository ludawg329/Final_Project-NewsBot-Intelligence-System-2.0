# NewsBot 2.0: Deployment Guide

## Option 1: Google Colab (recommended for grading and demos)

1. Open any notebook from `ITAI2373-NewsBot-Final/notebooks/` in Colab (change `github.com` to `githubtocolab.com` in the URL).
2. **Runtime → Run all.** The setup cell:
   - clones the public repository if the project folder is not present,
   - installs missing packages (`sentence-transformers`, `langdetect`, `transformers`, `sentencepiece`, `sacremoses`, `spacy`, `nltk`, `plotly`),
   - downloads the spaCy model `en_core_web_sm`,
   - moves into `ITAI2373-NewsBot-Final/` so `src` and `config` import.
3. A CPU runtime is enough. A GPU only speeds up the optional translation and abstractive-summary models.

## Option 2: Local machine

```bash
git clone https://github.com/ludawg329/Final_Project-NewsBot-Intelligence-System-2.0.git
cd Final_Project-NewsBot-Intelligence-System-2.0/ITAI2373-NewsBot-Final
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pytest -q tests                              # 59 tests should pass
jupyter notebook notebooks/                            # or use the Python API below
```

```python
from src.newsbot_system import NewsBot2IntegratedSystem
bot = NewsBot2IntegratedSystem().build()
print(bot.query_interface("show me bearish oil news"))
```

Disk: about 2 GB with the models (mpnet ~420 MB, each MarianMT model ~300 MB, optional distilBART ~1.2 GB). Memory: 4 GB is enough without the abstractive model.

## Configuration

Edit `config/settings.py` or pass values to `NewsBot2Config(...)`:

```python
from config.settings import NewsBot2Config
cfg = NewsBot2Config(n_topics=10, low_confidence=0.7)
bot = NewsBot2IntegratedSystem(cfg).build()
```

Environment variables (copy `config/api_keys_template.txt` to `.env`; never commit it):

| Variable | Purpose |
|---|---|
| `NEWSBOT_USER_AGENT` | User-Agent for RSS requests; include a contact email for the SEC feed |
| `HF_TOKEN` | Optional Hugging Face token (faster, rate-limit-free model downloads) |

## Offline or restricted networks

Every download has a fallback, so the system still runs:

| Download | If blocked |
|---|---|
| mpnet embeddings model | TF-IDF + SVD (LSA) vectors; accuracy drops slightly |
| Financial PhraseBank | VADER, then a finance word list |
| Reuters dates (UCI) | Time features use the live feeds only |
| MarianMT translation | Non-English text is analyzed untranslated |
| spaCy model | Regex entity finder |
| RSS feeds | Reported and skipped |

`NewsBot2IntegratedSystem().build(fast=True)` uses all fallbacks on purpose; the unit tests use it.

## Production notes

- **Batch use:** `bot.batch_analysis(list_of_texts)` returns a DataFrame. The GitHub news job (below) already runs the feeds on a schedule.
- **Caching:** article vectors are cached by MD5 in `data/processed/`; call `bot.embedder.save_cache()` after encoding new articles.
- **Web front end:** built with Streamlit and deployed live (see *Web app deployment* below). The `src/` package stays UI-independent, so a Flask or FastAPI front end could call `comprehensive_analysis` and `query_interface` the same way.
- **Logging:** all modules log to the `newsbot2` logger; set `logging.basicConfig(level=logging.INFO)` for more detail.

## Web app deployment (Streamlit Community Cloud)

**Live app:** [https://newsbot-waynelu-v2.streamlit.app/](https://newsbot-waynelu-v2.streamlit.app/) · **Code:** `app/streamlit_app.py`, with its own light package list in `app/requirements.txt`.

### Run it locally

```bash
cd ITAI2373-NewsBot-Final
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py          # opens http://localhost:8501
```

### Deploy (free)

1. Push the repository to GitHub (public).
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, click **Create app**, then **Deploy a public app from GitHub**.
3. Repository `ludawg329/Final_Project-NewsBot-Intelligence-System-2.0`, branch `main`, main file path `ITAI2373-NewsBot-Final/app/streamlit_app.py`, then **Deploy**.
4. Streamlit installs `app/requirements.txt` (the file next to the app, not the heavy top-level one) and starts the app. Every push to `main` redeploys it automatically.

### Lite mode

The free tier has limited memory (about 1 GB guaranteed), so the app calls `src.lite.build_lite_bot()`: LSA embeddings instead of mpnet, no MarianMT translation and the regex entity finder instead of spaCy. Tone still uses Financial PhraseBank, downloaded at start-up. The trained bot is cached with `st.cache_resource` and shared by all visitors; each visitor gets their own chat memory (`st.session_state`). Feeds and ticker news are cached for 10 minutes so visitors don't flood the publishers. Training takes about a minute after the app wakes up.

### Secrets

| Secret (app **Settings → Secrets**) | Purpose |
|---|---|
| `FINNHUB_API_KEY = "..."` | Free key from [finnhub.io](https://finnhub.io); turns on the **Ticker news** tab and company lookups in Ask NewsBot. Never put it in the code or the repository |
| `MARKETAUX_API_KEY = "..."` | Optional free key from [marketaux.com](https://www.marketaux.com) (100 requests a day, 3 articles each). Used only when Finnhub has no news for a ticker, such as a recent listing |

## GitHub news job (24/7 collection, free)

`.github/workflows/collect-news.yml` runs `scripts/collect_news.py` twice an hour on GitHub's free runners (free for public repositories). Each run:

1. reads every feed in `FEED_CATALOG` (`config/settings.py`), plus Finnhub company news for the tickers in the `WATCHLIST` variable when the `FINNHUB_API_KEY` secret is set;
2. skips items already saved, labels new ones with topic, confidence and tone (lite mode);
3. appends them to `news_history.csv` on the separate **`news-data`** branch and keeps the last 180 days.

The data lives on its own branch so `main` (and the deployed app) doesn't change every 30 minutes. The app's **News history** tab reads the file from that branch.

| Setting (repo **Settings → Secrets and variables → Actions**) | Type | Example |
|---|---|---|
| `FINNHUB_API_KEY` | secret | your free Finnhub key |
| `WATCHLIST` | variable | `TSLA,AAPL,NVDA` (up to 25 tickers) |
| `NEWSBOT_USER_AGENT` | variable | `NewsBot2 (your contact email)` (the SEC asks for a contact) |

The job uses Finnhub only; Marketaux's free plan (100 requests a day) is kept for on-demand lookups in the app. Each article is saved once, under the first ticker that found it.

Run it by hand from **Actions → Collect news → Run workflow**. Notes: GitHub can delay scheduled runs, sometimes by an hour or more, and it turns off scheduled workflows in a public repository after 60 days with no repository activity (the job's own commits count as activity); re-enable it from the Actions tab if that happens. To run the collector locally: `python scripts/collect_news.py --out data/results/news_history.csv`.
