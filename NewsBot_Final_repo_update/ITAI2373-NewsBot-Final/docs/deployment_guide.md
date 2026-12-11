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
python -m pytest -q tests                              # 48 tests should pass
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

- **Batch use:** `bot.batch_analysis(list_of_texts)` returns a DataFrame; schedule it (cron, Colab scheduled run) on the RSS feeds for a daily digest.
- **Caching:** article vectors are cached by MD5 in `data/processed/`; call `bot.embedder.save_cache()` after encoding new articles.
- **Web front end (bonus option):** the `src/` package is UI-independent, so a Streamlit or Flask app can call `comprehensive_analysis` and `query_interface` directly. The course's Flask tutorial maps onto `/analyze` → `comprehensive_analysis` and `/query` → `query_interface`.
- **Logging:** all modules log to the `newsbot2` logger; set `logging.basicConfig(level=logging.INFO)` for more detail.
