# Final_Project: NewsBot Intelligence System 2.0

**Author:** Wayne Lu  
**Course:** ITAI 2373, Natural Language Processing, Houston Community College  
**Instructor:** Professor Sridhar Ganti  
**Due:** Friday, December 11, 2026, 11:59 PM CT

NewsBot 2.0 builds on my midterm, the Market NewsBot Intelligence System
([ITAI2373-NewsBot-Midterm](https://github.com/ludawg329/ITAI2373-NewsBot-Midterm)). The midterm sorted market news into topics, scored tone, and pulled out names and numbers. NewsBot 2.0 turns that into one integrated news-intelligence system: topic discovery and trends, summaries, search by meaning, multiple languages, and a question-and-answer interface with memory.

*Informational only, not investment, tax, or legal advice.*

## Live web app

**Try it:** [newsbot-waynelu-v2.streamlit.app](https://newsbot-waynelu-v2.streamlit.app/) (no sign-in; if it is asleep, click to wake it and wait about a minute).

Seven tabs: analyze an article, batch headlines (CSV in and out), ticker news (Finnhub, with Marketaux as a backup), live RSS feeds from central banks, regulators, economic data and market news, a news history collected twice an hour by a GitHub Actions job, the question-and-answer chat over current news or the 1987 archive (name a company or ticker and it fetches that company's latest news first), and an About page. It runs the same `src/` code in a lighter mode that fits free hosting. Setup and secrets: [deployment guide](docs/deployment_guide.md); how to use each tab: [user guide](docs/user_guide.md).

## Using NewsBot for trading analysis

**Not financial advice.** NewsBot organizes and summarizes public news; it does not recommend trades, and its labels can be wrong. Tone is wrong about one time in five, and the topic model learned from 1987 Reuters news, so check the confidence score and the review flag before relying on a label. Do your own research: you are responsible for your own trading decisions.

**Licenses.** The NewsBot code is released under the [MIT License](../LICENSE): you may use, change and share it, keeping the copyright notice, with no warranty. The data and models it uses keep their own licenses. Financial PhraseBank, which trains the tone model, is CC BY-NC-SA 3.0: personal and research use are fine, but a commercial product would need to retrain the tone model on other data. Reuters-21578 is distributed for research use, and the pretrained models (mpnet, spaCy, MarianMT) follow the licenses on their model cards.

**Feedback and contributions.** Found a bug or have an idea? Open a [GitHub issue](https://github.com/ludawg329/Final_Project-NewsBot-Intelligence-System-2.0/issues); planned work is in the [roadmap](docs/ROADMAP.md).

## Quick start

**Google Colab (no setup):** open any notebook in [`notebooks/`](notebooks/) with *Open in Colab* (or change `github.com` to `githubtocolab.com` in its URL) and choose **Runtime → Run all**. The first cell installs what is missing and clones this repo.

**Locally:**
```bash
git clone https://github.com/ludawg329/Final_Project-NewsBot-Intelligence-System-2.0.git
cd Final_Project-NewsBot-Intelligence-System-2.0/ITAI2373-NewsBot-Final
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pytest -q tests          # 59 tests, about 10 seconds
```
```python
from src.newsbot_system import NewsBot2IntegratedSystem
bot = NewsBot2IntegratedSystem().build()
bot.comprehensive_analysis("The central bank raised its discount rate by half a point ...")
bot.query_interface("show me bearish oil news")
bot.query_interface("only the bullish ones")
```

## Notebooks

| Notebook | What it shows |
|---|---|
| [`NewsBot_2.0_Final_Project.ipynb`](notebooks/NewsBot_2.0_Final_Project.ipynb) | The full walkthrough of all four modules in one notebook (executed, with outputs) |
| [`01_Data_Exploration`](notebooks/01_Data_Exploration.ipynb) | Data checks, original 1987 dates joined back on, cleaning, features |
| [`02_Advanced_Classification`](notebooks/02_Advanced_Classification.ipynb) | Two-level labels with confidence, calibration, review threshold, tone, entity graph with typed links |
| [`03_Topic_Modeling`](notebooks/03_Topic_Modeling.ipynb) | Choosing the number of topics, LDA vs NMF, interactive chart, clustering, topic and tone trends, unusual weeks |
| [`04_Language_Models`](notebooks/04_Language_Models.ipynb) | Summaries with ROUGE and grounding checks, headlines, multi-article summary, semantic search, query expansion, enhancement, insights |
| [`05_Multilingual_Analysis`](notebooks/05_Multilingual_Analysis.ipynb) | Language detection, MarianMT translation with a quality check, coverage by language, regional context |
| [`06_Conversational_Interface`](notebooks/06_Conversational_Interface.ipynb) | Intent model accuracy, time filters, multi-part questions, a conversation with follow-ups, personalized watchlist |
| [`07_System_Integration`](notebooks/07_System_Integration.ipynb) | End-to-end analysis of new and live items, error handling, timings, unit tests, evaluation summary |

## What each module does

### Module A: Advanced Content Analysis Engine
- **Two-level classification with confidence** (`src/analysis/classifier.py`): mpnet sentence vectors + logistic regression pick one of six market topics with a confidence score, runner-up topics and a review flag below 60%; keyword rules add market themes (Fed/rates, energy, deal terms, currency, trade policy). `explain_prediction` shows the closest training articles.
- **Topic discovery** (`src/analysis/topic_modeler.py`): LDA and NMF, coherence and diversity scores to choose the number of topics, purity against the real labels, interactive chart, topic trends over time and "emerging topic" detection.
- **Sentiment evolution** (`src/analysis/sentiment_analyzer.py`): Bullish/Bearish/Neutral model trained on Financial PhraseBank, with confidence, finance emotions (fear, greed, uncertainty, trust), weekly net tone and anomaly detection.
- **Entity relationship mapping** (`src/analysis/ner_extractor.py`): spaCy entities plus ticker and percent rules, name normalization ("U.S." = "United States"), a weighted co-occurrence knowledge graph, typed links from sentence structure (acquire, sell, cut, raise ...), and "how is X connected to Y".

### Module B: Language Understanding & Generation
- **Summaries** (`src/language_models/summarizer.py`): extractive (brief / balanced / detailed), optional abstractive (distilBART), multi-article summaries, headlines, and quality scores (ROUGE-1/2/L, compression, grounding).
- **Semantic search** (`src/language_models/embeddings.py`): cosine search over cached mpnet vectors with filters, query expansion, "more like this", story clustering and near-duplicate detection.
- **Content enhancement and insights** (`src/language_models/generator.py`): plain-English notes on market terms, key numbers, entity background from the graph, related articles, and automatic findings.

### Module C: Multilingual Intelligence
- `src/multilingual/`: language detection with confidence (langdetect, with a built-in fallback) and per-sentence detection for mixed text; MarianMT translation (Spanish, French, German → English) with a reference-free quality check; cross-language coverage and event comparison; regional context (central banks, currencies, institutions).

### Module D: Conversational Interface
- `src/conversation/`: hybrid intent classifier (rules + trained model; search, summarize, tone, count, entities, trend, compare, connect, export, help), filters for topic, tone, time ("this week", "last month", "since 2026-12-01") and entities, multi-part questions, conversation memory for follow-ups, CSV and chart export.

### Integration
- `src/newsbot_system.py`: `NewsBot2IntegratedSystem` builds every component and exposes `comprehensive_analysis`, `batch_analysis`, `query_interface`, `live_feed`, `evaluate` and `generate_insights_report`. Errors in one item never stop the system; every optional library has a logged fallback.

## Results (main notebook, mpnet embeddings)

| Measure | Result |
|---|---|
| Topic labels, held-out accuracy (341 articles) | 0.950 |
| Accuracy on articles above the 0.6 review threshold / share sent to review | 0.970 / 13 articles |
| NMF topics vs. real categories (purity, no labels used) | 0.79 |
| Tone model accuracy (Financial PhraseBank held-out) vs. VADER | 0.783 vs. 0.559 |
| Entity graph (400-article sample) | 1,988 entities, 13,090 links |
| Language detection on test samples | 100% |

The section notebooks recompute these and add calibration error, intent accuracy and summary ROUGE. Details and limits: [`docs/technical_documentation.md`](docs/technical_documentation.md).

## Documentation

- [Technical documentation](docs/technical_documentation.md): architecture, components, data, evaluation, limits
- [API reference](docs/api_reference.md): every public class and function
- [User guide and FAQ](docs/user_guide.md): plain-English instructions and troubleshooting
- [Deployment guide](docs/deployment_guide.md) and [deployment instructions](docs/deployment_instructions.md)
- [Individual contributions](docs/individual_contributions.md)
- [Future enhancements roadmap](docs/ROADMAP.md)- [Live web app](https://newsbot-waynelu-v2.streamlit.app/): Streamlit front end (`app/streamlit_app.py`); setup in the deployment guide

## Repository layout

```
ITAI2373-NewsBot-Final/
├── README.md
├── requirements.txt
├── config/          settings.py (NewsBot2Config), api_keys_template.txt (no real keys)
├── src/
│   ├── newsbot_system.py  NewsBot2IntegratedSystem (all modules connected); lite.py builds it for the web app and news job
│   ├── data_processing/   text_preprocessor, feature_extractor, data_validator, feed_reader, market_news
│   ├── analysis/          classifier, sentiment_analyzer, ner_extractor, topic_modeler
│   ├── language_models/   summarizer, generator, embeddings
│   ├── multilingual/      translator, language_detector, cross_lingual_analyzer
│   ├── conversation/      query_processor, intent_classifier, response_generator
│   └── utils/             visualization, evaluation, export
├── notebooks/       NewsBot_2.0_Final_Project.ipynb (main), 01–07 section notebooks
├── tests/           test_preprocessing, test_classification, test_topic_modeling, test_integration, test_market_news (59 tests)
├── app/             streamlit_app.py (live web app), requirements.txt
├── scripts/         collect_news.py (GitHub Actions news job)
├── data/            raw/ (Reuters sample), processed/ (cached embeddings, dates), models/, results/
├── docs/            technical_documentation, user_guide, api_reference, deployment_guide,
│                    deployment_instructions, individual_contributions, ROADMAP
└── reports/         executive_summary.pdf, technical_report.pdf, presentation_slides.pdf
```

## Data and credits

- **Reuters-21578** (ModApte, 1987), 1,703 single-label articles in six topics; publication dates from the original distribution (UCI).
- **Financial PhraseBank** (Malo et al., 2014; CC BY-NC-SA 3.0) for the tone model.
- **Live feeds:** Federal Reserve and SEC press-release RSS (headline, date and link only).
- **Models:** `sentence-transformers/all-mpnet-base-v2`, spaCy `en_core_web_sm`, Helsinki-NLP `opus-mt-{es,fr,de}-en`, optional `sshleifer/distilbart-cnn-12-6`.
- Built with help from an AI assistant for code and documentation, as the course allows (see [contributions](docs/individual_contributions.md)).

## Roadmap: future enhancements

NewsBot 2.0 is an ongoing open project, and contributions and testing are welcome. Planned next: retraining on modern financial headlines, live Spanish, French and German feeds, a Streamlit web app, trained relation extraction, and user testing. Details, priorities and finish criteria are in [docs/ROADMAP.md](docs/ROADMAP.md); each item is tracked as a GitHub issue labeled [enhancement](https://github.com/ludawg329/Final_Project-NewsBot-Intelligence-System-2.0/issues?q=label%3Aenhancement).
