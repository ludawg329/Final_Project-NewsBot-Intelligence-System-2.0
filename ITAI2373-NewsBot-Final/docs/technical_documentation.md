# NewsBot 2.0: Technical Documentation

**Author:** Wayne Lu · ITAI 2373 Natural Language Processing · Houston Community College · December 2026

*Informational only, not investment, tax, or legal advice.*

## 1. Purpose

NewsBot 2.0 is a news-intelligence system for market and financial news. It reads articles, labels their topic with a confidence score, discovers hidden themes, measures market tone, maps the companies, people and places involved, writes short summaries, finds related stories by meaning, handles Spanish, French and German text, and answers plain-English questions with follow-ups. It extends the midterm Market NewsBot (Modules 1–8 of the course) with the advanced techniques of Modules 9–12: topic modeling, language models, machine translation and conversational AI.

## 2. Architecture

```
                         ┌──────────────────────── NewsBot2IntegratedSystem (src/newsbot_system.py) ─────────────────────────┐
 article text ──► LanguageDetector ──► Translator (if not English) ──► TextPreprocessor                                       │
                                                                       │                                                     │
                              Embedder (mpnet, cached) ◄───────────────┤                                                     │
                                 │                                     ▼                                                     │
          AdvancedNewsClassifier (topic + confidence + themes)   TopicModeler (LDA / NMF)   SentimentEvolutionTracker (tone) │
                                 │                                     │                          │                          │
                   EntityRelationshipMapper (entities, typed links, knowledge graph)              │                          │
                                 │                                                                │                          │
          IntelligentSummarizer · SemanticSearchEngine · ContentEnhancer ◄─────────────────────────┘                          │
                                 ▲                                                                                           │
 user question ──► ConversationalInterface (IntentClassifier + QueryProcessor + memory) ──► answer / export                  │
                         └───────────────────────────────────────────────────────────────────────────────────────────────────┘
```

**Design rules**

- *One job per class.* Every component is a small class in its own module under `src/`, with a docstring, explicit inputs and outputs, and no hidden global state.
- *One place for settings.* `config/settings.py` defines `NewsBot2Config` (paths, model names, number of topics, review threshold, feeds, User-Agent). Nothing is hard-coded in the modules.
- *Graceful degradation.* Heavy libraries (spaCy, sentence-transformers, transformers, langdetect, NLTK) are imported through `src/_compat.py`. If one is missing or a download fails, the component switches to a simpler documented fallback and logs one warning. The system never crashes because of a missing model.
- *Errors stay local.* `comprehensive_analysis` returns `{'error': ...}` for bad input or an internal failure; `batch_analysis` keeps going after a failed item; feeds that fail are reported and skipped.
- *Reuse over rewrite.* The midterm's best components (mpnet + logistic regression, the PhraseBank tone model, the market-aware cleaner, cached embeddings) were moved into `src/` instead of being rebuilt.

## 3. Data

| Source | Use | Notes |
|---|---|---|
| Reuters-21578 (ModApte, 1987) | Training and evaluation; topic modeling; search corpus | 1,703 single-label articles in six topics (Earnings 333, Acquisitions 333, Crude Oil 317, Trade 286, Money/FX 249, Interest Rates 185), de-duplicated in the midterm. `data/raw/reuters_newsbot_dataset.csv`. |
| Reuters-21578 original distribution (UCI) | Publication dates | NLTK file ids equal the original `NEWID`, so `attach_reuters_dates` joins each story's `<DATE>` back on (cached in `data/processed/reuters_dates.csv`). Enables topic and tone trends. |
| Financial PhraseBank (Malo et al., 2014) | Tone model training | 66%-agreement subset, 4,211 sentences; downloaded at build time. |
| Federal Reserve and SEC RSS | Live, dated headlines | Headline, date and link only; declared User-Agent. |
| Test sentences in Spanish, French and German | Multilingual tests | Written for testing, clearly marked, **not real news**. |

`DataValidator` checks required columns, missing values, short texts, duplicates and class balance before modeling.

## 4. Components

### 4.1 Preprocessing and features (`src/data_processing/`)
- `TextPreprocessor`: lowercases; removes links; turns `$TSLA` into `ticker_tsla`, percentages into `pctnum` and dollar amounts into `moneynum`; drops stop words but **keeps** direction words (*up, down, not, more, off*); lemmatizes (WordNet). Also splits sentences.
- `FeatureExtractor`: TF-IDF and count matrices, top terms, and simple market features (number of percentages, money amounts, numbers).
- `feed_reader`: downloads and parses RSS into a dated table.

### 4.2 Module A: Advanced Content Analysis
- **Classification (`AdvancedNewsClassifier`).** Each article becomes a 768-dimension meaning vector (`all-mpnet-base-v2`, cached by MD5 in `data/processed/reuters_mpnet_embeddings.npz`). Logistic regression (C=10) predicts the topic. *Confidence* is the top class probability; anything under 0.60 is flagged for review; the two runner-up topics are returned. *Level 2* adds market themes by keyword rules, so one article can carry several labels. `explain_prediction` lists the three most similar training articles.
- **Topic discovery (`TopicModeler`).** LDA on word counts and NMF on TF-IDF (scikit-learn), `max_df=0.5`, `min_df=5`. Quality: UMass coherence (document co-occurrence of each topic's top words; closer to 0 is better) and diversity (share of unique top words). `choose_n_topics` compares candidates. `purity` measures agreement with the real labels without ever training on them. `track_topic_trends` averages topic shares per day, week or month; `emerging_topics` compares the second half of the timeline with the first. `visualize_topics` writes an interactive plotly chart (matplotlib fallback).
- **Tone (`SentimentEvolutionTracker`).** TF-IDF (1–2 grams) + balanced logistic regression trained on Financial PhraseBank → Bullish / Bearish / Neutral with a probability. Emotions: share of fear, greed, uncertainty and trust words (finance lexicon). `track_sentiment_over_time` gives tone shares and *net tone* (Bullish − Bearish) per period, optionally per topic; `detect_sentiment_anomalies` flags periods more than *z* standard deviations from the mean. Fallbacks: VADER, then a small finance word list.
- **Entities (`EntityRelationshipMapper`).** spaCy `en_core_web_sm` entities plus rule-based `TICKER` and `PERCENT`; names normalized through an alias table. The knowledge graph (networkx) links two entities when they appear in the same article (edge weight = number of articles). Typed links come from the dependency parse: when a relation verb (acquire, buy, sell, merge, invest, raise, cut, agree, sue) has a named entity as subject and another in its object subtree, the edge records that relation. `find_entity_connections` returns the direct link or the strongest short path (distance = 1/weight).

### 4.3 Module B: Language Understanding and Generation
- **Summaries (`IntelligentSummarizer`).** Extractive: sentence vectors are scored by cosine similarity to the article centroid, plus a 0.05 lead bonus; the top *n* sentences are returned in their original order (brief 1, balanced 2, detailed 4). Optional abstractive mode uses distilBART. Multi-article summaries pick central sentences across stories and skip near-duplicates (cosine ≥ 0.85). Quality: ROUGE-1/2/L (implemented in the module), compression ratio, and *grounding* (share of summary words found in the article; 1.0 for extractive summaries by design).
- **Semantic search (`SemanticSearchEngine`).** Cosine similarity between the query vector and every article vector, optional boolean filter mask, duplicate-headline removal. Query expansion is pseudo-relevance feedback: the top TF-IDF terms of the first five hits are added to the query. Also "more like this", k-means story clusters and near-duplicate detection.
- **Enhancement and insights (`ContentEnhancer`).** Glossary notes for market terms in the text, the key figures it reports, background on its entities from the knowledge graph, and related articles. `generate_insights` writes findings from computed results (tone by topic, most connected entity, classifier confidence, rising and falling topics). Nothing is generated freely, so nothing is invented.

### 4.4 Module C: Multilingual Intelligence
- `LanguageDetector`: langdetect (seeded) with confidence; fallback scores stop-word profiles for six languages; `detect_mixed` works per sentence.
- `Translator`: Helsinki-NLP MarianMT (es/fr/de → en), models cached after the first load. `assess_quality` is reference-free: numbers kept, names kept, plausible length ratio.
- `CrossLingualAnalyzer` / `MultilingualProcessor`: translate-then-analyze with the English models, coverage by language (topics, tone mix, confidence), side-by-side event comparison, and regional context (central banks, currencies, institutions mentioned).

### 4.5 Module D: Conversational Interface
- `IntentClassifier`: regex rules for clear cases, then word + character n-gram TF-IDF with logistic regression trained on about 70 example questions across ten intents (search, summarize, tone, count, entities, trend, compare, connect, export, help).
- `QueryProcessor`: topic, tone and entity filters; time phrases (*today, this week, last month, past 3 days, since 2026-12-01*) resolved against a reference date (the newest article, because the archive is from 1987); multi-part questions split on `;`, *then*, *also*.
- `ConversationalInterface`: keeps the last filters and results, so follow-ups ("only the bullish ones", "summarize the first one", "who is in these", "export them") build on the previous turn. Exports CSV and an optional chart to `data/results/`.

## 5. Installation and configuration

See the [deployment guide](deployment_guide.md) for full steps. In short: `pip install -r requirements.txt`, `python -m spacy download en_core_web_sm`, then run from `ITAI2373-NewsBot-Final/`. In Colab, the first cell of every notebook does this automatically.

| Setting (`NewsBot2Config`) | Default | Effect |
|---|---|---|
| `n_topics` | 8 | Topics for LDA/NMF |
| `low_confidence` | 0.60 | Review threshold for topic labels |
| `embedding_model` | all-mpnet-base-v2 | Sentence-embedding model |
| `translation_models` | opus-mt es/fr/de → en | Languages that can be translated |
| `entity_sample` | 400 | Articles used for the knowledge graph |
| `feeds`, `user_agent` | Fed and SEC RSS | Live sources; set `NEWSBOT_USER_AGENT` to include a contact email |
| `results_dir` | `data/results/` | Where exports and reports go |

No API keys are needed. `config/api_keys_template.txt` lists optional ones; real values go in a local `.env` that is never committed.

## 6. Evaluation

| Component | Measure | Result | Where |
|---|---|---|---|
| Topic labels | Held-out accuracy (341 articles, stratified 80/20) | 0.950 | main notebook, 02, 07 |
| Topic labels | Accuracy on auto-filed articles / flagged articles (13 of 341 below 0.6) | 0.970 / 0.462 | main notebook |
| Topic labels | Articles with confidence ≥ 0.9 and their accuracy | 79% of articles, 99.6% | main notebook, 02 |
| Topic discovery | NMF purity vs. real labels (unsupervised) | 0.79 | main notebook, 03 |
| Tone | PhraseBank held-out accuracy vs. VADER | 0.783 vs. 0.559 | main notebook, 02 |
| Entities | Graph size (400 articles) | 1,988 entities / 13,090 links | main notebook |
| Language detection | Test samples (en/es/fr/de) | 100% | main notebook, 05 |
| Intents | Held-out questions not in the training examples | see notebook 06 | 06 |
| Summaries | ROUGE vs. the real Reuters headline, compared with the lead-sentence baseline | see notebook 04 | 04 |
| System | 59 unit tests | all pass | `tests/`, 07 |

**Honest notes on evaluation.** The ROUGE check uses each article's real headline as a stand-in for a human summary. In the fast test build (LSA embeddings) the simple lead-sentence baseline scores slightly higher than our extractive summary (ROUGE-1 0.21 vs. 0.19), which is a known strength of the lead baseline on news; notebook 04 reports the mpnet result. The intent rules were extended after a first held-out check found two misses, so that small set is no longer fully unseen; a fresh set is the next step.

## 7. Testing

`tests/` has 59 pytest tests across five files (preprocessing and data checks; classification, tone and evaluation helpers; topic modeling; end-to-end integration, multilingual and conversation). They use `build(fast=True)`, which skips downloads and uses the LSA fallback, so they run anywhere in about 10 seconds: `python -m pytest -q tests`. Notebook 07 runs them as its last step.

## 8. Performance

Building the full system in Colab takes a few minutes, mostly loading mpnet, downloading PhraseBank and running spaCy over the 400-article entity sample; article vectors come from the cache. After that, one full article analysis, a search and a chat answer each take well under a second on CPU (notebook 07 measures them). Translation models load on first use (~300 MB each).

## 9. Limits and ethics

- **Old training data.** The topic model learned from 1987 newswire; modern headlines (crypto, AI chips) can be mislabeled. The review flag and confidence exist for this reason.
- **Tone is approximate.** About one in five tone labels is wrong, and the model was trained on single sentences but applied to whole articles. Tone is a signal to read, not a decision.
- **Translation errors carry forward** into topic and tone for non-English text; the quality check catches dropped numbers and names but not subtle meaning changes. The multilingual test set is small and written by me.
- **Rule-based parts** (themes, intents, typed relations) are transparent but brittle to wording they have not seen.
- **Bias.** Reuters 1987 reflects the U.S./UK financial press of its time; regional perspectives are under-represented, which is why cross-language comparison is part of the system.
- **Responsible use.** The system summarizes and organizes public news; it gives no investment advice. Only official feeds are used, only headlines and short excerpts are stored, and no personal data is collected.

## 10. Future work

Fine-tune a transformer classifier on modern headlines; a multilingual embedding model for search across languages without translation; real foreign-language feeds and a proper translation test set; a trained relation-extraction model; a Streamlit web front end on the same `src/` code.

## Web application and live news pipeline

**Live app:** [https://newsbot-waynelu-v2.streamlit.app/](https://newsbot-waynelu-v2.streamlit.app/) (Streamlit Community Cloud). **Code:** `app/streamlit_app.py`, `src/lite.py`, `src/data_processing/market_news.py`, `scripts/collect_news.py`, `.github/workflows/collect-news.yml`.

- **Front end.** A Streamlit app with seven tabs: single-article analysis, batch headlines (paste or CSV upload, CSV download), ticker news, live RSS feeds, collected news history, the conversational interface (over current news or the 1987 archive) and an About page. In the chat, `detect_tickers()` finds company names and tickers in a question and the app adds that company's last 7 days of news to the conversation before answering (`add_to_chat()`). It calls the same `src/` methods as the notebooks (`comprehensive_analysis`, `batch_analysis`, `query_interface`), so there is no separate model code.
- **Lite build.** `build_lite_bot()` builds the system with `fast=True` (LSA embeddings, regex entities, no translation) to fit the free host's memory, then swaps in the Financial PhraseBank tone model. Held-out topic accuracy in lite mode is 95.6%, against 95.0% for mpnet in the notebook run. The bot is cached once per server; chat memory is per visitor.
- **Live sources.** `FEED_CATALOG` holds ten free RSS feeds in three groups (central banks and regulators, economic data, market news). Feeds are fetched in parallel and HTML entities in titles are decoded. `fetch_company_news()` reads Finnhub's company-news API by ticker, and `fetch_news_with_fallback()` tries Marketaux when Finnhub has no articles (for example a recent listing); keys come from environment variables or Streamlit secrets, never from the repository. The news job follows a 25-ticker watchlist (`WATCHLIST`) through Finnhub only, because Marketaux's free plan (100 requests a day) is too small for twice-hourly runs.
- **Collection.** A GitHub Actions workflow runs the collector twice an hour. New items are de-duplicated by link (or source and title), labeled with topic, confidence and tone, and appended to `news_history.csv` on a separate `news-data` branch (180 days kept). The app's News history tab charts net tone by day (share bullish minus share bearish) and the topic mix.
- **Limits.** Free hosting sleeps when idle (about a minute to wake and retrain); scheduled GitHub runs can be delayed; publisher feeds and the Finnhub and Marketaux free plans are for personal use; each saved article is filed under the first ticker that found it.
