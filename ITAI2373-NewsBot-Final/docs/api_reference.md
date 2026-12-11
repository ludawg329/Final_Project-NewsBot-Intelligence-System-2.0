# API Reference

Generated from the docstrings in `src/` and `config/`. Run code from the `ITAI2373-NewsBot-Final/` folder so `src` and `config` import.

## `config.settings`

Central configuration for NewsBot 2.0.

### class `NewsBot2Config()`

All NewsBot 2.0 settings in one object (paths, model names, thresholds).

Change a value here (or pass keyword arguments) instead of editing module code, e.g.
``NewsBot2Config(n_topics=10, low_confidence=0.7)``.

- **`ensure_dirs()`**: Create the data/results/models folders if they are missing.

## `src.newsbot_system`

NewsBot 2.0 integrated system: every module behind one object.

### class `NewsBot2IntegratedSystem(config=None)`

Complete NewsBot 2.0 with all four modules connected.

Args:
    config: ``NewsBot2Config`` (defaults are fine).

- **`build(df=None, fast=False, with_dates=True, entity_sample=None)`**: Load data and fit every component. ``fast=True``: no downloads, LSA embeddings.
- **`comprehensive_analysis(article_text, title='')`**: Run one article through every module. Never raises: errors come back as ``{'error': ...}``.
- **`batch_analysis(articles, progress=False)`**: Analyze many texts; one failure does not stop the batch. Returns a DataFrame.
- **`query_interface(user_query)`**: Answer a natural-language question (see ``ConversationalInterface``).
- **`live_feed(limit=20)`**: Latest dated items from the official feeds, with topic and tone.
- **`evaluate()`**: Held-out classification results and calibration data.
- **`generate_insights_report(report_type='comprehensive', path=None)`**: Key findings and summary tables; writes Markdown when ``path`` is given.

- `NewsBot2` is an alias of `NewsBot2IntegratedSystem`.

## `src.analysis.classifier`

Enhanced classification with confidence scoring (builds on the midterm topic model).

### class `AdvancedNewsClassifier(embedder=None, low_confidence=0.6, C=10, random_state=42)`

Two-level news classifier with confidence scores and explanations.

Works on meaning vectors. Pass an ``Embedder`` to classify raw text directly.

Example:
    >>> clf = AdvancedNewsClassifier(embedder=emb).train(X_train, y_train)
    >>> clf.predict_with_confidence("The Fed raised the discount rate")
    {'topic': 'Interest Rates', 'confidence': 0.97, 'review': False, 'alternatives': [...], 'themes': [...]}

- **`train(X, y, titles=None)`**: Fit on vectors ``X`` (n, d) and labels ``y``. ``titles`` enable nearest-example explanations.
- **`classes_()`**
- **`predict_proba(X_or_texts)`**
- **`predict(X_or_texts, n_alternatives=2)`**: Return one dict per item: topic, confidence, review flag and runner-up topics.
- **`predict_with_confidence(article_text)`**: Full two-level label for one raw article text.
- **`themes(text)`**: Level-2 market themes found by keyword rules (an article can have several).
- **`explain_prediction(article_text, k=3)`**: Explain a label with the most similar training articles and their labels.

## `src.analysis.ner_extractor`

Named entities, typed relationships and the entity knowledge graph (Module A).

### `normalize_entity(name)`

Canonical form of an entity name (aliases, whitespace, trailing punctuation).

### class `EntityRelationshipMapper(nlp=None, use_spacy=True)`

Extract entities and relationships and build a knowledge graph over many articles.

Example:
    >>> em = EntityRelationshipMapper()
    >>> em.extract_entities("Chevron agreed to buy Gulf for $13 billion.")
    [{'text': 'Chevron', 'label': 'ORG'}, ...]
    >>> G = em.build_knowledge_graph(texts)
    >>> em.find_entity_connections(G, 'Japan', 'OPEC')

- **`extract_entities(article_text, labels=None, with_spans=False)`**: Entities in one text: spaCy (or regex fallback) plus TICKER and PERCENT rules.
- **`extract_relationships(article_text)`**: Typed (subject, relation, object) triples between named entities in one text.
- **`build_knowledge_graph(articles, typed=True)`**: Co-occurrence graph (edge ``weight`` = articles mentioning both), plus typed relations.
- **`strongest_links(G, n=10)`**
- **`hubs(G, n=10)`**: Most connected entities by weighted degree.
- **`find_entity_connections(G, entity1, entity2, max_hops=3)`**: How two entities are connected: direct link strength or the shortest path between them.

- `EntityMapper` is an alias of `EntityRelationshipMapper`.

## `src.analysis.sentiment_analyzer`

Market tone (Bullish / Bearish / Neutral) with emotions and tracking over time.

### `load_phrasebank(timeout=60)`

Download Financial PhraseBank (66% agreement) as a DataFrame with ``text`` and ``tone``.

### class `SentimentEvolutionTracker(preprocessor=None, training_data=None, download=True, random_state=42)`

Bullish/Bearish/Neutral tone with confidence, emotions, trends and anomalies.

Args:
    preprocessor: callable used inside the TF-IDF model (the shared ``TextPreprocessor``).
    training_data: optional DataFrame with ``text``/``tone``; downloads PhraseBank when None.
    download: set False to skip the download (uses VADER / word-list fallback).

- **`predict(texts)`**: Tone labels for a list of texts.
- **`emotion_scores(text)`**: Share of words that signal fear / greed / uncertainty / trust.
- **`analyze_sentiment(article_text)`**: Tone, confidence, emotions and the sentences that drive the tone.
- **`track_sentiment_over_time(df, date_col='date', tone_col='tone', freq='W', group_col=None)`**: Share of Bullish/Bearish/Neutral per period (optionally per topic) plus a net-tone index.
- **`detect_sentiment_anomalies(timeline, col='net_tone', z=2.0, min_docs=3)`**: Periods whose net tone is more than ``z`` standard deviations from the mean.

- `ToneAnalyzer` is an alias of `SentimentEvolutionTracker`.

## `src.analysis.topic_modeler`

Topic discovery with LDA and NMF (Module A).

### class `TopicModeler(n_topics=8, method='nmf', max_df=0.5, min_df=5, max_features=5000, random_state=42)`

LDA or NMF topic model with quality metrics, trends and visualization.

Args:
    n_topics: number of topics.
    method: ``'lda'`` or ``'nmf'``.
    max_df, min_df, max_features: vocabulary settings.

Example:
    >>> tm = TopicModeler(8, 'nmf'); W = tm.fit_transform(processed_texts)
    >>> tm.get_topic_words(0)

- **`fit_transform(documents)`**: Train the topic model and return the article-by-topic share matrix (rows sum to 1).
- **`transform(documents)`**: Topic shares for new documents.
- **`get_article_topics(article_text, top=3)`**: ``[(topic_id, share, label), ...]`` for one preprocessed article.
- **`get_topic_words(topic_id, n_words=10)`**
- **`topic_label(topic_id, n=3)`**
- **`topics_table(n_words=8)`**: One row per topic: id, label, top words, share of articles where it is the main topic.
- **`coherence_umass(n_words=10)`**: Mean UMass coherence over topics (closer to 0 is better), from document co-occurrence.
- **`diversity(n_words=10)`**: Share of unique words across all topics' top words (1.0 = no overlap).
- **`choose_n_topics(documents, candidates=(6, 8, 10, 12), method='nmf', **kw)`**: Fit one model per candidate and report coherence and diversity to pick ``n_topics``.
- **`purity(labels)`**: Share of articles whose main topic's most common real label matches their own label.
- **`track_topic_trends(dates, freq='W', min_docs=5)`**: Average topic share per period (``freq`` 'D', 'W', 'M') for dated articles.
- **`emerging_topics(trends, top=3)`**: Topics whose share rose most between the first and last half of the timeline.
- **`visualize_topics(path=None, n_words=8)`**: Interactive bar chart of topic words (plotly HTML if installed, else matplotlib).

- `TopicDiscoveryEngine` is an alias of `TopicModeler`.

## `src.conversation.intent_classifier`

Intent classification for user questions (Module D).

### class `IntentClassifier(examples=None, min_model_conf=0.3)`

Rules first, then a trained model.

Example:
    >>> IntentClassifier().classify("How many oil articles are bearish?")
    {'intent': 'count', 'confidence': 1.0, 'source': 'rule'}

- **`classify(query)`**: ``{'intent', 'confidence', 'source'}`` for one query ('rule' or 'model').

## `src.conversation.query_processor`

Query understanding: filters, time windows, entities and multi-part questions (Module D).

### class `QueryProcessor(reference_date=None, known_entities=None, nlp=None)`

Turn a question into an intent-ready structure of filters.

Args:
    reference_date: "today" for time phrases (defaults to now; the system passes the newest
        article date so "this week" means the last week of the collection).
    known_entities: optional set of entity names (e.g. graph nodes) for lowercase matching.
    nlp: optional spaCy pipeline for entity extraction from the question.

- **`topic_filter(q)`**
- **`tone_filter(q)`**
- **`time_filter(q)`**: ``(start, end, phrase)`` for 'today', 'this week', 'last month', 'past N days', 'since <date>'.
- **`entity_filter(q)`**
- **`split_parts(q)`**: Split a multi-part question ('..., and also ...', '...; ...', '... then ...').
- **`process(q)`**: All filters for one question part.

## `src.conversation.response_generator`

Response generation and the conversational interface with memory (Module D).

### class `ResponseGenerator()`

Format results as short, readable answers.

- **`describe_filters(f)`**
- **`search_results(res, f)`**
- **`table(title, series)`**

### class `ConversationalInterface(df, search, summarizer=None, entity_mapper=None, graph=None, results_dir='data/results', intent_classifier=None, nlp=None)`

Natural-language front end for NewsBot.

Args:
    df: article table with ``category``, ``tone``, ``title``, ``full_text``, ``content`` (``date`` optional).
    search: ``SemanticSearchEngine``.
    summarizer: ``IntelligentSummarizer`` (optional).
    entity_mapper / graph: for "who is in these" and "how is X connected to Y" (optional).
    results_dir: where exports are written.

- **`classify_intent(q)`**
- **`extract_query_entities(q)`**
- **`process_query(user_query)`**: Answer one user message (possibly with several parts). Returns the answer text.
- **`handle_follow_up(follow_up_query)`**

- `ConversationManager` is an alias of `ConversationalInterface`.

## `src.data_processing.data_validator`

Data loading and quality checks.

### class `DataValidator(min_words=20, max_imbalance=5.0)`

Run quality checks on an article table and return a readable report.

Checks: required columns, missing values, empty or very short texts, exact duplicates,
and class balance.

- **`validate(df)`**: Return ``{'ok': bool, 'issues': [...], 'stats': {...}}`` for a DataFrame.

### `load_articles(path=None, url=None, validate=True)`

Load the article table, de-duplicate it, and add a ``words`` column.

Args:
    path: local CSV path (defaults to ``data/raw/reuters_newsbot_dataset.csv``).
    url: fallback URL if the local file is missing (e.g. the raw GitHub copy).
    validate: log the ``DataValidator`` report.

### `attach_reuters_dates(df, cache_csv=None)`

Add a ``date`` column (original 1987 Reuters timestamps) to the article table.

The dates are cached in ``data/processed/reuters_dates.csv`` after the first download.
If neither the cache nor the download is available, ``date`` is left empty (NaT) and the
time-based features fall back to the dated live feeds.

## `src.data_processing.feature_extractor`

Feature extraction: TF-IDF, word counts, and hand-made market features.

### class `FeatureExtractor(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.9)`

Build TF-IDF / count matrices and simple numeric features for news text.

Example:
    >>> fx = FeatureExtractor().fit(processed_texts)
    >>> X = fx.tfidf_transform(processed_texts)
    >>> fx.top_terms(X[0], n=5)

- **`fit(processed_texts)`**: Learn the vocabularies from preprocessed texts.
- **`tfidf_transform(processed_texts)`**
- **`count_transform(processed_texts)`**
- **`top_terms(row, n=10)`**: Highest-weighted terms of one TF-IDF row (or a dense vector).
- **`market_features(text)`**: Counts of percentages, money amounts, numbers and words for one raw text.

## `src.data_processing.feed_reader`

Live, dated news from official RSS feeds (Federal Reserve, SEC).

### `parse_rss(xml, source, limit=None)`

Parse RSS ``<item>`` elements into rows with source, title, date and link.

### `fetch_feed_items(feeds, user_agent, limit=20, timeout=20)`

Download and parse each feed. Returns ``(DataFrame, errors)``.

## `src.data_processing.text_preprocessor`

Text cleaning and normalization (enhanced from the midterm).

### class `TextPreprocessor(lemmatize=True)`

Clean, tokenize, drop stop words and lemmatize market news text.

Example:
    >>> prep = TextPreprocessor()
    >>> prep("$TSLA jumps 8.5% after a $1.2 billion deal")
    'ticker_tsla jump pctnum moneynum deal'

- **`clean(text)`**: Lowercase and normalize one text; returns '' for empty or non-string input.
- **`tokens(text)`**: Return the cleaned, filtered and lemmatized tokens of one text.
- **`transform(texts)`**: Preprocess a list of texts.
- **`sentences(text)`**: Split text into sentences (NLTK punkt if available, regex otherwise).

## `src.language_models.embeddings`

Semantic embeddings and search by meaning.

### `md5(text)`



### class `Embedder(model_name='sentence-transformers/all-mpnet-base-v2', cache_path=None, fallback_corpus=None, force_fallback=False, max_seq_length=256)`

Encode texts as L2-normalized vectors (mpnet if available, LSA fallback otherwise).

Args:
    model_name: sentence-transformers model id.
    cache_path: ``.npz`` file with ``keys`` (MD5 of text) and ``vecs`` (precomputed vectors).
    fallback_corpus: texts used to fit the LSA fallback when mpnet is unavailable.
    force_fallback: skip sentence-transformers (fast tests).

- **`backend()`**
- **`refit_fallback(corpus)`**: Re-fit the LSA fallback on a new corpus (no effect when mpnet is loaded).
- **`encode(texts, batch_size=32)`**: Return an ``(n, d)`` array of unit vectors for ``texts``.
- **`save_cache(path=None)`**: Write the vector cache to ``.npz`` (only meaningful for the mpnet backend).

### class `SemanticSearchEngine(df, embedder, vectors=None)`

Search articles by meaning instead of exact keywords.

Args:
    df: article table (needs ``title``, ``full_text``; ``processed`` enables query expansion).
    embedder: an ``Embedder``.
    vectors: optional precomputed article vectors (same order as ``df``).

- **`encode_documents(documents)`**: Encode a list of documents into meaning vectors.
- **`semantic_search(query_text, k=5, mask=None, min_score=None, dedupe=True)`**: Return the ``k`` closest articles to a natural-language query, with a ``score`` column.
- **`find_similar_articles(index, k=5)`**: Articles most similar to the article at row ``index`` (excluding itself).
- **`expand_query(query, k=5, n_terms=4)`**: Pseudo-relevance feedback: add the most telling words from the top hits.
- **`cluster_similar_content(n_clusters=8, random_state=42)`**: Group articles into story clusters with k-means on the meaning vectors.
- **`near_duplicates(threshold=0.95)`**: Pairs of articles whose vectors are almost identical (possible re-sends).

## `src.language_models.generator`

Content enhancement and automatic insight generation (Module B).

### class `ContentEnhancer(search=None, graph=None, entity_mapper=None)`

Add context and generate insights.

Args:
    search: a ``SemanticSearchEngine`` (for related articles); optional.
    graph: a knowledge graph from ``EntityRelationshipMapper``; optional.
    entity_mapper: used to find entities in new text; optional.

- **`explain_terms(text)`**
- **`key_numbers(text, n=6)`**: Figures the article reports, e.g. '370 mln dlrs', '5.5 pct'.
- **`entity_background(text, n=5)`**: What the knowledge graph knows about each entity: mentions and closest partners.
- **`enhance_article(article_text, k_related=3)`**: Article context: glossary notes, key numbers, entity background, related articles.
- **`generate_insights(df, tone_share=None, graph=None, confidence=None, topic_trends=None)`**: Plain-English findings from the computed results (tone by topic, hubs, confidence, trends).
- **`detect_information_gaps(df, topic, required=('who', 'how much', 'when'))`**: Simple coverage check for a topic: how many articles give an amount, a date and a named actor.

### `insights_table(findings)`



## `src.language_models.summarizer`

Article summarization with quality checks (Module B).

### `rouge_n(reference, candidate, n=1)`

ROUGE-N precision/recall/F1 between two texts.

### `rouge_l(reference, candidate)`

ROUGE-L F1 (longest common subsequence).

### class `IntelligentSummarizer(embedder, abstractive_model='sshleifer/distilbart-cnn-12-6')`

Extractive (default) or abstractive summaries, headlines and quality scores.

Args:
    embedder: an ``Embedder`` for sentence vectors.
    abstractive_model: Hugging Face model id used by ``summarize_article(..., method='abstractive')``.

- **`summarize_article(article_text, summary_type='balanced', method='extractive', n=None)`**: Summarize one article. ``summary_type`` is 'brief' (1 sentence), 'balanced' (2) or 'detailed' (4).
- **`summarize_multiple_articles(articles, n=3, focus_topic=None)`**: One summary for several articles: pick the most central sentences across all of them,
- **`generate_headlines(article_text, max_words=10)`**: Short informative headline from the most central sentence.
- **`assess_summary_quality(original_text, summary, reference=None)`**: Compression, grounding (share of summary words found in the article) and ROUGE.

- `Summarizer` is an alias of `IntelligentSummarizer`.

## `src.multilingual.cross_lingual_analyzer`

Cross-language comparison and regional context (Module C).

### class `CrossLingualAnalyzer(classify, tone, detector=None, translator=None)`

Compare topic and tone coverage across languages.

Args:
    detector: ``LanguageDetector``; translator: ``Translator``;
    classify: function ``list[str] -> list[dict]`` (topic + confidence) for English text;
    tone: function ``list[str] -> list[str]`` for English text.

- **`process(items)`**: Detect, translate and analyze items.
- **`compare_coverage(processed)`**: Per language: items, topics found, tone mix and average confidence.
- **`compare_event(processed, event)`**: Side-by-side view of one event across languages (where coverage agrees or differs).
- **`extract_cultural_context(text, source_language=None)`**: Regions whose institutions, currencies or markets the text refers to.

### class `MultilingualProcessor(classify, tone, translation_models=None)`

One object for Module C: detection, translation, cross-language analysis and context.

- **`detect_language(text)`**
- **`translate_text(text, target_language='en')`**
- **`analyze_cross_lingual(items)`**
- **`extract_cultural_context(text, source_language=None)`**

## `src.multilingual.language_detector`

Language identification with confidence (Module C).

### class `LanguageDetector(seed=0, force_fallback=False)`

Detect the language of a text with a confidence score.

Example:
    >>> LanguageDetector().detect("La Reserva Federal mantuvo las tasas")
    ('es', 0.99)

- **`detect(text)`**: Return ``(language_code, confidence)``; ``('unknown', 0.0)`` for empty or symbol-only text.
- **`detect_mixed(text)`**: Per-sentence languages for code-switched text: ``[(sentence, lang, conf), ...]``.
- **`name(code)`**

## `src.multilingual.translator`

Translation to English with a quality check (Module C).

### class `Translator(models=None)`

Translate supported languages to English.

Args:
    models: mapping of language code -> MarianMT model id.

- **`supports(lang)`**
- **`to_english(text, src)`**: English translation of ``text`` from language ``src``; None if unsupported or unavailable.
- **`assess_quality(source, translation)`**: Reference-free checks: numbers kept, capitalized names kept, length ratio in range.

## `src.utils.evaluation`

Evaluation helpers shared by the notebooks and tests.

### `classification_summary(y_true, y_pred, labels=None)`

Accuracy, macro-F1, the per-class report (as a DataFrame) and the confusion matrix.

### `calibration_table(confidence, correct, bins=(0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))`

Accuracy per confidence bin: shows whether high confidence really means 'usually right'.

### `expected_calibration_error(confidence, correct, n_bins=10)`

ECE: average gap between confidence and accuracy (0 = perfectly calibrated).

### `review_tradeoff(confidence, correct, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9))`

For each review threshold: share sent to a person and accuracy on the auto-filed rest.

### `intent_accuracy(classifier, labeled_queries)`

Accuracy of an intent classifier on ``[(query, intent), ...]`` plus the misses.

### `timed(fn, *args, repeat=3, **kw)`

Median wall time (seconds) of ``fn(*args, **kw)``.

## `src.utils.export`

Report generation: save analysis results as CSV, JSON or a Markdown report.

### `export_csv(df, path, columns=None)`



### `export_json(obj, path)`



### `markdown_report(title, sections, disclaimer=None)`

Build a Markdown report. ``sections`` is a list of ``(heading, content)`` where content is a
string, a list of bullet strings, a dict, or a DataFrame.

### `export_markdown(title, sections, path, disclaimer=None)`



## `src.utils.visualization`

Plotting functions used across the notebooks (matplotlib; each returns the figure).

### `plot_calibration(cal_table, title='Accuracy by confidence level (held-out articles)')`



### `plot_topic_vs_label(crosstab, title='Topics found without labels vs. the real categories')`



### `plot_tone_share(share, title='Tone by category')`



### `plot_trends(trends, title='Topic share over time', top=6)`

Line chart of the ``top`` most variable columns of a period-indexed table.

### `plot_net_tone(timeline, title='Net tone over time (Bullish share - Bearish share)', anomalies=None)`



### `plot_entity_graph(G, top=25, seed=42, title='Entity links (blue = organization, red = person, green = place)')`



### `plot_language_coverage(processed, title='Tone by language (after translation)')`


## Web app and live news helpers

### `config.settings.FEED_CATALOG`
`{group: {feed name: RSS URL}}` with ten free feeds (central banks and regulators, economic data, market news). Also available as `NewsBot2Config().feed_catalog`. `bot.live_feed(limit=20, feeds=None)` accepts any `{name: url}` dict.

### `src.data_processing.feed_reader.fetch_feed_items(feeds, user_agent, limit=20, timeout=20, workers=8)`
Downloads the feeds in parallel. Returns `(DataFrame[source, title, link, date], errors)`; titles have HTML entities decoded and dates are converted to US Central time.

### `src.data_processing.market_news`
- `clean_ticker(symbol)` → upper-case ticker such as `"TSLA"`; raises `ValueError` for anything that isn't a ticker.
- `fetch_company_news(symbol, days=7, api_key=None, limit=50)` → `(DataFrame[date, ticker, source, headline, summary, url], error)`. Uses Finnhub's company-news API; the key defaults to `FINNHUB_API_KEY`. `error` is `None` or a short message (missing key, bad ticker, rate limit).
- `parse_company_news(items, ticker, limit=50)` → tidy, de-duplicated DataFrame, newest first.
- `fetch_marketaux_news(symbol, days=7, api_key=None, limit=3)` → same table from Marketaux (key defaults to `MARKETAUX_API_KEY`); `parse_marketaux(payload, ticker)` parses its JSON.
- `fetch_news_with_fallback(symbol, days=7, finnhub_key=None, marketaux_key=None)` → `(DataFrame, error, provider)`: Finnhub first, Marketaux only when Finnhub has no articles and a Marketaux key is set.

### `src.lite`
- `build_lite_bot(config=None, with_dates=True)` → a `NewsBot2IntegratedSystem` built for small servers (see the deployment guide).
- `label_headlines(bot, df, text_col="title")` → adds `topic`, `confidence`, `review`, `tone` columns.
- `flatten_catalog(catalog)` → `{name: url}`.
- `net_tone_by_day(df, date_col="date", tone_col="tone")` → DataFrame of daily `net_tone` (share bullish minus share bearish) and `items`.

### `scripts/collect_news.py`
`python scripts/collect_news.py --out news_history.csv [--per-feed 30] [--keep-days 180]`. Collects all catalog feeds (and `WATCHLIST` tickers when `FINNHUB_API_KEY` is set), labels new items and appends them to the CSV. Run by `.github/workflows/collect-news.yml`.

### Current news for the chat (`src.lite`)
- `current_news_frame(*tables)` → one de-duplicated table (title, content, full_text, category, tone, date, source, link) from the collected history and live feed tables, newest first. `full_text` starts with the source name so "SEC news" matches.
- `current_news_index(bot, df, graph_sample=600)` → `{"df", "search", "graph"}`: vectors, a search engine and an entity graph for that table.
- `current_news_chat(bot, index)` → a `ConversationalInterface` over current news with its own memory.

`fetch_feed_items` also returns a `summary` column (the item's description as plain text, at most 400 characters).

### On-demand company news in the chat (`src.lite`)
- `detect_tickers(question, extra=(), limit=3)` → tickers a question asks about, in the order written: `$TSLA` (any ticker), a known ticker such as `NVDA`, or a company name such as "Tesla" (from `COMPANY_TICKERS`). Words such as SEC, Fed and AI are never treated as tickers.
- `company_news_frame(labeled, names=None)` → turns labeled Finnhub rows into rows for `current_news_frame`; the source reads "Tesla (TSLA) · Reuters" so name searches match.
- `add_to_chat(bot, chat, rows)` → adds new articles to a running chat, keeps its memory and returns how many were new (links already in the chat are skipped).

In the web app, a Current news question that names a company or ticker first fetches that company's last 7 days of Finnhub news (cached for 10 minutes, at most 3 tickers per question) and the answer starts with a line saying what was fetched.
