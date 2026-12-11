"""NewsBot 2.0 integrated system: every module behind one object.

    from src.newsbot_system import NewsBot2IntegratedSystem
    bot = NewsBot2IntegratedSystem().build()        # loads data, trains/fits every module
    bot.comprehensive_analysis("The Fed raised the discount rate ...")
    bot.query_interface("show me bearish oil news")
    bot.generate_insights_report()

``build(fast=True)`` skips the slow parts (PhraseBank download, translation models, mpnet) and is
what the unit tests use; the notebooks call ``build()`` for the full system.
"""
import logging
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config.settings import NewsBot2Config

from ._compat import load_spacy
from .analysis.classifier import AdvancedNewsClassifier
from .analysis.ner_extractor import EntityRelationshipMapper
from .analysis.sentiment_analyzer import SentimentEvolutionTracker
from .analysis.topic_modeler import TopicModeler
from .conversation.response_generator import ConversationalInterface
from .data_processing.data_validator import DataValidator, attach_reuters_dates, load_articles
from .data_processing.feed_reader import fetch_feed_items
from .data_processing.text_preprocessor import TextPreprocessor
from .language_models.embeddings import Embedder, SemanticSearchEngine
from .language_models.generator import ContentEnhancer
from .language_models.summarizer import IntelligentSummarizer
from .multilingual.cross_lingual_analyzer import MultilingualProcessor
from .utils import export

log = logging.getLogger("newsbot2")


class NewsBot2IntegratedSystem:
    """Complete NewsBot 2.0 with all four modules connected.

    Args:
        config: ``NewsBot2Config`` (defaults are fine).
    """

    version = "2.0"

    def __init__(self, config=None):
        self.cfg = (config or NewsBot2Config()).ensure_dirs()
        self.ready = False
        self.timings = {}

    # ------------------------------------------------------------------------------------
    def build(self, df=None, fast=False, with_dates=True, entity_sample=None):
        """Load data and fit every component. ``fast=True``: no downloads, LSA embeddings."""
        t = time.time()
        cfg = self.cfg
        self.df = (df.copy() if df is not None else load_articles(cfg.data_csv)).reset_index(drop=True)
        if "words" not in self.df:
            self.df["words"] = self.df["full_text"].str.split().str.len()
        self.data_report = DataValidator().validate(self.df)
        if with_dates and not fast and "date" not in self.df:
            self.df = attach_reuters_dates(self.df, cfg.dates_csv)
        self.prep = TextPreprocessor()
        self.df["processed"] = self.prep.transform(self.df["full_text"])
        self.timings["data"] = time.time() - t

        t = time.time()
        self.embedder = Embedder(cfg.embedding_model, cfg.embedding_cache, fallback_corpus=self.df["full_text"].tolist(), force_fallback=fast)
        self.E = self.embedder.encode(self.df["full_text"].tolist())
        idx = np.arange(len(self.df))
        strat = self.df["category"] if self.df["category"].value_counts().min() >= 2 else None
        self.idx_tr, self.idx_te = train_test_split(idx, test_size=0.2, random_state=cfg.random_state, stratify=strat)
        self.classifier = AdvancedNewsClassifier(self.embedder, cfg.low_confidence).train(
            self.E[self.idx_tr], self.df["category"].values[self.idx_tr], self.df["title"].values[self.idx_tr])
        self.timings["classifier"] = time.time() - t

        t = time.time()
        self.topics = TopicModeler(cfg.n_topics, "nmf", min_df=2 if len(self.df) < 200 else 5)
        self.doc_topics = self.topics.fit_transform(self.df["processed"])
        self.df["topic_id"] = self.doc_topics.argmax(1)
        self.timings["topics"] = time.time() - t

        t = time.time()
        self.tone = SentimentEvolutionTracker(self.prep, download=not fast)
        self.df["tone"] = self.tone.predict(self.df["full_text"].tolist())
        self.timings["tone"] = time.time() - t

        t = time.time()
        nlp = None if fast else load_spacy()
        self.entities = EntityRelationshipMapper(nlp=nlp, use_spacy=not fast)
        n = min(entity_sample or cfg.entity_sample, len(self.df))
        self.entity_sample = self.df.sample(n, random_state=cfg.random_state)
        self.graph = self.entities.build_knowledge_graph(self.entity_sample["full_text"].tolist())
        self.timings["entities"] = time.time() - t

        t = time.time()
        self.search = SemanticSearchEngine(self.df, self.embedder, self.E)
        self.summarizer = IntelligentSummarizer(self.embedder)
        self.enhancer = ContentEnhancer(self.search, self.graph, self.entities)
        classify = lambda texts: self.classifier.predict(list(texts))
        self.multilingual = MultilingualProcessor(classify, self.tone.predict, None if fast else cfg.translation_models)
        if fast:
            self.multilingual.translator.available = False
        self.chat = ConversationalInterface(self.df, self.search, self.summarizer, self.entities, self.graph,
                                            results_dir=cfg.results_dir, nlp=nlp)
        self.timings["language+chat"] = time.time() - t
        self.ready = True
        return self

    def _check(self):
        if not self.ready:
            raise RuntimeError("call build() first")

    # ------------------------------------------------------------------------------------
    def comprehensive_analysis(self, article_text, title=""):
        """Run one article through every module. Never raises: errors come back as ``{'error': ...}``."""
        self._check()
        if not isinstance(article_text, str) or len(article_text.split()) < 3:
            return {"error": "Please give at least a sentence of text."}
        try:
            lang, lconf = self.multilingual.detect_language(article_text)
            english = self.multilingual.translator.to_english(article_text, lang) if lang not in ("en", "unknown") else article_text
            translated = english is not None and lang not in ("en", "unknown")
            english = english or article_text
            label = self.classifier.predict_with_confidence(english)
            sent = self.tone.analyze_sentiment(english)
            processed = self.prep(english)
            return {
                "title": title or english[:80],
                "language": {"code": lang, "confidence": lconf, "translated": translated,
                             "regions": self.multilingual.extract_cultural_context(article_text)},
                "classification": label,
                "sentiment": sent,
                "entities": self.entities.extract_entities(english, labels={"ORG", "PERSON", "GPE", "MONEY", "PERCENT", "TICKER"})[:12],
                "relationships": self.entities.extract_relationships(english)[:6],
                "topics": self.topics.get_article_topics(processed) if processed else [],
                "summary": self.summarizer.summarize_article(english, "brief"),
                "enhancements": self.enhancer.enhance_article(english),
            }
        except Exception as e:  # keep the system up; log the full trace for debugging
            log.exception("analysis failed")
            return {"error": f"{type(e).__name__}: {e}"}

    analyze_article = comprehensive_analysis

    def batch_analysis(self, articles, progress=False):
        """Analyze many texts; one failure does not stop the batch. Returns a DataFrame."""
        rows = []
        for i, a in enumerate(articles):
            text, title = (a if isinstance(a, tuple) else (a, ""))
            r = self.comprehensive_analysis(text, title)
            if "error" in r:
                rows.append({"title": title or str(text)[:60], "error": r["error"]})
            else:
                rows.append({"title": r["title"], "language": r["language"]["code"], "topic": r["classification"]["topic"],
                             "confidence": r["classification"]["confidence"], "review": r["classification"]["review"],
                             "tone": r["sentiment"]["tone"], "summary": r["summary"]})
            if progress and (i + 1) % 10 == 0:
                log.info("analyzed %d/%d", i + 1, len(articles))
        return pd.DataFrame(rows)

    def query_interface(self, user_query):
        """Answer a natural-language question (see ``ConversationalInterface``)."""
        self._check()
        return self.chat.process_query(user_query)

    process_query = query_interface

    def live_feed(self, limit=20, feeds=None):
        """Latest dated items from RSS feeds (default: ``cfg.feeds``), with topic and tone."""
        feed, errors = fetch_feed_items(feeds or self.cfg.feeds, self.cfg.user_agent, limit)
        if len(feed):
            labs = self.classifier.predict(feed["title"].tolist())
            feed["topic"] = [x["topic"] for x in labs]
            feed["confidence"] = [x["confidence"] for x in labs]
            feed["tone"] = self.tone.predict(feed["title"].tolist())
        return feed, errors

    # ------------------------------------------------------------------------------------
    def evaluate(self):
        """Held-out classification results and calibration data."""
        self._check()
        pred = self.classifier.predict(self.E[self.idx_te])
        y = self.df["category"].values[self.idx_te]
        y_hat = np.array([p["topic"] for p in pred])
        conf = np.array([p["confidence"] for p in pred])
        return {"y_true": y, "y_pred": y_hat, "confidence": conf, "correct": y_hat == y, "accuracy": float(np.mean(y_hat == y))}

    def generate_insights_report(self, report_type="comprehensive", path=None):
        """Key findings and summary tables; writes Markdown when ``path`` is given."""
        self._check()
        ev = self.evaluate()
        share = pd.crosstab(self.df["category"], self.df["tone"], normalize="index")
        trends = None
        if "date" in self.df and self.df["date"].notna().sum() > 50:
            trends = self.topics.track_topic_trends(self.df["date"], freq="M")
        findings = ContentEnhancer.generate_insights(self.df, share, self.graph, ev["confidence"], trends)
        sections = [("Key findings", findings),
                    ("System", {"articles": len(self.df), "embedding backend": self.embedder.backend,
                                "tone backend": self.tone.backend, "entity backend": self.entities.backend,
                                "held-out accuracy": f"{ev['accuracy']:.3f}"}),
                    ("Tone by category", share.round(3)),
                    ("Discovered topics", self.topics.topics_table())]
        if report_type == "trends" and trends is not None:
            sections.append(("Topic trends", trends.round(3)))
        if path:
            export.export_markdown("NewsBot 2.0 insights report", sections, path, self.cfg.disclaimer)
        return {"findings": findings, "sections": sections}


# Short name
NewsBot2 = NewsBot2IntegratedSystem
