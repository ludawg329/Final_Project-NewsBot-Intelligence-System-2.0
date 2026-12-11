"""Tests for LDA/NMF topic discovery, quality metrics and trends."""
import numpy as np
import pandas as pd
import pytest

from src.analysis.topic_modeler import TopicModeler


@pytest.fixture(scope="module")
def docs(bot):
    return bot.df["processed"].tolist()


@pytest.mark.parametrize("method", ["lda", "nmf"])
def test_fit_shapes_and_words(docs, method):
    tm = TopicModeler(6, method)
    W = tm.fit_transform(docs)
    assert W.shape == (len(docs), 6)
    assert np.allclose(W.sum(1), 1, atol=1e-6)
    assert all(len(tm.get_topic_words(k, 8)) == 8 for k in range(6))


def test_bad_method():
    with pytest.raises(ValueError):
        TopicModeler(5, "pca")


def test_too_few_docs():
    with pytest.raises(ValueError):
        TopicModeler(5, "nmf", min_df=1).fit_transform(["a b", "c d"])


def test_quality_metrics(bot):
    tm = bot.topics
    assert tm.coherence_umass() < 0          # UMass is a log score, negative by construction
    assert 0 < tm.diversity() <= 1
    assert tm.purity(bot.df.category) > 0.6  # NMF rediscovers most of the real categories


def test_article_topics_and_table(bot):
    top = bot.topics.get_article_topics(bot.prep("OPEC oil production quota crude price barrel"))
    assert len(top) == 3 and "oil" in top[0][2]
    assert len(bot.topics.topics_table()) == bot.topics.n_topics


def test_trends_and_emerging(bot):
    tr = bot.topics.track_topic_trends(bot.df["date"], freq="M")
    assert len(tr) >= 3 and "n_docs" in tr
    em = TopicModeler.emerging_topics(tr)
    assert len(em) == 3


def test_trends_without_dates(bot):
    assert bot.topics.track_topic_trends([None] * len(bot.df)).empty


def test_choose_n_topics(docs):
    t = TopicModeler.choose_n_topics(docs[:400], candidates=(4, 6), min_df=3)
    assert list(t.n_topics) == [4, 6] and {"coherence_umass", "diversity"} <= set(t.columns)


def test_visualize(bot, tmp_path):
    fig = bot.topics.visualize_topics(path=tmp_path / "topics.html")
    assert fig is not None
