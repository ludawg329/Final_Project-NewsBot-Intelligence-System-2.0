"""Shared pytest fixtures. Tests use the fast build (no downloads), so they run anywhere in a few seconds."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")


@pytest.fixture(scope="session")
def articles():
    from src.data_processing.data_validator import load_articles
    return load_articles(ROOT / "data" / "raw" / "reuters_newsbot_dataset.csv", validate=False)


@pytest.fixture(scope="session")
def bot(articles, tmp_path_factory):
    from config.settings import NewsBot2Config
    from src.newsbot_system import NewsBot2IntegratedSystem
    cfg = NewsBot2Config(results_dir=tmp_path_factory.mktemp("results"))
    df = articles.copy()
    # synthetic dates (spread over 20 weeks) so the time features can be tested without downloads
    df["date"] = pd.Timestamp("1987-03-02") + pd.to_timedelta(np.arange(len(df)) % 140, unit="D")
    return NewsBot2IntegratedSystem(cfg).build(df=df, fast=True, entity_sample=200)
