"""Data loading and quality checks.

``load_articles`` reads the Reuters sample (local file, or this repo on GitHub when running in a
fresh Colab session) and ``DataValidator`` reports problems before any model sees the data.
``attach_reuters_dates`` adds the original 1987 publication dates so topics and tone can be
tracked over time.
"""
import io
import logging
import re
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

log = logging.getLogger("newsbot2")
REQUIRED_COLUMNS = {"doc_id", "title", "content", "category", "full_text"}

# Reuters-21578 original distribution (has <DATE> for every story). NLTK's ModApte file ids use the
# same NEWID numbers ("training/9285" is NEWID 9285), so the dates can be joined back on.
REUTERS_URLS = [
    "https://archive.ics.uci.edu/static/public/137/reuters+21578+text+categorization+collection.zip",
    "https://kdd.ics.uci.edu/databases/reuters21578/reuters21578.tar.gz",
]


class DataValidator:
    """Run quality checks on an article table and return a readable report.

    Checks: required columns, missing values, empty or very short texts, exact duplicates,
    and class balance.
    """

    def __init__(self, min_words=20, max_imbalance=5.0):
        self.min_words = min_words
        self.max_imbalance = max_imbalance

    def validate(self, df):
        """Return ``{'ok': bool, 'issues': [...], 'stats': {...}}`` for a DataFrame."""
        issues, stats = [], {"rows": int(len(df))}
        missing_cols = REQUIRED_COLUMNS - set(df.columns)
        if missing_cols:
            issues.append(f"missing columns: {sorted(missing_cols)}")
            return {"ok": False, "issues": issues, "stats": stats}
        nulls = df[list(REQUIRED_COLUMNS)].isnull().sum()
        if nulls.any():
            issues.append(f"missing values: {nulls[nulls > 0].to_dict()}")
        words = df["full_text"].fillna("").str.split().str.len()
        short = int((words < self.min_words).sum())
        stats.update(avg_words=round(float(words.mean()), 1), short_texts=short)
        if short:
            issues.append(f"{short} texts under {self.min_words} words")
        dups = int(df["full_text"].duplicated().sum())
        stats["duplicates"] = dups
        if dups:
            issues.append(f"{dups} exact duplicate texts")
        counts = df["category"].value_counts()
        stats["categories"] = counts.to_dict()
        if len(counts) > 1 and counts.max() / max(counts.min(), 1) > self.max_imbalance:
            issues.append(f"class imbalance above {self.max_imbalance}x")
        return {"ok": not issues, "issues": issues, "stats": stats}


def load_articles(path=None, url=None, validate=True):
    """Load the article table, de-duplicate it, and add a ``words`` column.

    Args:
        path: local CSV path (defaults to ``data/raw/reuters_newsbot_dataset.csv``).
        url: fallback URL if the local file is missing (e.g. the raw GitHub copy).
        validate: log the ``DataValidator`` report.
    """
    from config.settings import NewsBot2Config
    cfg = NewsBot2Config()
    p = Path(path) if path else cfg.data_csv
    src = p if p.exists() else (url or f"{cfg.repo_raw}/data/raw/{p.name}")
    try:
        df = pd.read_csv(src)
    except Exception as e:
        raise RuntimeError(f"Could not load the dataset from {src}: {e}") from e
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"dataset is missing columns: {sorted(missing)}")
    df = df.dropna(subset=["full_text", "category"]).drop_duplicates("full_text").reset_index(drop=True)
    df["words"] = df["full_text"].str.split().str.len()
    if validate:
        rep = DataValidator().validate(df)
        if rep["issues"]:
            log.info("data check: %s", "; ".join(rep["issues"]))
    return df


def _parse_sgm_dates(text):
    out = {}
    for block in re.findall(r"<REUTERS[^>]*?NEWID=\"(\d+)\"[^>]*>(.*?)</REUTERS>", text, re.S):
        newid, body = block
        m = re.search(r"<DATE>\s*([^<]+?)\s*</DATE>", body)
        if m:
            out[int(newid)] = m.group(1)
    return out


def _download_reuters_dates(timeout=120):
    for url in REUTERS_URLS:
        try:
            raw = urllib.request.urlopen(url, timeout=timeout).read()
            if url.endswith(".zip"):
                z = zipfile.ZipFile(io.BytesIO(raw))
                inner = [n for n in z.namelist() if n.endswith(".tar.gz")]
                raw = z.read(inner[0]) if inner else raw
            tf = tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz")
            dates = {}
            for m in tf.getmembers():
                if m.name.endswith(".sgm"):
                    dates.update(_parse_sgm_dates(tf.extractfile(m).read().decode("latin-1")))
            if dates:
                return dates
        except Exception as e:
            log.warning("Reuters dates not available from %s (%s)", url, e)
    return {}


def attach_reuters_dates(df, cache_csv=None):
    """Add a ``date`` column (original 1987 Reuters timestamps) to the article table.

    The dates are cached in ``data/processed/reuters_dates.csv`` after the first download.
    If neither the cache nor the download is available, ``date`` is left empty (NaT) and the
    time-based features fall back to the dated live feeds.
    """
    from config.settings import NewsBot2Config
    cache = Path(cache_csv) if cache_csv else NewsBot2Config().dates_csv
    if cache.exists():
        d = pd.read_csv(cache)
    else:
        dates = _download_reuters_dates()
        d = pd.DataFrame({"newid": list(dates), "date_raw": list(dates.values())})
        if len(d):
            cache.parent.mkdir(parents=True, exist_ok=True)
            d.to_csv(cache, index=False)
    out = df.copy()
    out["newid"] = out["doc_id"].astype(str).str.extract(r"(\d+)$")[0].astype("Int64")
    if len(d):
        d["date"] = pd.to_datetime(d["date_raw"].str.slice(0, 20), format="%d-%b-%Y %H:%M:%S", errors="coerce")
        out = out.merge(d[["newid", "date"]], on="newid", how="left")
    else:
        out["date"] = pd.NaT
    return out.drop(columns="newid")
