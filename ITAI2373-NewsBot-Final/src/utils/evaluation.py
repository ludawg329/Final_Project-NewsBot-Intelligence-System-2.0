"""Evaluation helpers shared by the notebooks and tests."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def classification_summary(y_true, y_pred, labels=None):
    """Accuracy, macro-F1, the per-class report (as a DataFrame) and the confusion matrix."""
    labels = labels if labels is not None else sorted(set(y_true) | set(y_pred))
    rep = pd.DataFrame(classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)).T
    return {"accuracy": round(accuracy_score(y_true, y_pred), 3), "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 3),
            "report": rep.round(3), "confusion": pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)}


def calibration_table(confidence, correct, bins=(0, .5, .6, .7, .8, .9, 1.0)):
    """Accuracy per confidence bin: shows whether high confidence really means 'usually right'."""
    b = pd.cut(np.asarray(confidence), list(bins), include_lowest=True)
    return (pd.DataFrame({"bin": b, "right": np.asarray(correct)}).groupby("bin", observed=True).right
            .agg(["count", "mean"]).rename(columns={"count": "articles", "mean": "accuracy"}).round(3))


def expected_calibration_error(confidence, correct, n_bins=10):
    """ECE: average gap between confidence and accuracy (0 = perfectly calibrated)."""
    conf, corr = np.asarray(confidence, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return round(float(ece), 4)


def review_tradeoff(confidence, correct, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)):
    """For each review threshold: share sent to a person and accuracy on the auto-filed rest."""
    conf, corr = np.asarray(confidence), np.asarray(correct)
    rows = []
    for t in thresholds:
        auto = conf >= t
        rows.append({"threshold": t, "sent_to_review": round(float((~auto).mean()), 3),
                     "auto_accuracy": round(float(corr[auto].mean()), 3) if auto.any() else None})
    return pd.DataFrame(rows)


def intent_accuracy(classifier, labeled_queries):
    """Accuracy of an intent classifier on ``[(query, intent), ...]`` plus the misses."""
    preds = [(q, gold, classifier.classify(q)["intent"]) for q, gold in labeled_queries]
    acc = np.mean([g == p for _, g, p in preds]) if preds else 0.0
    return round(float(acc), 3), [(q, g, p) for q, g, p in preds if g != p]


def timed(fn, *args, repeat=3, **kw):
    """Median wall time (seconds) of ``fn(*args, **kw)``."""
    import time
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args, **kw)
        ts.append(time.perf_counter() - t0)
    return round(float(np.median(ts)), 4)
