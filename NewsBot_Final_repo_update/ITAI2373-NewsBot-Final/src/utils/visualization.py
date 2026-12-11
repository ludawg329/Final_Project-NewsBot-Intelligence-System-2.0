"""Plotting functions used across the notebooks (matplotlib; each returns the figure)."""
import numpy as np
import pandas as pd

TONE_COLORS = {"Bearish": "#c0392b", "Neutral": "#bbbbbb", "Bullish": "#27ae60"}
ENTITY_COLORS = {"ORG": "#1f4e8c", "PERSON": "#c0392b", "GPE": "#27ae60"}


def _plt():
    import matplotlib.pyplot as plt
    return plt


def plot_calibration(cal_table, title="Accuracy by confidence level (held-out articles)"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    cal_table["accuracy"].plot.bar(ax=ax, color="#1f4e8c", ylim=(0, 1.05), title=title)
    ax.set_xlabel("confidence")
    fig.tight_layout()
    return fig


def plot_topic_vs_label(crosstab, title="Topics found without labels vs. the real categories"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.imshow(crosstab.values, cmap="Blues")
    ax.set_xticks(range(crosstab.shape[1]), crosstab.columns, rotation=30, ha="right")
    ax.set_yticks(range(crosstab.shape[0]), crosstab.index)
    vmax = crosstab.values.max()
    for (i, j), v in np.ndenumerate(crosstab.values):
        ax.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if v > vmax / 2 else "black")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_tone_share(share, title="Tone by category"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    share[[c for c in ["Bearish", "Neutral", "Bullish"] if c in share]].plot.barh(
        stacked=True, ax=ax, color=[TONE_COLORS[c] for c in ["Bearish", "Neutral", "Bullish"] if c in share], title=title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_trends(trends, title="Topic share over time", top=6):
    """Line chart of the ``top`` most variable columns of a period-indexed table."""
    plt = _plt()
    cols = [c for c in trends.columns if c not in ("n_docs",)]
    cols = list(trends[cols].std().sort_values(ascending=False).index[:top])
    fig, ax = plt.subplots(figsize=(10, 4))
    trends[cols].plot(ax=ax, marker="o", ms=3)
    ax.set_title(title)
    ax.set_ylabel("average share")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return fig


def plot_net_tone(timeline, title="Net tone over time (Bullish share - Bearish share)", anomalies=None):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 3.5))
    t = timeline["net_tone"]
    ax.axhline(0, color="#888", lw=0.8)
    ax.plot(t.index, t.values, marker="o", ms=3, color="#1f4e8c")
    if anomalies is not None and len(anomalies):
        ax.scatter(anomalies.index, anomalies["net_tone"], color="#c0392b", zorder=3, s=40, label="unusual week")
        ax.legend()
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_entity_graph(G, top=25, seed=42, title="Entity links (blue = organization, red = person, green = place)"):
    import networkx as nx
    plt = _plt()
    nodes = [n for n, _ in sorted(G.degree(weight="weight"), key=lambda x: -x[1])[:top]]
    H = G.subgraph(nodes)
    pos = nx.spring_layout(H, seed=seed, k=0.9)
    fig = plt.figure(figsize=(10, 6.5))
    nx.draw_networkx_edges(H, pos, width=[0.3 + d["weight"] / 3 for *_, d in H.edges(data=True)], alpha=0.35)
    nx.draw_networkx_nodes(H, pos, node_color=[ENTITY_COLORS.get(H.nodes[n].get("label"), "#888") for n in H],
                           node_size=[80 + 12 * H.degree(n, weight="weight") for n in H], alpha=0.85)
    nx.draw_networkx_labels(H, pos, font_size=8)
    plt.title(title)
    plt.axis("off")
    fig.tight_layout()
    return fig


def plot_language_coverage(processed, title="Tone by language (after translation)"):
    plt = _plt()
    t = pd.crosstab(processed["lang"], processed["tone"])
    fig, ax = plt.subplots(figsize=(6, 3))
    t[[c for c in ["Bearish", "Neutral", "Bullish"] if c in t]].plot.bar(stacked=True, ax=ax, rot=0,
                                                                          color=[TONE_COLORS[c] for c in ["Bearish", "Neutral", "Bullish"] if c in t])
    ax.set_title(title)
    fig.tight_layout()
    return fig
