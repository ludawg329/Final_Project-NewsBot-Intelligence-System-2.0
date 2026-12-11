"""Named entities, typed relationships and the entity knowledge graph (Module A).

* Entities: spaCy (ORG, PERSON, GPE, MONEY, PERCENT, DATE) plus the midterm's custom rules for
  ``$TICKER`` and percentages. A capitalized-phrase regex is the fallback when spaCy is missing.
* Name normalization: "U.S.", "U.S", "United States" -> one node, so links are not split.
* Relationships: (1) co-occurrence links weighted by how many articles mention both entities;
  (2) typed links from sentence structure and patterns, e.g. ``ORG -acquire-> ORG``.
* Knowledge graph queries: strongest links, hubs, and how two entities are connected.
"""
import re
from collections import Counter

from .._compat import load_spacy

ALIASES = {"u.s.": "United States", "u.s": "United States", "us": "United States", "usa": "United States",
           "united states": "United States", "the united states": "United States", "u.k.": "Britain",
           "uk": "Britain", "united kingdom": "Britain", "britain": "Britain", "fed": "Federal Reserve",
           "the federal reserve": "Federal Reserve", "federal reserve board": "Federal Reserve",
           "ec": "European Community", "the european community": "European Community",
           "opec": "OPEC", "west germany": "West Germany", "the bank of japan": "Bank of Japan"}
JUNK = {"reuters", "reuter", "cts", "mln", "dlrs", "shr", "net", "qtr", "vs", "inc", "corp", "avg", "shrs", "revs",
        "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
        "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "today", "earlier"}
RELATION_VERBS = {
    "acquire": ["acquire", "buy", "purchase", "take over", "takeover"], "merge": ["merge"],
    "sell": ["sell", "divest"], "sue": ["sue"], "invest": ["invest", "stake"],
    "raise": ["raise", "hike", "increase"], "cut": ["cut", "lower", "reduce"], "agree": ["agree", "sign"],
}
TICKER_RE = re.compile(r"\$[A-Z]{1,5}\b|<([A-Z]{1,5})>")
PCT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?\s?(?:%|pct\b)")
_CAPS = re.compile(r"\b(?:[A-Z][a-zA-Z&.\-]+(?:\s+(?:of|and|&)?\s*[A-Z][a-zA-Z&.\-]+){0,4})")
_ORG_HINT = re.compile(r"\b(Inc|Corp|Co|Ltd|Bank|Group|Company|Reserve|Ministry|Exchange|OPEC|Commission|PLC|AG|SA)\b\.?")
_PLACES = {"Japan", "Tokyo", "Washington", "London", "Canada", "Britain", "France", "West Germany", "Germany", "China", "Brazil",
           "Mexico", "Saudi Arabia", "Kuwait", "Iran", "Iraq", "United States", "New York", "Australia", "Taiwan", "Korea"}


def normalize_entity(name):
    """Canonical form of an entity name (aliases, whitespace, trailing punctuation)."""
    n = re.sub(r"\s+", " ", str(name)).strip(" .,'\"<>")
    return ALIASES.get(n.lower(), n)


class EntityRelationshipMapper:
    """Extract entities and relationships and build a knowledge graph over many articles.

    Example:
        >>> em = EntityRelationshipMapper()
        >>> em.extract_entities("Chevron agreed to buy Gulf for $13 billion.")
        [{'text': 'Chevron', 'label': 'ORG'}, ...]
        >>> G = em.build_knowledge_graph(texts)
        >>> em.find_entity_connections(G, 'Japan', 'OPEC')
    """

    GRAPH_LABELS = {"ORG", "PERSON", "GPE"}

    def __init__(self, nlp=None, use_spacy=True):
        self.nlp = nlp if nlp is not None else (load_spacy() if use_spacy else None)
        self.backend = "spacy" if self.nlp is not None else "regex-fallback"

    # --- entities --------------------------------------------------------------------------
    def _regex_entities(self, text):
        ents = []
        for m in _CAPS.finditer(text):
            span = m.group(0).strip()
            first = span.split()[0]
            if len(span) < 3 or first.lower() in {"the", "a", "an", "in", "on", "it", "he", "she", "they", "but", "and"} and len(span.split()) == 1:
                continue
            if m.start() == 0 or text[max(0, m.start() - 2):m.start()].strip() in {".", "!", "?"}:
                if len(span.split()) == 1 and not _ORG_HINT.search(span) and span not in _PLACES:
                    continue  # a capitalized sentence start, probably not a name
            label = "GPE" if normalize_entity(span) in _PLACES else "ORG" if _ORG_HINT.search(span) or span.isupper() else "ORG"
            ents.append({"text": span, "label": label, "start": m.start(), "end": m.end()})
        return ents

    def extract_entities(self, article_text, labels=None, with_spans=False):
        """Entities in one text: spaCy (or regex fallback) plus TICKER and PERCENT rules.

        Returns de-duplicated dicts with normalized ``text`` and ``label``.
        """
        text = re.sub(r"https?://\S+", "", str(article_text or "")).replace("&amp;", "&")
        if not text.strip():
            return []
        if self.nlp is not None:
            ents = [{"text": e.text, "label": e.label_, "start": e.start_char, "end": e.end_char} for e in self.nlp(text[:100000]).ents]
        else:
            ents = self._regex_entities(text)
        ents += [{"text": m.group(1) or m.group(0), "label": "TICKER", "start": m.start(), "end": m.end()} for m in TICKER_RE.finditer(text)]
        if not any(e["label"] == "PERCENT" for e in ents):
            ents += [{"text": m.group(), "label": "PERCENT", "start": m.start(), "end": m.end()} for m in PCT_RE.finditer(text)]
        seen, out = set(), []
        for e in ents:
            name = normalize_entity(e["text"])
            if name.lower() in JUNK or len(name) < 2 or (labels and e["label"] not in labels):
                continue
            key = (name, e["label"])
            if key in seen:
                continue
            seen.add(key)
            out.append({"text": name, "label": e["label"], **({"start": e["start"], "end": e["end"]} if with_spans else {})})
        return out

    entities = extract_entities

    # --- typed relationships ---------------------------------------------------------------
    def extract_relationships(self, article_text):
        """Typed (subject, relation, object) triples between named entities in one text.

        Uses the dependency parse when spaCy is available (subject and object of a relation verb),
        and verb patterns between two entity mentions otherwise.
        """
        text = str(article_text or "")
        triples = set()
        if self.nlp is not None:
            doc = self.nlp(text[:20000])
            ent_of = {}
            for e in doc.ents:
                if e.label_ in self.GRAPH_LABELS:
                    for t in e:
                        ent_of[t.i] = normalize_entity(e.text)
            for tok in doc:
                if tok.pos_ != "VERB":
                    continue
                rel = next((r for r, vs in RELATION_VERBS.items() if tok.lemma_.lower() in vs), None)
                if rel is None:
                    continue
                subj = [ent_of[w.i] for w in tok.subtree if w.dep_ in ("nsubj", "nsubjpass") and w.i in ent_of]
                if not subj:
                    subj = [ent_of[w.i] for c in tok.children if c.dep_ in ("nsubj", "nsubjpass") for w in c.subtree if w.i in ent_of]
                objs = [ent_of[w.i] for c in tok.children if c.dep_ in ("dobj", "pobj", "prep", "xcomp", "attr") for w in c.subtree if w.i in ent_of]
                for s in subj[:1]:
                    for o in objs[:2]:
                        if s != o:
                            triples.add((s, rel, o))
        else:
            for sent in re.split(r"(?<=[.!?])\s+", text):
                ents = [e for e in self._regex_entities(sent)]
                for a in range(len(ents) - 1):
                    between = sent[ents[a]["end"]:ents[a + 1]["start"]].lower()
                    rel = next((r for r, vs in RELATION_VERBS.items() if any(re.search(rf"\b{v}\w*", between) for v in vs)), None)
                    if rel and len(between) < 60:
                        s, o = normalize_entity(ents[a]["text"]), normalize_entity(ents[a + 1]["text"])
                        if s != o:
                            triples.add((s, rel, o))
        return sorted(triples)

    # --- graph ------------------------------------------------------------------------------
    def build_knowledge_graph(self, articles, typed=True):
        """Co-occurrence graph (edge ``weight`` = articles mentioning both), plus typed relations.

        Node attribute ``label`` is the entity type and ``mentions`` the number of articles.
        Edge attribute ``relations`` counts typed links such as ``{'acquire': 2}``.
        """
        import networkx as nx
        G = nx.Graph()
        self.per_doc = []
        for text in articles:
            ents = sorted({(e["text"], e["label"]) for e in self.extract_entities(text, labels=self.GRAPH_LABELS)})
            self.per_doc.append(ents)
            for name, lab in ents:
                if G.has_node(name):
                    G.nodes[name]["mentions"] += 1
                else:
                    G.add_node(name, label=lab, mentions=1)
            names = sorted({n for n, _ in ents})
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    u, v = names[i], names[j]
                    if G.has_edge(u, v):
                        G[u][v]["weight"] += 1
                    else:
                        G.add_edge(u, v, weight=1, relations=Counter())
            if typed:
                for s, rel, o in self.extract_relationships(text):
                    if not G.has_edge(s, o):
                        for n in (s, o):
                            if not G.has_node(n):
                                G.add_node(n, label="ORG", mentions=1)
                        G.add_edge(s, o, weight=1, relations=Counter())
                    G[s][o]["relations"][rel] += 1
        return G

    build_graph = build_knowledge_graph

    @staticmethod
    def strongest_links(G, n=10):
        return [(u, v, d["weight"], dict(d.get("relations", {}))) for u, v, d in sorted(G.edges(data=True), key=lambda e: -e[2]["weight"])[:n]]

    @staticmethod
    def hubs(G, n=10):
        """Most connected entities by weighted degree."""
        return sorted(G.degree(weight="weight"), key=lambda x: -x[1])[:n]

    @staticmethod
    def find_entity_connections(G, entity1, entity2, max_hops=3):
        """How two entities are connected: direct link strength or the shortest path between them."""
        import networkx as nx
        a, b = normalize_entity(entity1), normalize_entity(entity2)
        for n in (a, b):
            if n not in G:
                return {"connected": False, "reason": f"'{n}' is not in the graph"}
        if G.has_edge(a, b):
            d = G[a][b]
            return {"connected": True, "path": [a, b], "articles_together": d["weight"], "relations": dict(d.get("relations", {}))}
        try:
            # strong links are "short": use 1/weight as distance
            path = nx.shortest_path(G, a, b, weight=lambda u, v, d: 1.0 / d["weight"])
        except nx.NetworkXNoPath:
            return {"connected": False, "reason": "no path"}
        if len(path) - 1 > max_hops:
            return {"connected": False, "reason": f"more than {max_hops} hops apart", "path": path}
        return {"connected": True, "path": path, "hops": len(path) - 1}


# Short name used in the notebook
EntityMapper = EntityRelationshipMapper
