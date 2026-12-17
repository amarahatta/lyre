"""Hybrid retrieval: Chroma (dense) + BM25 (keywords), merged with reciprocal rank fusion."""
import json
import re

from rank_bm25 import BM25Okapi

from . import store
from .config import p

_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "are", "was", "were", "be",
         "by", "with", "as", "at", "that", "this", "it", "from", "how", "what", "which", "do", "does"}
_cache = {}  # chunks-file path -> (rows by id, list of ids, BM25 index): one entry per corpus


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


def _load(cfg):
    path = str(p(cfg, "chunks"))
    if path not in _cache:
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        _cache[path] = ({r["chunk_id"]: r for r in rows}, [r["chunk_id"] for r in rows],
                        BM25Okapi([tokenize(r["text"]) for r in rows]))
    return _cache[path]


def expand_query(query, cfg):
    """Append synonyms when a trigger pattern appears (papers say 'factual inconsistency', 'confabulation', ...)."""
    extra = [e["add"] for e in cfg["retrieval"].get("expansions", []) if re.search(e["trigger"], query, re.I)]
    return query + (" " + " ".join(extra) if extra else "")


def rrf(rankings, k=60):
    """Reciprocal rank fusion: [[ids best-first], ...] -> [(id, score)] best-first."""
    scores = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def retrieve(query, cfg, k=None, mode=None, expand=None):
    r = cfg["retrieval"]
    k, mode = k or r["top_k"], mode or r["mode"]
    q = expand_query(query, cfg) if (r["expand_queries"] if expand is None else expand) else query
    rows, ids, bm25 = _load(cfg)
    n = r["candidates"]

    dense = store.search(q, cfg, k=n) if mode in ("hybrid", "dense") else []
    dense_score = {h["chunk_id"]: h["score"] for h in dense}

    bm25_ids = []
    if mode in ("hybrid", "bm25"):
        scores = bm25.get_scores(tokenize(q))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:n]
        bm25_ids = [ids[i] for i in top if scores[i] > 0]

    if mode == "hybrid":
        order = [cid for cid, _ in rrf([[h["chunk_id"] for h in dense], bm25_ids], r["rrf_k"])]
    elif mode == "dense":
        order = [h["chunk_id"] for h in dense]
    else:
        order = bm25_ids

    hits = []
    for cid in order[:k]:
        row = dict(rows[cid])
        row["dense_score"] = dense_score.get(cid)
        row["bm25_rank"] = bm25_ids.index(cid) + 1 if cid in bm25_ids else None
        hits.append(row)

    best = max(dense_score.values(), default=None)
    return {
        "hits": hits,
        "query_used": q,
        "best_dense": best,
        "weak": best is not None and best < r["weak_threshold"],  # cannot judge when mode == "bm25"
    }
