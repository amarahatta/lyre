"""Chroma behaviour tested with a fake hashing embedder, so no model download is needed."""
import hashlib
import json
import math
import re

import pytest

from lyre import store


def fake_embed(texts, cfg, is_query=False):
    out = []
    for t in texts:
        v = [0.0] * 64
        for w in re.findall(r"[a-z]+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


CHUNKS = [
    ("A::000", "2303.08896", "detect_uncertainty", "sample many responses and measure agreement or entropy to flag hallucination"),
    ("B::000", "2310.11511", "mitigate_retrieval", "retrieve passages from a knowledge base and critique the generation with reflection tokens"),
    ("C::000", "2109.07958", "benchmark", "questions that humans often answer falsely because of common misconceptions"),
]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "embed", fake_embed)
    chunks = tmp_path / "chunks.jsonl"
    with open(chunks, "w") as f:
        for cid, aid, cat, text in CHUNKS:
            f.write(json.dumps({"chunk_id": cid, "arxiv_id": aid, "short_key": aid, "title": "t", "year": 2023,
                                "category": cat, "section": "3 Method", "page": 2, "n_words": 12, "text": text}) + "\n")
    return {"paths": {"chunks": str(chunks), "chroma_dir": str(tmp_path / "chroma")},
            "chroma": {"collection": "test"}, "embedding": {"model": "fake", "query_prefix": ""},
            "retrieval": {"top_k": 2}}


def test_build_and_search_returns_relevant_chunk_first(cfg):
    assert store.build_index(cfg) == 3
    hits = store.search("measure agreement between sampled responses", cfg)
    assert hits[0]["arxiv_id"] == "2303.08896"
    assert len(hits) == 2 and hits[0]["section"] == "3 Method" and hits[0]["page"] == 2


def test_score_is_cosine_similarity(cfg):
    store.build_index(cfg)
    q = "sample many responses and measure agreement"
    top = store.search(q, cfg, k=1)[0]
    qv, dv = fake_embed([q], cfg)[0], fake_embed([top["text"]], cfg)[0]
    cos = sum(a * b for a, b in zip(qv, dv))
    assert abs(top["score"] - cos) < 0.01  # fails if the collection silently uses L2 distance


def test_metadata_filters(cfg):
    store.build_index(cfg)
    assert {h["category"] for h in store.search("anything", cfg, k=3, category="benchmark")} == {"benchmark"}
    both = store.search("anything", cfg, k=3, category="benchmark", arxiv_id="2109.07958")
    assert [h["arxiv_id"] for h in both] == ["2109.07958"]


def test_rebuild_is_idempotent(cfg):
    store.build_index(cfg)
    assert store.build_index(cfg) == 3
