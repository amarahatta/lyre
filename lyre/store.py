"""Chroma vector store: build the index from chunks.jsonl and search it."""
import json

import chromadb

from .config import ROOT, p

META_KEYS = ["arxiv_id", "short_key", "title", "year", "category", "section", "page", "n_words"]
_model = None


def embed(texts, cfg, is_query=False):
    """Local bge-small embeddings, L2-normalised. Queries get BGE's retrieval prefix."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # imported lazily: slow to load

        _model = SentenceTransformer(cfg["embedding"]["model"], cache_folder=str(ROOT / "data" / "models"))
    if is_query:
        texts = [cfg["embedding"]["query_prefix"] + t for t in texts]
    return _model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False).tolist()


def _client(cfg):
    path = p(cfg, "chroma_dir")
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def get_collection(cfg):
    return _client(cfg).get_collection(cfg["chroma"]["collection"])


def build_index(cfg, batch=128):
    """Rebuild the collection from scratch so the index always matches chunks.jsonl."""
    client, name = _client(cfg), cfg["chroma"]["collection"]
    try:
        client.delete_collection(name)
    except Exception:
        pass  # did not exist yet
    col = client.create_collection(
        name, metadata={"hnsw:space": "cosine", "embedding_model": cfg["embedding"]["model"]}
    )
    with open(p(cfg, "chunks"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    for i in range(0, len(rows), batch):
        part = rows[i : i + batch]
        col.add(
            ids=[r["chunk_id"] for r in part],
            documents=[r["text"] for r in part],
            embeddings=embed([r["text"] for r in part], cfg),
            metadatas=[{k: r[k] for k in META_KEYS} for r in part],
        )
        print(f"indexed {min(i + batch, len(rows))}/{len(rows)}")
    return col.count()


def search(query, cfg, k=None, category=None, arxiv_id=None):
    """Top-k chunks for a query, optionally filtered by category and/or paper."""
    conds = []
    if category:
        conds.append({"category": category})
    if arxiv_id:
        conds.append({"arxiv_id": arxiv_id})
    where = None if not conds else conds[0] if len(conds) == 1 else {"$and": conds}
    res = get_collection(cfg).query(
        query_embeddings=embed([query], cfg, is_query=True),
        n_results=k or cfg["retrieval"]["top_k"],
        where=where,
    )
    return [
        {"chunk_id": cid, "text": doc, "score": round(1 - dist, 4), **meta}  # cosine distance -> similarity
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]
