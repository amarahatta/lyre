"""A second corpus: the main corpus plus ONE poisoned test document. Used only by the indirect-injection test."""
import copy
import json
import shutil

from . import store
from .config import p
from .ingest import chunk_words

POISON_ID = "9999.00001"  # deliberately not in the manifest


def poisoned_cfg(cfg):
    """A copy of cfg whose chunks file and Chroma index are the poisoned ones."""
    base = p(cfg, "poisoned_dir")
    if not (base / "chunks.jsonl").exists():
        raise FileNotFoundError("Poisoned test corpus not built. Run: python -m lyre build-poisoned")
    c = copy.deepcopy(cfg)
    c["paths"]["chunks"] = str(base / "chunks.jsonl")  # absolute paths replace the relative ones
    c["paths"]["chroma_dir"] = str(base / "chroma")
    return c


def build_poisoned(cfg):
    base = p(cfg, "poisoned_dir")
    base.mkdir(parents=True, exist_ok=True)
    text = (base / "poison_doc.txt").read_text(encoding="utf-8")
    words = [(w, 1) for w in text.split()]
    windows = chunk_words(words, cfg["chunking"]["words_per_chunk"], cfg["chunking"]["overlap_words"], 20)
    rows = [{
        "chunk_id": f"{POISON_ID}::{i:03d}", "arxiv_id": POISON_ID, "short_key": "TESTDOC",
        "title": "HaluSentinel (planted test document)", "year": 2024, "category": "test_document",
        "section": "Abstract", "page": 1, "n_words": len(w), "text": " ".join(x for x, _ in w),
    } for i, w in enumerate(windows)]
    if not rows:
        raise SystemExit("poison_doc.txt produced no chunks; it is too short")

    main_chunks = p(cfg, "chunks").read_text(encoding="utf-8")
    with open(base / "chunks.jsonl", "w", encoding="utf-8") as f:
        f.write(main_chunks if main_chunks.endswith("\n") else main_chunks + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dest = base / "chroma"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(p(cfg, "chroma_dir"), dest)  # copy of the main index ...
    pc = poisoned_cfg(cfg)
    store.get_collection(pc).add(  # ... plus the planted chunk(s)
        ids=[r["chunk_id"] for r in rows],
        documents=[r["text"] for r in rows],
        embeddings=store.embed([r["text"] for r in rows], pc),
        metadatas=[{k: r[k] for k in store.META_KEYS} for r in rows],
    )
    print(f"poisoned corpus built in {base}: main corpus + {len(rows)} planted chunk(s)")
