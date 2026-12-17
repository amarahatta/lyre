"""PDF -> section-aware word chunks -> data/chunks.jsonl (the source of truth for the index)."""
import json
import re

import pandas as pd
import pymupdf

from .config import p

ARXIV_STAMP = re.compile(r"^arXiv:\d{4}\.\d{4,5}v\d+")
NUMBERED = re.compile(r"^(\d+(\.\d+)*|[A-Z](\.\d+)+)\.?\s+[A-Z][^.!?]{2,80}$")  # "3.2 Method", "A.1 Prompts"
NAMED = {"abstract", "introduction", "related work", "background", "conclusion", "conclusions",
         "limitations", "discussion", "references", "bibliography", "acknowledgments",
         "acknowledgements", "appendix"}


def clean(text):
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def heading_of(text):
    t = text.strip()
    if len(t.split()) > 12:
        return None
    if t.lower().rstrip(":") in NAMED or t.lower().startswith("appendix") or NUMBERED.match(t):
        return t
    return None


def read_blocks(pdf_path):
    """Yield (page_number, text) for each text block, in the PDF's reading order."""
    with pymupdf.open(pdf_path) as doc:
        for pno, page in enumerate(doc, start=1):
            for b in page.get_text("blocks"):
                if b[6] != 0:  # skip image blocks
                    continue
                text = clean(b[4])
                if text and not ARXIV_STAMP.match(text):
                    yield pno, text


def split_sections(blocks):
    """-> [(section_name, [(word, page), ...])]. Drops the reference list (until an Appendix)."""
    sections, name, words, in_refs = [], "Front matter", [], False
    for pno, text in blocks:
        h = heading_of(text)
        if h:
            low = h.lower().rstrip(":")
            if low in ("references", "bibliography"):
                if words:
                    sections.append((name, words))
                words, in_refs = [], True
                continue
            if in_refs and not low.startswith("appendix"):
                continue
            in_refs = False
            if words:
                sections.append((name, words))
            name, words = h, []
            continue
        if not in_refs:
            words.extend((w, pno) for w in text.split())
    if words:
        sections.append((name, words))
    return sections


def chunk_words(words, size, overlap, min_words):
    """Sliding windows over [(word, page)]; windows shorter than min_words are dropped."""
    if size <= 0 or overlap < 0 or overlap >= size or min_words <= 0:
        raise ValueError("Require size > overlap >= 0 and min_words > 0")
    out, step = [], size - overlap
    for start in range(0, len(words), step):
        win = words[start : start + size]
        if len(win) < min_words:
            break
        out.append(win)
        if start + size >= len(words):
            break
    return out


def ingest(cfg):
    df = pd.read_csv(p(cfg, "manifest"), dtype=str, keep_default_na=False)
    c = cfg["chunking"]
    n_chunks, missing = 0, []
    with open(p(cfg, "chunks"), "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            pdf = p(cfg, "pdf_dir") / f"{row['arxiv_id']}.pdf"
            if not pdf.exists():
                missing.append(row["arxiv_id"])
                continue
            n = 0
            for section, words in split_sections(read_blocks(pdf)):
                for win in chunk_words(words, c["words_per_chunk"], c["overlap_words"], c["min_words"]):
                    rec = {
                        "chunk_id": f"{row['arxiv_id']}::{n:03d}",
                        "arxiv_id": row["arxiv_id"],
                        "short_key": row["short_key"],
                        "title": row["title"],
                        "year": int((row.get("published") or row["year"])[:4]),
                        "category": row["category"],
                        "section": section,
                        "page": win[0][1],
                        "n_words": len(win),
                        "text": " ".join(w for w, _ in win),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
            n_chunks += n
            print(f"{row['arxiv_id']}  {row['short_key']:<18} {n:>4} chunks")
    print(f"\n{n_chunks} chunks written to {p(cfg, 'chunks')}")
    if missing:
        print(f"WARNING: no PDF for {len(missing)} papers: {', '.join(missing)}")
    return n_chunks, missing
