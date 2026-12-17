"""Verify every manifest ID against the arXiv API, then download the PDFs.

Safe to re-run: rows that already have metadata and a PDF hash are skipped.
"""
import csv
import difflib
import hashlib
import re
import time
import xml.etree.ElementTree as ET
from datetime import date

import pandas as pd
import requests

from .config import p

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}
HEADERS = {"User-Agent": "lyre-class-project (student assignment)"}
META_COLS = ["version", "published", "api_title", "title_score", "pdf_sha256", "download_date"]


def _norm(s):
    return re.sub(r"\s+", " ", s or "").strip()


def title_score(a, b):
    clean = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower())
    return difflib.SequenceMatcher(None, clean(a), clean(b)).ratio()


def parse_feed(xml_text):
    """arXiv Atom feed -> {arxiv_id: {version, published, api_title}}."""
    out = {}
    for e in ET.fromstring(xml_text).findall("a:entry", NS):
        m = re.search(r"abs/(\d{4}\.\d{4,5})v(\d+)$", e.findtext("a:id", namespaces=NS) or "")
        if not m:  # arXiv error entries have a different id shape
            continue
        out[m.group(1)] = {
            "version": m.group(2),
            "published": (e.findtext("a:published", namespaces=NS) or "")[:10],
            "api_title": _norm(e.findtext("a:title", namespaces=NS)),
        }
    return out


def fetch_metadata(ids, delay, batch=20):
    meta = {}
    for i in range(0, len(ids), batch):
        part = ids[i : i + batch]
        r = requests.get(API, params={"id_list": ",".join(part), "max_results": len(part)},
                         headers=HEADERS, timeout=60)
        r.raise_for_status()
        meta.update(parse_feed(r.text))
        time.sleep(delay)
    return meta


def fetch_pdf(arxiv_id, version, dest):
    r = requests.get(f"https://arxiv.org/pdf/{arxiv_id}v{version}", headers=HEADERS, timeout=120)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise ValueError("response is not a PDF")
    dest.write_bytes(r.content)
    return hashlib.sha256(r.content).hexdigest()


def _save(df, path):
    df.to_csv(path, index=False, quoting=csv.QUOTE_ALL)


def run(cfg):
    mpath, pdf_dir = p(cfg, "manifest"), p(cfg, "pdf_dir")
    pdf_dir.mkdir(parents=True, exist_ok=True)
    delay, min_score = cfg["download"]["delay_seconds"], cfg["download"]["title_match_min"]

    df = pd.read_csv(mpath, dtype=str, keep_default_na=False)  # str keeps IDs like 2501.03200 intact
    for c in META_COLS:
        if c not in df.columns:
            df[c] = ""

    problems = []
    todo = df.index[df["api_title"] == ""].tolist()
    meta = fetch_metadata([df.at[i, "arxiv_id"] for i in todo], delay) if todo else {}
    for i in todo:
        aid, m = df.at[i, "arxiv_id"], meta.get(df.at[i, "arxiv_id"])
        if not m:
            problems.append(f"{aid}: not found on arXiv")
            continue
        score = title_score(df.at[i, "title"], m["api_title"])
        if score < min_score:
            problems.append(f"{aid}: title mismatch ({score:.2f})\n    manifest: {df.at[i, 'title']}\n    arXiv:    {m['api_title']}")
            continue
        df.at[i, "version"], df.at[i, "published"] = m["version"], m["published"]
        df.at[i, "api_title"], df.at[i, "title_score"] = m["api_title"], f"{score:.2f}"
    _save(df, mpath)

    for i in df.index:
        aid = df.at[i, "arxiv_id"]
        dest = pdf_dir / f"{aid}.pdf"
        if df.at[i, "api_title"] == "":
            continue
        if dest.exists() and df.at[i, "pdf_sha256"] and hashlib.sha256(dest.read_bytes()).hexdigest() == df.at[i, "pdf_sha256"]:
            continue
        time.sleep(delay)
        try:
            df.at[i, "pdf_sha256"] = fetch_pdf(aid, df.at[i, "version"], dest)
        except Exception as e:
            problems.append(f"{aid}: download failed ({e})")
            continue
        df.at[i, "download_date"] = date.today().isoformat()
        _save(df, mpath)  # save after each PDF so an interrupted run resumes
        print(f"downloaded {aid}  {df.at[i, 'short_key']}")

    have = sum((pdf_dir / f"{a}.pdf").exists() for a in df["arxiv_id"])
    print(f"\n{have}/{len(df)} PDFs on disk")
    return problems
