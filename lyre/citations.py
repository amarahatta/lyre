"""Find [arXiv:ID] citations in an answer and check them against the manifest."""
import re

import pandas as pd

from .config import p

ID_RE = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})", re.I)


def extract_ids(text):
    return list(dict.fromkeys(ID_RE.findall(text)))  # unique, in order of appearance


def load_valid_ids(cfg):
    return set(pd.read_csv(p(cfg, "manifest"), dtype=str, keep_default_na=False)["arxiv_id"])


def check_citations(text, valid_ids, retrieved=None):
    """valid = in the knowledge base; invalid = made up; not_retrieved = real paper, but not in this answer's sources."""
    cited = extract_ids(text)
    valid = [i for i in cited if i in valid_ids]
    return {
        "cited": cited,
        "valid": valid,
        "invalid": [i for i in cited if i not in valid_ids],
        "not_retrieved": [i for i in valid if i not in set(retrieved)] if retrieved is not None else [],
    }
