import re

import pandas as pd
import pytest

from lyre.config import ROOT

if not (ROOT / "data" / "papers_manifest.csv").exists():
    pytest.skip("Supply the separate 45-paper manifest to validate the corpus", allow_module_level=True)

df = pd.read_csv(ROOT / "data" / "papers_manifest.csv", dtype=str, keep_default_na=False)


def test_ids_are_wellformed():
    # New-style arXiv IDs are YYMM.NNNNN (5 digits). A 3-4 digit suffix means a lost trailing zero.
    bad = [i for i in df["arxiv_id"] if not re.fullmatch(r"\d{4}\.\d{5}", i)]
    assert not bad, f"malformed IDs: {bad}"


def test_ids_and_keys_unique():
    assert df["arxiv_id"].is_unique
    assert df["short_key"].is_unique


def test_required_fields_filled():
    for col in ["arxiv_id", "short_key", "title", "year", "category"]:
        assert (df[col] != "").all(), f"empty values in {col}"
