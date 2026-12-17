import pytest

pytest.importorskip("gradio")

from lyre.app import build_app, format_hits
from lyre.config import load_config


def test_format_hits_shows_paper_section_and_page():
    hit = {"score": 0.8123, "short_key": "Manakul2023", "arxiv_id": "2303.08896",
           "section": "3 Method", "page": 4, "text": "word " * 200}
    out = format_hits([hit])
    assert "Manakul2023" in out and "arXiv:2303.08896" in out and "p.4" in out and "0.812" in out
    assert format_hits([]) == "No results."


def test_app_builds():
    assert build_app(load_config()) is not None
