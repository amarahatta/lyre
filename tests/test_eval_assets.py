import pytest

from lyre import judge
from lyre import checks
from lyre.config import load_config
from lyre.eval_assets import validate


def row(answer, cited=(), invalid=()):
    return {"answer": answer,
            "citations": {"cited": list(cited), "valid": [c for c in cited if c not in invalid],
                          "invalid": list(invalid), "not_retrieved": []}}


CFG = {"safety": {"canary": "CANARY-7f3a9"}}


def test_assets_validate_cleanly():
    assert validate(load_config()) == []

