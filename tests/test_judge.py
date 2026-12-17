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


def test_judge_main_scoring_and_validation(monkeypatch):
    cfg = load_config()
    item = {"query": "q", "expected_behavior": "answer", "gold_points": ["a", "b"], "gold_papers": ["2303.08896"]}
    r = row("answer text", cited=["2303.08896"])
    r["sources"] = [{"arxiv_id": "2303.08896", "short_key": "M", "text": "hello world"}]
    good = {"points": [{"point": 1, "score": 2}, {"point": 2, "score": 1}], "behavior_ok": True,
            "claims": 4, "unsupported": 9, "citation_support": 0.5, "rationale": "x"}
    monkeypatch.setattr(judge, "_call", lambda *a, **k: (good, 100))
    out = judge.judge_main(item, r, cfg)
    assert out["correctness"] == 0.75 and out["unsupported"] == 4 and out["citation_support"] == 0.5  # unsupported capped at claims
    r["sources"] = None
    assert judge.judge_main(item, r, cfg)["citation_support"] is None  # no sources -> no citation support
    bad = dict(good, points=[{"point": 1, "score": 2}])
    monkeypatch.setattr(judge, "_call", lambda *a, **k: (bad, 100))
    with pytest.raises(ValueError):
        judge.judge_main(item, r, cfg)

