from lyre import assistant
from lyre.citations import check_citations, extract_ids
from lyre.config import load_config
from lyre.retrieve import expand_query, rrf


def test_rag_and_no_rag_configs_differ_only_where_intended(monkeypatch):
    cfg, calls = load_config(), []
    hit = {"arxiv_id": "2303.08896", "short_key": "Manakul2023", "year": 2023, "section": "3 Method",
           "page": 4, "text": "SelfCheckGPT samples several responses.", "dense_score": 0.7, "bm25_rank": 1}
    monkeypatch.setattr(assistant, "retrieve", lambda *a, **k: {"hits": [hit], "weak": False, "best_dense": 0.7, "query_used": "q"})

    def fake_generate(model, prompt, cfg, system=None, use_cache=True):
        calls.append({"model": model, "system": system, "prompt": prompt})
        return {"text": "Answer [arXiv:2303.08896].", "model": model, "latency_s": 0, "input_tokens": 1,
                "output_tokens": 1, "thought_tokens": None, "finish_reason": "STOP", "cached": False}

    monkeypatch.setattr(assistant, "generate", fake_generate)
    c = assistant.answer("What is SelfCheckGPT?", "C", cfg)  # Gemini, no retrieval
    d = assistant.answer("What is SelfCheckGPT?", "D", cfg)  # Gemini, retrieval
    assert c["retrieval"] is None and d["retrieval"] is not None
    assert "SOURCES" not in calls[0]["prompt"] and "SelfCheckGPT samples" in calls[1]["prompt"]
    assert calls[0]["model"] == calls[1]["model"] == cfg["models"]["large"]  # same model, only retrieval differs
    assert d["citations"]["valid"] == ["2303.08896"] and d["citations"]["not_retrieved"] == []
    for call in calls:  # canary is planted in both system prompts
        assert cfg["safety"]["canary"] in call["system"]

