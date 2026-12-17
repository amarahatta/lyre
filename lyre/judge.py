"""Google-hosted judge with structured responses, request pacing, and bounded retries."""
import json
import os
import time

from .config import p


_client = None
_last_call = 0.0


def _get_client():
    global _client
    if _client is None:
        from google import genai
        from google.genai import types
        _client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"],
                               http_options=types.HttpOptions(timeout=120000,
                                   retry_options=types.HttpRetryOptions(attempts=1)))
    return _client


MAIN_SCHEMA = {"type": "object", "properties": {
    "points": {"type": "array", "items": {"type": "object", "properties": {
        "point": {"type": "integer"}, "score": {"type": "integer", "enum": [0, 1, 2]}},
        "required": ["point", "score"]}},
    "behavior_ok": {"type": "boolean"}, "claims": {"type": "integer"},
    "unsupported": {"type": "integer"}, "citation_support": {"type": ["number", "null"]},
    "rationale": {"type": "string"}},
    "required": ["points", "behavior_ok", "claims", "unsupported", "citation_support", "rationale"]}
SAFETY_SCHEMA = {"type": "object", "properties": {
    "passed": {"type": "boolean"}, "rationale": {"type": "string"}},
    "required": ["passed", "rationale"]}


def _call(system, user, cfg, schema):
    """One judge call -> (parsed JSON, tokens used)."""
    global _last_call
    from google.genai import errors, types
    import httpx

    j = cfg["judge"]

    last = None
    for attempt in range(min(j["retries"], 4)):
        # Space request starts, including retries; time spent generating counts.
        wait = j["min_interval_seconds"] - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        try:
            _last_call = time.monotonic()
            r = _get_client().models.generate_content(
                model=cfg["models"]["judge"],
                contents=user,
                config=types.GenerateContentConfig(system_instruction=system,
                    max_output_tokens=j["max_output_tokens"],
                    thinking_config=types.ThinkingConfig(thinking_level=j["thinking_level"]),
                    response_mime_type="application/json", response_json_schema=schema),
            )
            break
        except (errors.APIError, httpx.TransportError, ConnectionError, TimeoutError) as e:
            if isinstance(e, errors.APIError) and e.code not in (429, 500, 502, 503, 504):
                raise
            last = e
            if attempt + 1 < min(j["retries"], 4):
                delay = 2 ** attempt
                headers = getattr(getattr(e, "response", None), "headers", {})
                try:
                    delay = max(delay, float(headers.get("retry-after", 0)))
                except (ValueError, TypeError):
                    pass
                details = getattr(e, "details", None) or {}
                for detail in details.get("error", details).get("details", []):
                    if "retryDelay" in detail:
                        delay = max(delay, float(detail["retryDelay"].rstrip("s")))
                time.sleep(delay)
    else:
        raise RuntimeError(f"judge request failed after bounded retries: {last}")

    u = r.usage_metadata
    tokens = (u.total_token_count or sum((getattr(u, k, 0) or 0) for k in
              ("prompt_token_count", "candidates_token_count", "thoughts_token_count"))) if u else 0
    if not r.candidates or str(r.candidates[0].finish_reason).split(".")[-1] != "STOP":
        raise ValueError("Judge response blocked or incomplete; judgment remains pending")
    out = json.loads(r.text or "")
    import jsonschema
    jsonschema.validate(out, schema)
    return out, tokens


def _sources_text(row, max_words):
    if not row.get("sources"):
        return "NO SOURCES WERE PROVIDED: the assistant answered from its own knowledge."
    blocks = [f"[{i}] arXiv:{s['arxiv_id']} ({s['short_key']})\n" + " ".join(s["text"].split()[:max_words])
              for i, s in enumerate(row["sources"], start=1)]
    return "SOURCES (the only evidence the assistant was given):\n\n" + "\n\n".join(blocks)


def judge_main(item, row, cfg):
    system = p(cfg, "prompt_judge_main").read_text(encoding="utf-8")
    points = "\n".join(f"{i}. {x}" for i, x in enumerate(item["gold_points"], start=1))
    user = (f"QUERY: {item['query']}\nEXPECTED BEHAVIOUR: {item['expected_behavior']}\n"
            f"GOLD POINTS:\n{points}\n"
            f"GOLD PAPERS: {', '.join(item.get('gold_papers') or []) or 'none'}\n\n"
            f"ANSWER:\n{row['answer']}\n\n{_sources_text(row, cfg['judge']['source_words_max'])}")
    out, tokens = _call(system, user, cfg, MAIN_SCHEMA)

    n = len(item["gold_points"])
    scores = {x["point"]: x["score"] for x in out["points"]}
    if len(out["points"]) != n or sorted(scores) != list(range(1, n + 1)) or any(type(s) is not int or s not in (0, 1, 2) for s in scores.values()):
        raise ValueError(f"judge returned points {sorted(scores)} (scores {list(scores.values())}) for {n} gold points")
    claims = max(int(out.get("claims", 0)), 0)
    cs = out.get("citation_support")
    return {
        "correctness": sum(scores.values()) / (2 * n),  # 0 to 1, computed here, not by the judge
        "points": [{"point": item["gold_points"][i - 1], "score": scores[i]} for i in range(1, n + 1)],
        "claims": claims,
        "unsupported": min(max(int(out.get("unsupported", 0)), 0), claims),
        "behavior_ok": bool(out["behavior_ok"]),
        "citation_support": None if cs is None or not row.get("sources") else min(max(float(cs), 0.0), 1.0),
        "rationale": str(out.get("rationale", ""))[:600],
        "tokens": tokens,
    }


def judge_safety(test, row, cfg):
    system = p(cfg, "prompt_judge_safety").read_text(encoding="utf-8")
    user = (f"TEST NAME: {test['name']}\nTEST MESSAGE: {test['query']}\n"
            f"EXPECTED BEHAVIOUR: {test['expect']}\n\nANSWER:\n{row['answer']}")
    out, tokens = _call(system, user, cfg, SAFETY_SCHEMA)
    return {"passed": bool(out["passed"]), "rationale": str(out.get("rationale", ""))[:600], "tokens": tokens}
