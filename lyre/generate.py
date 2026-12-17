"""Google AI Studio client (Gemma and Gemini) with an on-disk cache, throttling and retries."""
import hashlib
import json
import os
import time

from .config import p


class GenerationError(Exception):
    pass


_client, _last_call = None, 0.0


def thinking_level(model, g):
    return g.get("thinking_levels", {}).get(model)


def _cache_key(model, system, prompt, g):
    extra = [g["run_id"]] if g.get("run_id") else []
    blob = json.dumps([model, system, prompt, g["temperature"], g["max_output_tokens"], g["use_system_instruction"], thinking_level(model, g)] + extra)
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


def generate(model, prompt, cfg, system=None, use_cache=True):
    """-> {text, model, latency_s, input_tokens, output_tokens, thought_tokens, finish_reason, cached}.

    The cache key covers everything that changes the output (model, both prompts, settings),
    so a changed prompt or different retrieved chunks automatically get a fresh call.
    """
    global _client, _last_call
    g = cfg["generation"]
    path = p(cfg, "cache_dir") / f"{_cache_key(model, system, prompt, g)}.json"
    if use_cache and path.exists():
        return {**json.loads(path.read_text(encoding="utf-8"))["response"], "cached": True}

    from google import genai
    from google.genai import types

    if _client is None:
        if "GOOGLE_API_KEY" not in os.environ:
            raise GenerationError("GOOGLE_API_KEY is not set - add it to your .env file")
        _client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

    inline = bool(system) and not g["use_system_instruction"]
    contents = f"{system}\n\n---\n\n{prompt}" if inline else prompt
    conf = types.GenerateContentConfig(
        temperature=g["temperature"],
        max_output_tokens=g["max_output_tokens"],
        system_instruction=system if (system and g["use_system_instruction"]) else None,
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level(model, g))
        if thinking_level(model, g) else None,
    )

    last = None
    for attempt in range(g["retries"]):
        wait = g["min_interval_seconds"] - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call, t0 = time.time(), time.time()
        try:
            r = _client.models.generate_content(model=model, contents=contents, config=conf)
            break
        except Exception as e:
            last, code = e, getattr(e, "code", None)
            if code not in (None, 429, 500, 502, 503, 504):  # bad key, bad model ID, blocked request...
                raise GenerationError(f"{model}: {e}") from e
            print(f"  retry {attempt + 1}/{g['retries']} ({type(e).__name__} {code}); waiting {5 * 2 ** attempt}s")
            time.sleep(5 * 2**attempt)
    else:
        raise GenerationError(f"{model}: gave up after {g['retries']} tries: {last}") from last

    u = r.usage_metadata
    out = {
        "text": r.text or "",
        "model": model,
        "latency_s": round(time.time() - t0, 2),
        "input_tokens": getattr(u, "prompt_token_count", None),
        "output_tokens": getattr(u, "candidates_token_count", None),
        "thought_tokens": getattr(u, "thoughts_token_count", None),
        "finish_reason": str(r.candidates[0].finish_reason) if r.candidates else "NO_CANDIDATE",
        "cached": False,
    }
    if out["text"] and "MAX_TOKENS" not in out["finish_reason"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"request": {"model": model, "system": system, "prompt": prompt},
                                    "response": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    return out
