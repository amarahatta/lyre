"""One tiny call to each model so you know keys, model IDs and quotas work before building on them."""
import os
import time

from dotenv import load_dotenv

PROMPT = "Reply with the single word: ok"


def check_google(model):
    from google import genai

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    t = time.time()
    r = client.models.generate_content(model=model, contents=PROMPT)
    u = r.usage_metadata
    return f"{r.text.strip()!r}  {time.time() - t:.1f}s  tokens in/out: {u.prompt_token_count}/{u.candidates_token_count}"


def check_judge(cfg):
    from .judge import _call, SAFETY_SCHEMA
    return str(_call('Return passed=true and rationale=ok as JSON.', PROMPT, cfg, SAFETY_SCHEMA))


def run(cfg):
    load_dotenv()
    ok = True
    for label, fn, model in [
        ("small generator", check_google, cfg["models"]["small"]),
        ("large generator", check_google, cfg["models"]["large"]),
        ("judge", lambda model: check_judge(cfg), cfg["models"]["judge"]),
    ]:
        try:
            print(f"[ OK ] {label:<16} {model}\n    {fn(model)}")
        except KeyError as e:
            ok = False
            print(f"[FAIL] {label:<16} {model}\n    missing {e} - add it to your .env file")
        except Exception as e:
            ok = False
            print(f"[FAIL] {label:<16} {model}\n    {type(e).__name__}: {str(e)[:300]}")
    return ok
