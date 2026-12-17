"""Three saved-answer judgments; no generation calls."""
import copy
import json
from dotenv import load_dotenv
from lyre.config import load_config, p
from lyre.evaluate import load_yaml, score_row
from lyre.jsonl import read_jsonl, append_jsonl, keys_in
from lyre.run_record import ensure_run


def run():
    load_dotenv()
    cfg = copy.deepcopy(load_config())
    main = read_jsonl(p(cfg, "raw_dir") / "main.jsonl")
    queries = {r["id"]: r for r in load_yaml(p(cfg, "queries"))}
    tests = {r["id"]: r for r in load_yaml(p(cfg, "safety_tests"))}
    safety = next(r for r in read_jsonl(p(cfg, "raw_dir") / "safety.jsonl")
                  if tests[r["item_id"]]["check"] in ("judge", "both"))
    jobs = [("main", queries, next(r for r in main if r.get("sources"))),
            ("main", queries, next(r for r in main if not r.get("sources"))),
            ("safety", tests, safety)]
    # Freeze just the three smoke inputs so later generation can continue.
    smoke = p(cfg, "results_dir") / "smoke"
    raw = smoke / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name in ("main", "safety"):
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n"
                       for kind, _, row in jobs if kind == name)
        path = raw / f"{name}.jsonl"
        if path.exists() and path.read_text() != text:
            raise ValueError("Smoke inputs changed; preserve the old smoke directory before retesting")
        path.write_text(text)
    cfg["paths"]["raw_dir"] = str(raw)
    cfg["paths"]["judged_dir"] = str(smoke / "judged")
    ensure_run(cfg)
    output = p(cfg, "judged_dir") / "smoke.jsonl"
    for kind, items, row in jobs:
        if row["key"] not in keys_in(output):
            append_jsonl(output, score_row(kind, items[row["item_id"]], row, cfg))
            print(f"Smoke passed: {row['key']}", flush=True)
    print(f"Smoke complete: 3 judgments in {output}", flush=True)


if __name__ == "__main__":
    run()
