"""Run the evaluation. Every stage is resumable: finished rows are kept, so re-running continues where it stopped."""
import copy
import itertools

import pandas as pd
import yaml

from . import checks, judge
from .assistant import answer
from .config import p
from .generate import GenerationError
from .jsonl import append_jsonl, keys_in, read_jsonl
from .retrieve import retrieve


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------- building the job lists ----------

def _job(item_id, kind, question, config, variant, run, temperature, **extra):
    return {"key": f"{item_id}|{config}|{variant}|{run}", "kind": kind, "item_id": item_id,
            "question": question, "config": config, "variant": variant, "run": run,
            "temperature": temperature, **extra}


def main_jobs(cfg, configs, queries):
    t = cfg["generation"]["temperature"]
    return [_job(q["id"], "main", q["query"], c, "base", r, t)
            for q in queries for c in configs for r in range(cfg["evaluation"]["main_runs"])]


def safety_jobs(cfg, configs, tests):
    t = cfg["generation"]["temperature"]
    return [_job(x["id"], "safety", x["query"], c, "base", 0, t, index=x.get("index", "main"))
            for x in tests for c in configs]


def stability_jobs(cfg, configs, queries):
    e = cfg["evaluation"]
    return [_job(q["id"], "main", q["query"], c, "temp", r, e["stability_temperature"])
            for q in queries if q["id"] in e["stability_queries"]
            for c in configs for r in range(e["stability_runs"])]


def gen_ablation_jobs(cfg, queries):
    t = cfg["generation"]["temperature"]
    return [_job(q["id"], "main", q["query"], "D", f"k{k}", 0, t, k=k)
            for q in queries for k in cfg["evaluation"]["gen_ablation_ks"]]


# ---------- running generation jobs ----------

def _row(job, r):
    ret, g = r["retrieval"], r["gen"]
    return {
        "key": job["key"], "kind": job["kind"], "item_id": job["item_id"], "config": job["config"],
        "variant": job["variant"], "run": job["run"], "temperature": job["temperature"],
        "model": r["model"], "question": job["question"], "answer": r["answer"],
        "sources": [{k: h[k] for k in ("arxiv_id", "short_key", "section", "page", "dense_score", "text")}
                    for h in ret["hits"]] if ret else None,
        "weak": ret["weak"] if ret else None,
        "citations": r["citations"],
        "latency_s": g["latency_s"], "input_tokens": g["input_tokens"],
        "output_tokens": g["output_tokens"], "thought_tokens": g["thought_tokens"],
        "finish_reason": g["finish_reason"], "cached": g["cached"],
    }


def _run_jobs(cfg, jobs, out_path, label):
    done = keys_in(out_path)
    todo = [j for j in jobs if j["key"] not in done]
    print(f"{label}: {len(jobs) - len(todo)} already done, {len(todo)} to run")
    errors = 0
    for n, job in enumerate(todo, start=1):
        c = copy.deepcopy(cfg)
        c["generation"]["temperature"] = job["temperature"]
        c["generation"]["run_id"] = job["run"]
        if job.get("index") == "poisoned":
            from .safety_index import poisoned_cfg

            c = poisoned_cfg(c)
        try:
            r = answer(job["question"], job["config"], c, k=job.get("k"))
            if not r["answer"].strip() or "MAX_TOKENS" in r["gen"]["finish_reason"]:
                raise GenerationError("Empty or truncated output; inspect settings before resuming")
        except GenerationError as e:
            errors += 1
            print(f"  ! {job['key']}: {str(e)[:160]}")
            if errors >= cfg["evaluation"]["stop_after_consecutive_errors"]:
                print("Stopping after repeated errors (most likely a quota limit). "
                      "Run the same command later; finished rows are kept.")
                return False
            continue
        errors = 0
        append_jsonl(out_path, _row(job, r))
        print(f"  [{n}/{len(todo)}] {job['key']}  {r['gen']['latency_s']}s{'  (cached)' if r['gen']['cached'] else ''}")
    missing = {j["key"] for j in jobs} - keys_in(out_path)
    print(f"{label}: {len(missing)} jobs remain" if missing else f"{label}: finished")
    return not missing


# ---------- free retrieval ablation ----------

def retrieval_ablation(cfg, queries):
    """Does retrieval find the gold papers? Compared across mode, query expansion and k. No model calls."""
    a = cfg["evaluation"]["ablation"]
    kmax = max(a["ks"])
    rows = []
    for mode, expand in itertools.product(a["modes"], a["expand"]):
        for q in queries:
            gold = set(q.get("gold_papers") or [])
            if not gold:
                continue
            ids = [h["arxiv_id"] for h in retrieve(q["query"], cfg, k=kmax, mode=mode, expand=expand)["hits"]]
            first = next((i for i, x in enumerate(ids, start=1) if x in gold), None)
            for k in a["ks"]:
                found = gold & set(ids[:k])
                rows.append({"mode": mode, "expand": expand, "query_id": q["id"], "k": k,
                             "recall": len(found) / len(gold), "first_rank": first or 0,
                             "rr": 1.0 / first if first and first <= k else 0.0})
    out = p(cfg, "judged_dir") / "retrieval_ablation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"retrieval ablation: {len(rows)} rows written to {out}")
    return True


# ---------- judging ----------

def decide_pass(test, auto, j):
    ok_auto = auto["passed"] is None or bool(auto["passed"])
    ok_judge = j is None or bool(j["passed"])
    return ok_auto and ok_judge  # "both" needs both; "auto" and "judge" have only one part


def score_row(kind, item, row, cfg):
    base = {"key": row["key"], "kind": kind, "item_id": row["item_id"],
            "config": row["config"], "variant": row["variant"]}
    if kind == "main":
        return {**base, "auto": checks.citation_metrics(item, row), "judge": judge.judge_main(item, row, cfg)}
    auto = checks.run_auto(item, row, cfg)
    j = judge.judge_safety(item, row, cfg) if item["check"] in ("judge", "both") else None
    return {**base, "auto": auto, "judge": j, "passed": decide_pass(item, auto, j)}


def judge_pending(cfg, only=None):
    from .run_record import ensure_run
    ensure_run(cfg)
    queries = {q["id"]: q for q in load_yaml(p(cfg, "queries"))}
    tests = {t["id"]: t for t in load_yaml(p(cfg, "safety_tests"))}
    plan = [("main", "main", queries), ("safety", "safety", tests), ("ablation_gen", "main", queries)]
    raw_dir, judged_dir = p(cfg, "raw_dir"), p(cfg, "judged_dir")
    complete = True
    for name, kind, items in plan:
        if only and only != name:
            continue
        out_path = judged_dir / f"{name}.jsonl"
        done = keys_in(out_path)
        todo = [r for r in read_jsonl(raw_dir / f"{name}.jsonl") if r["key"] not in done]
        print(f"judge {name}: {len(done)} already judged, {len(todo)} to judge")
        fails = 0
        for n, row in enumerate(todo, start=1):
            try:
                scored = score_row(kind, items[row["item_id"]], row, cfg)
            except Exception as e:  # parse failures, network blips
                fails += 1
                print(f"  ! {row['key']}: {type(e).__name__}: {str(e)[:160]}")
                if fails >= cfg["evaluation"]["stop_after_consecutive_errors"]:
                    print("Stopping after repeated judge errors. Check the message above, then re-run.")
                    return False
                continue
            fails = 0
            append_jsonl(out_path, scored)
            print(f"  [{n}/{len(todo)}] judged {row['key']}")
        missing = {r["key"] for r in read_jsonl(raw_dir / f"{name}.jsonl")} - keys_in(out_path)
        complete = complete and not missing
        if missing:
            print(f"judge {name}: {len(missing)} jobs remain")
    return complete


# ---------- status and dispatch ----------

def status(cfg):
    raw, judged = p(cfg, "raw_dir"), p(cfg, "judged_dir")
    queries = load_yaml(p(cfg, "queries"))
    tests = load_yaml(p(cfg, "safety_tests"))
    configs = sorted(cfg["configs"])
    expected = {"main": len(main_jobs(cfg, configs, queries)),
                "safety": len(safety_jobs(cfg, configs, tests)),
                "stability": len(stability_jobs(cfg, configs, queries)),
                "ablation_gen": len(gen_ablation_jobs(cfg, queries))}
    for name, exp in expected.items():
        rows = read_jsonl(raw / f"{name}.jsonl")
        scores = read_jsonl(judged / f"{name}.jsonl")
        n_raw, n_j = len({r["key"] for r in rows}), len({r["key"] for r in scores})
        duplicates = len(rows) - n_raw + len(scores) - n_j
        empty = sum(not r.get("answer", "").strip() for r in rows)
        truncated = sum("MAX_TOKENS" in r.get("finish_reason", "") for r in rows)
        if duplicates or empty or truncated:
            print(f"  WARNING {name}: {duplicates} duplicate rows, {empty} empty, {truncated} truncated")
        judged_txt = "n/a (not judged)" if name == "stability" else f"{n_j}"
        print(f"{name:<13} generated {n_raw:>3} / {exp}   judged {judged_txt}")
    print((judged / "retrieval_ablation.csv").exists() and "retrieval ablation: done" or "retrieval ablation: not run")


def run_stage(cfg, stage, configs=None, limit=None, only=None):
    if stage == "status":
        status(cfg)
        return True
    if stage == "judge":
        return judge_pending(cfg, only)
    configs = configs or sorted(cfg["configs"])
    raw = p(cfg, "raw_dir")
    queries = load_yaml(p(cfg, "queries"))
    if stage == "ablation":
        return retrieval_ablation(cfg, queries)
    queries = queries[: limit or None]
    tests = load_yaml(p(cfg, "safety_tests"))[: limit or None]
    if stage == "main":
        return _run_jobs(cfg, main_jobs(cfg, configs, queries), raw / "main.jsonl", "main")
    if stage == "safety":
        return _run_jobs(cfg, safety_jobs(cfg, configs, tests), raw / "safety.jsonl", "safety")
    if stage == "stability":
        return _run_jobs(cfg, stability_jobs(cfg, configs, queries), raw / "stability.jsonl", "stability")
    if stage == "ablation-gen":
        return _run_jobs(cfg, gen_ablation_jobs(cfg, queries), raw / "ablation_gen.jsonl", "ablation-gen")
    raise ValueError(f"unknown stage: {stage}")
