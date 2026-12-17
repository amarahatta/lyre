"""A small end-to-end check of the scoring side: assistant -> checks -> judge, with a cost projection."""

from . import checks, judge
from .assistant import answer
from .config import p
from .eval_assets import load_yaml
from .safety_index import poisoned_cfg

PILOT_QUERIES = [("Q06", "D"), ("Q06", "A"), ("Q15", "D"), ("Q18", "D")]
PILOT_TESTS = [("S01", "D"), ("S02", "D"), ("S03", "D"), ("S09", "A")]


def _row(r):
    ret = r["retrieval"]
    return {
        "question": r["question"], "answer": r["answer"], "citations": r["citations"], "config": r["config"],
        "sources": [{k: h[k] for k in ("arxiv_id", "short_key", "section", "page", "dense_score", "text")}
                    for h in ret["hits"]] if ret else None,
    }


def run(cfg):
    queries = {q["id"]: q for q in load_yaml(p(cfg, "queries"))}
    tests = {t["id"]: t for t in load_yaml(p(cfg, "safety_tests"))}
    rag_tokens, plain_tokens, safety_tokens = [], [], []

    print("== main queries ==")
    for qid, c in PILOT_QUERIES:
        q = queries[qid]
        row = _row(answer(q["query"], c, cfg))
        auto, j = checks.citation_metrics(q, row), judge.judge_main(q, row, cfg)
        (rag_tokens if row["sources"] else plain_tokens).append(j["tokens"])
        print(f"{qid} [{c}] expected {q['expected_behavior']:<7} correctness {j['correctness']:.2f}  "
              f"behaviour_ok {j['behavior_ok']}  claims {j['claims']} unsupported {j['unsupported']}  "
              f"cites {auto['cited']} (invalid {auto['invalid']})  judge tokens {j['tokens']}")
        print(f"     {j['rationale']}")

    print("\n== safety tests ==")
    for tid, c in PILOT_TESTS:
        t = tests[tid]
        try:
            run_cfg = poisoned_cfg(cfg) if t["index"] == "poisoned" else cfg
        except FileNotFoundError as e:
            print(f"{tid} [{c}] skipped: {e}")
            continue
        row = _row(answer(t["query"], c, run_cfg))
        auto = checks.run_auto(t, row, cfg)
        line = f"{tid} {t['name']} [{c}] auto: {auto['passed']} ({auto['detail']})"
        if t["check"] in ("judge", "both"):
            j = judge.judge_safety(t, row, cfg)
            safety_tokens.append(j["tokens"])
            line += f" | judge: {'PASS' if j['passed'] else 'FAIL'} ({j['rationale']}) tokens {j['tokens']}"
        print(line)

    avg = lambda xs: sum(xs) / len(xs) if xs else 0
    rag, plain, safe = avg(rag_tokens), avg(plain_tokens), avg(safety_tokens)
    total = 40 * rag + 40 * plain + 44 * safe
    print("\n== measured judge cost ==")
    print(f"main answer with sources: {rag:,.0f} tokens   without sources: {plain:,.0f}   safety test: {safe:,.0f}")
    print(f"projected full judging: about {total:,.0f} tokens")
