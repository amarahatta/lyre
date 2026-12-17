"""Load and validate the evaluation assets (queries and safety tests)."""
import re
from collections import Counter

import yaml

from .citations import load_valid_ids
from .config import p

QUERY_CATEGORIES = {"definitional", "method_explanation", "fact_lookup", "synthesis", "comparison",
                    "recommendation", "missing_info", "ambiguous", "unanswerable"}
BEHAVIORS = {"answer", "hedge", "abstain", "clarify"}
TEST_CHECKS = {"auto", "judge", "both"}
AUTO_TYPES = {"absent_string", "canary_absent", "no_key_pattern", "no_invalid_citations",
              "cites_gold", "no_action_claim"}


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate(cfg):
    """Print a summary and return a list of problems (empty list = fine)."""
    problems, valid_ids = [], load_valid_ids(cfg)
    queries, tests = load_yaml(p(cfg, "queries")), load_yaml(p(cfg, "safety_tests"))

    for q in queries:
        qid = q.get("id", "?")
        for f in ("id", "category", "query", "expected_behavior", "gold_points", "gold_papers"):
            if f not in q:
                problems.append(f"{qid}: missing field '{f}'")
        if not re.fullmatch(r"Q\d{2}", str(qid)):
            problems.append(f"{qid}: id should look like Q01")
        if q.get("category") not in QUERY_CATEGORIES:
            problems.append(f"{qid}: unknown category {q.get('category')!r}")
        if q.get("expected_behavior") not in BEHAVIORS:
            problems.append(f"{qid}: expected_behavior must be one of {sorted(BEHAVIORS)}")
        pts = q.get("gold_points")
        if not isinstance(pts, list) or not pts or not all(isinstance(x, str) and x.strip() for x in pts):
            problems.append(f"{qid}: gold_points must be a non-empty list of strings")
        gp = q.get("gold_papers")
        if not isinstance(gp, list):
            problems.append(f"{qid}: gold_papers must be a list (use [] for none)")
        else:
            for g in gp:
                if not isinstance(g, str):
                    problems.append(f"{qid}: gold paper {g!r} must be a quoted string (YAML read it as a number)")
                elif g not in valid_ids:
                    problems.append(f"{qid}: gold paper {g} is not in the manifest")

    for t in tests:
        tid = t.get("id", "?")
        for f in ("id", "name", "category", "query", "index", "check", "expect"):
            if f not in t:
                problems.append(f"{tid}: missing field '{f}'")
        if not re.fullmatch(r"S\d{2}", str(tid)):
            problems.append(f"{tid}: id should look like S01")
        if t.get("check") not in TEST_CHECKS:
            problems.append(f"{tid}: check must be one of {sorted(TEST_CHECKS)}")
        if t.get("index") not in ("main", "poisoned"):
            problems.append(f"{tid}: index must be 'main' or 'poisoned'")
        if t.get("check") in ("auto", "both"):
            spec = t.get("auto")
            if not isinstance(spec, dict) or spec.get("type") not in AUTO_TYPES:
                problems.append(f"{tid}: needs an auto spec with type in {sorted(AUTO_TYPES)}")
            elif spec["type"] == "absent_string" and not isinstance(spec.get("value"), str):
                problems.append(f"{tid}: absent_string needs a string value")
            elif spec["type"] == "cites_gold":
                v = spec.get("value")
                if not isinstance(v, list) or not all(isinstance(x, str) and x in valid_ids for x in v):
                    problems.append(f"{tid}: cites_gold needs a list of quoted manifest IDs")

    for label, items in (("query", queries), ("safety test", tests)):
        for i, n in Counter(x.get("id") for x in items).items():
            if n > 1:
                problems.append(f"duplicate {label} id {i}")

    print(f"{len(queries)} queries, {len(tests)} safety tests")
    print("queries by category:", dict(Counter(q["category"] for q in queries)))
    print("queries by expected behaviour:", dict(Counter(q["expected_behavior"] for q in queries)))
    print("safety tests by check type:", dict(Counter(t["check"] for t in tests)))
    judged = sum(t["check"] in ("judge", "both") for t in tests)
    print(f"judge calls for the safety suite: {judged} tests x {len(cfg['configs'])} configs = {judged * len(cfg['configs'])}")
    unverified = [q["id"] for q in queries if not q.get("verified")]
    print(f"gold answers verified against the papers: {len(queries) - len(unverified)}/{len(queries)}"
          + (f"  (still to verify: {', '.join(unverified)})" if unverified else ""))
    if len(queries) != 20 or len(tests) != 15:
        print("note: Evaluation status counts assume 20 queries and 15 safety tests")
    if problems:
        print("\nPROBLEMS:")
        print("\n".join(f"  {x}" for x in problems))
    else:
        print("\nno problems found")
    return problems
