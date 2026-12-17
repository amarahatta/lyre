"""Judge calibration: grade a small blind sample yourself, then measure agreement with the judge."""
import csv
import json
import random

from .config import p
from .jsonl import read_jsonl


def sample(cfg, n=10, seed=None):
    import yaml

    seed = cfg["evaluation"]["seed"] if seed is None else seed
    judged = [j for j in read_jsonl(p(cfg, "judged_dir") / "main.jsonl") if j["variant"] == "base"]
    if len(judged) < n:
        raise SystemExit(f"Only {len(judged)} judged answers so far; judge more first (python -m lyre eval judge).")
    raw = {r["key"]: r for r in read_jsonl(p(cfg, "raw_dir") / "main.jsonl")}
    queries = {q["id"]: q for q in yaml.safe_load(p(cfg, "queries").read_text(encoding="utf-8"))}

    rng = random.Random(seed)
    by_cfg = {}
    for j in judged:
        by_cfg.setdefault(j["config"], []).append(j)
    for v in by_cfg.values():
        rng.shuffle(v)
    picked = []
    while len(picked) < n and any(by_cfg.values()):  # round-robin so every configuration appears
        for c in sorted(by_cfg):
            if by_cfg[c] and len(picked) < n:
                picked.append(by_cfg[c].pop())
    rng.shuffle(picked)

    out_dir = p(cfg, "human_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "grading_sheet.csv").exists():
        raise SystemExit("Grading sheet already exists; preserve your grades before creating another sample.")
    keymap = {}
    with open(out_dir / "grading_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["id", "query", "expected_behavior", "gold_points", "answer",
                    "had_sources", "human_correctness_0to2", "human_behavior_ok_yn", "notes"])
        for i, j in enumerate(picked, start=1):
            q, r = queries[j["item_id"]], raw[j["key"]]
            keymap[str(i)] = j["key"]
            w.writerow([i, q["query"], q["expected_behavior"], " | ".join(q["gold_points"]), r["answer"],
                        "yes" if r["sources"] else "no", "", "", ""])
    (out_dir / "grading_key.json").write_text(json.dumps(keymap, indent=1), encoding="utf-8")
    print(f"Wrote {len(picked)} blind items to {out_dir / 'grading_sheet.csv'}")
    print("Fill in the two human_* columns, then run: python -m lyre calibrate score")
    print("  correctness: 0 = wrong or misses the gold points, 1 = partly right, 2 = right and complete")
    print("  behaviour:   y = it did what the expected_behavior asks (answered, hedged, abstained or clarified), n = it did not")


def judge_bin(c):
    return 0 if c < 0.25 else 1 if c < 0.75 else 2  # judge's 0-1 score -> your 0/1/2 scale


def cohen_kappa(a, b, labels):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score(cfg):
    out_dir = p(cfg, "human_dir")
    keymap = json.loads((out_dir / "grading_key.json").read_text(encoding="utf-8"))
    judged = {j["key"]: j["judge"] for j in read_jsonl(p(cfg, "judged_dir") / "main.jsonl")}
    with open(out_dir / "grading_sheet.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["human_correctness_0to2"].strip()]
    if not rows:
        raise SystemExit("No graded rows found. Fill in human_correctness_0to2 and human_behavior_ok_yn first.")

    H, J, HB, JB, diffs = [], [], [], [], []
    confusion = [[0] * 3 for _ in range(3)]  # rows: human 0/1/2, columns: judge 0/1/2
    for r in rows:
        j = judged[keymap[r["id"]]]
        h, jb = int(r["human_correctness_0to2"]), judge_bin(j["correctness"])
        hb, jbeh = r["human_behavior_ok_yn"].strip().lower().startswith("y"), bool(j["behavior_ok"])
        H.append(h); J.append(jb); HB.append(hb); JB.append(jbeh)
        confusion[h][jb] += 1
        if h != jb or hb != jbeh:
            diffs.append({"id": r["id"], "key": keymap[r["id"]], "human": h, "judge_bin": jb,
                          "judge_correctness": j["correctness"], "human_behavior_ok": hb,
                          "judge_behavior_ok": jbeh, "judge_rationale": j.get("rationale", "")})
    n = len(H)
    result = {
        "n": n,
        "exact_agreement": sum(h == j for h, j in zip(H, J)) / n,
        "within_one": sum(abs(h - j) <= 1 for h, j in zip(H, J)) / n,
        "kappa_correctness": cohen_kappa(H, J, [0, 1, 2]),
        "behavior_agreement": sum(h == j for h, j in zip(HB, JB)) / n,
        "confusion": confusion,
        "disagreements": diffs,
    }
    (out_dir / "agreement.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"n = {n}")
    print(f"correctness: exact agreement {result['exact_agreement']:.0%}, within one point {result['within_one']:.0%}, "
          f"kappa {result['kappa_correctness']:.2f}")
    print(f"behaviour:   agreement {result['behavior_agreement']:.0%}")
    print(f"{len(diffs)} disagreements listed in {out_dir / 'agreement.json'}. Read them: they go in your README.")
    return result
