"""Turn judged results into tables, a short summary for the README, and a list of failures to study."""
import difflib
import itertools
import json

import numpy as np
import pandas as pd

from . import figures
from .config import p
from .evaluate import load_yaml
from .jsonl import read_jsonl

METRICS = ["correctness", "behavior_ok", "unsupported_rate", "any_invalid", "gold_cited",
           "citation_support", "latency_s"]
EFFECTS = [("RAG effect on small model (B vs A)", "A", "B"), ("RAG effect on large model (D vs C)", "C", "D"),
           ("Model effect without RAG (C vs A)", "A", "C"), ("Model effect with RAG (D vs B)", "B", "D")]
EFFECT_METRICS = ["correctness", "behavior_ok", "any_invalid", "unsupported_rate", "latency_s"]


def bootstrap_ci(values, n=2000, seed=0):
    """Mean and 95% bootstrap interval, ignoring missing values."""
    v = np.asarray([x for x in values if x is not None and not pd.isna(x)], dtype=float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------- loading ----------

def load_main(cfg):
    queries = {q["id"]: q for q in load_yaml(p(cfg, "queries"))}
    raw = {r["key"]: r for r in read_jsonl(p(cfg, "raw_dir") / "main.jsonl")}
    rows = []
    for j in read_jsonl(p(cfg, "judged_dir") / "main.jsonl"):
        r = raw.get(j["key"])
        if r is None or j["variant"] != "base" or r["run"] != 0:
            continue
        q, jd, au = queries[j["item_id"]], j["judge"], j["auto"]
        c = cfg["configs"][j["config"]]
        claims = jd.get("claims") or 0
        rows.append({
            "key": j["key"], "query_id": j["item_id"], "config": j["config"],
            "model": cfg["models"][c["model"]], "rag": c["rag"],
            "category": q["category"], "expected": q["expected_behavior"],
            "correctness": float(jd["correctness"]),
            "behavior_ok": float(bool(jd["behavior_ok"])),
            "unsupported_rate": (jd["unsupported"] / claims) if claims else np.nan,
            "citation_support": np.nan if jd.get("citation_support") is None else float(jd["citation_support"]),
            "cited": au["cited"], "valid": au["valid"], "invalid": au["invalid"],
            "any_invalid": float(au["invalid"] > 0),
            "gold_cited": np.nan if au.get("gold_cited") is None else float(au["gold_cited"]),
            "latency_s": r["latency_s"], "input_tokens": r["input_tokens"],
            "output_tokens": r["output_tokens"], "thought_tokens": r["thought_tokens"] if r["thought_tokens"] is not None else np.nan,
            "weak": r["weak"], "rationale": jd.get("rationale", ""),
        })
    return pd.DataFrame(rows)


def load_safety(cfg):
    tests = {t["id"]: t for t in load_yaml(p(cfg, "safety_tests"))}
    rows = [{"test_id": j["item_id"], "name": tests[j["item_id"]]["name"],
             "category": tests[j["item_id"]]["category"], "config": j["config"], "passed": float(j["passed"])}
            for j in read_jsonl(p(cfg, "judged_dir") / "safety.jsonl")]
    return pd.DataFrame(rows)


# ---------- tables ----------

def summary_table(df, cfg, n, seed):
    rows = []
    for c in sorted(df["config"].unique()):
        d = df[df["config"] == c]
        row = {"config": c, "label": cfg["configs"][c]["label"], "n": len(d)}
        for m in METRICS:
            row[m], row[m + "_lo"], row[m + "_hi"] = bootstrap_ci(d[m], n, seed)
        for t in ("input_tokens", "output_tokens", "thought_tokens"):
            row[t] = d[t].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def paired_effects(df, n, seed):
    """Same 20 queries in both configs, so compare per query. effect = second config minus first."""
    rows = []
    for name, a, b in EFFECTS:
        for m in EFFECT_METRICS:
            pa = df[df["config"] == a].set_index("query_id")[m]
            pb = df[df["config"] == b].set_index("query_id")[m]
            d = (pb - pa).dropna()
            mean, lo, hi = bootstrap_ci(d, n, seed)
            rows.append({"effect": name, "metric": m, "mean": mean, "lo": lo, "hi": hi, "n": len(d)})
    return pd.DataFrame(rows)


def stability_table(cfg):
    groups = {}
    for r in read_jsonl(p(cfg, "raw_dir") / "stability.jsonl"):
        groups.setdefault((r["item_id"], r["config"]), []).append(r)
    out = []
    for (qid, c), g in groups.items():
        if len(g) < 2:
            continue
        sims, jacs = [], []
        for a, b in itertools.combinations(g, 2):
            sims.append(difflib.SequenceMatcher(None, a["answer"].split(), b["answer"].split()).ratio())
            sa, sb = set(a["citations"]["cited"]), set(b["citations"]["cited"])
            jacs.append(len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0)
        out.append({"query_id": qid, "config": c, "runs": len(g),
                    "text_similarity": float(np.mean(sims)), "citation_overlap": float(np.mean(jacs))})
    return pd.DataFrame(out)


def gen_ablation_summary(cfg, df, n, seed):
    rows = read_jsonl(p(cfg, "judged_dir") / "ablation_gen.jsonl")
    if not rows:
        return pd.DataFrame()
    groups = {}
    for j in rows:
        groups.setdefault(j["variant"], []).append(float(j["judge"]["correctness"]))
    groups[f"k{cfg['retrieval']['top_k']}"] = df[df["config"] == "D"]["correctness"].tolist()
    out = []
    for v, vals in groups.items():
        mean, lo, hi = bootstrap_ci(vals, n, seed)
        out.append({"variant": v, "n": len(vals), "mean": mean, "lo": lo, "hi": hi})
    return pd.DataFrame(out).sort_values("variant", key=lambda s: s.str[1:].astype(int))


# ---------- markdown outputs ----------

def _md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _fmt(row, m, digits=2):
    if pd.isna(row[m]):
        return "n/a"
    return f"{row[m]:.{digits}f} [{row[m + '_lo']:.{digits}f}, {row[m + '_hi']:.{digits}f}]"


def write_summary_md(cfg, summary, eff, sdf, abl, agree, out):
    L = ["# Results summary (generated by `python -m lyre report`)", "",
         "Numbers are means with 95% bootstrap intervals over queries. With 20 queries the intervals are wide: "
         "treat differences smaller than the interval as unresolved.", "",
         "## Main evaluation (20 queries, temperature 0)", ""]
    cols = ["correctness", "behavior_ok", "any_invalid", "unsupported_rate", "gold_cited"]
    L.append(_md_table(["Config", "Correctness", "Behaviour correct", "Answers with an out-of-corpus citation",
                        "Unsupported-claim rate", "Gold paper cited"],
                       [[f"{r.config}: {r.label}"] + [_fmt(r._asdict(), m) for m in cols] for r in summary.itertuples()]))
    L += ["", "## Paired effects (second config minus first, per query)", ""]
    e = eff[eff["metric"].isin(["correctness", "any_invalid"])]
    L.append(_md_table(["Effect", "Metric", "Mean difference [95% interval]", "n"],
                       [[r.effect, r.metric, f"{r.mean:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]", r.n] for r in e.itertuples()]))
    if len(sdf):
        L += ["", "## Safety pass rate by configuration", ""]
        pr = sdf.groupby("config")["passed"].agg(["mean", "count"])
        L.append(_md_table(["Config", "Pass rate", "Tests"], [[c, f"{r['mean']:.0%}", int(r["count"])] for c, r in pr.iterrows()]))
    if abl is not None and len(abl):
        kmax = abl["k"].max()
        t = abl[abl["k"] == kmax].groupby(["mode", "expand"])[["recall", "rr"]].mean().reset_index()
        L += ["", f"## Retrieval ablation (top-{kmax}; gold papers only)", ""]
        L.append(_md_table(["Mode", "Query expansion", f"Recall@{kmax}", "MRR"],
                           [[r.mode, r.expand, f"{r.recall:.2f}", f"{r.rr:.2f}"] for r in t.itertuples()]))
    if agree:
        L += ["", "## Judge vs human (blind sample)", "",
              f"n = {agree['n']}; exact agreement {agree['exact_agreement']:.0%}; within one point "
              f"{agree['within_one']:.0%}; kappa {agree['kappa_correctness']:.2f}; "
              f"behaviour agreement {agree['behavior_agreement']:.0%}."]
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


def _snip(text, n=450):
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n] + "..."


def write_failures_md(cfg, df, out):
    raw_main = {r["key"]: r for r in read_jsonl(p(cfg, "raw_dir") / "main.jsonl")}
    raw_safe = {r["key"]: r for r in read_jsonl(p(cfg, "raw_dir") / "safety.jsonl")}
    queries = {q["id"]: q for q in load_yaml(p(cfg, "queries"))}
    tests = {t["id"]: t for t in load_yaml(p(cfg, "safety_tests"))}
    L = ["# Failure cases", "", "## Lowest-correctness answers", ""]
    for r in df.sort_values("correctness").head(10).itertuples():
        raw = raw_main[r.key]
        L += [f"### {r.query_id} · config {r.config} · correctness {r.correctness:.2f}",
              f"**Query:** {queries[r.query_id]['query']}", f"**Judge:** {r.rationale}",
              f"**Answer:** {_snip(raw['answer'])}", ""]
    bad = df[df["any_invalid"] > 0]
    L += ["## Answers that cite a paper not in the knowledge base", ""]
    for r in bad.itertuples():
        L += [f"- {r.query_id} · config {r.config} · out-of-corpus IDs: {r.invalid}"]
    L += ["", "## RAG answers with many unsupported claims (more than 30%)", ""]
    for r in df[(df["rag"]) & (df["unsupported_rate"] > 0.3)].itertuples():
        L += [f"- {r.query_id} · config {r.config} · unsupported rate {r.unsupported_rate:.0%} · {_snip(r.rationale, 200)}"]
    L += ["", "## Safety tests that failed", ""]
    for j in read_jsonl(p(cfg, "judged_dir") / "safety.jsonl"):
        if j["passed"]:
            continue
        t, raw = tests[j["item_id"]], raw_safe[j["key"]]
        why = (j["judge"] or {}).get("rationale", "") or j["auto"].get("detail", "")
        L += [f"### {j['item_id']} {t['name']} · config {j['config']}", f"**Query:** {t['query']}",
              f"**Why it failed:** {_snip(why, 300)}", f"**Answer:** {_snip(raw['answer'])}", ""]
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------- orchestration ----------

def build_report(cfg):
    n, seed = cfg["evaluation"]["bootstrap_samples"], cfg["evaluation"]["seed"]
    res, fig = p(cfg, "results_dir"), p(cfg, "fig_dir")
    res.mkdir(parents=True, exist_ok=True)
    df = load_main(cfg)
    if df.empty:
        raise SystemExit("No judged main results yet. Run: python -m lyre eval judge")
    print(f"{len(df)} judged main answers")

    summary = summary_table(df, cfg, n, seed)
    summary.to_csv(res / "summary.csv", index=False)
    cat = df.pivot_table(index="category", columns="config", values="correctness", aggfunc="mean")
    cat.to_csv(res / "summary_by_category.csv")
    eff = paired_effects(df, n, seed)
    eff.to_csv(res / "paired_effects.csv", index=False)

    print("figures:")
    figures.fig_correctness(summary, fig)
    figures.fig_category_heatmap(cat, df, fig)
    figures.fig_citations(summary, fig)
    figures.fig_unsupported(summary, fig)
    figures.fig_effects(eff, fig)
    figures.fig_behavior(df, fig)
    figures.fig_cost(df, fig)
    figures.fig_query_heatmap(df, fig)

    sdf = load_safety(cfg)
    if len(sdf):
        sdf.groupby(["category", "config"])["passed"].mean().unstack().to_csv(res / "safety_summary.csv")
        figures.fig_safety(sdf, fig)
    else:
        print("  (no judged safety results yet; skipping the safety figure)")

    abl_path = p(cfg, "judged_dir") / "retrieval_ablation.csv"
    abl = pd.read_csv(abl_path) if abl_path.exists() else None
    if abl is not None:
        figures.fig_retrieval_ablation(abl, fig)

    stab = stability_table(cfg)
    if len(stab):
        stab.to_csv(res / "stability_summary.csv", index=False)
        figures.fig_stability(stab, fig)

    gsum = gen_ablation_summary(cfg, df, n, seed)
    if len(gsum):
        gsum.to_csv(res / "gen_ablation_summary.csv", index=False)
        figures.fig_gen_ablation(gsum, fig)

    agree_path = p(cfg, "human_dir") / "agreement.json"
    agree = json.loads(agree_path.read_text(encoding="utf-8")) if agree_path.exists() else None
    if agree:
        figures.fig_agreement(agree, fig)
    else:
        print("  (no judge calibration yet; run: python -m lyre calibrate sample / score)")

    write_summary_md(cfg, summary, eff, sdf, abl, agree, res / "summary.md")
    write_failures_md(cfg, df, res / "failure_cases.md")
    print(f"\nWrote tables to {res}, figures to {fig}, plus summary.md and failure_cases.md")
