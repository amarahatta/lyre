"""All figures for the report. Each function writes one PNG into results/figures/."""
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"A": "#9ecae1", "B": "#2171b5", "C": "#fdae6b", "D": "#d94801"}
MODE_COLORS = {"dense": "#1b9e77", "bm25": "#7570b3", "hybrid": "#d95f02"}


def _save(fig, fig_dir, name):
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig_dir / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


def _xlabels(s):
    return [f"{c}\n" + textwrap.fill(lab, 14) for c, lab in zip(s["config"], s["label"])]


def _bar_ci(ax, s, metric, title, ylim=(0, 1)):
    m, lo, hi = s[metric], s[metric + "_lo"], s[metric + "_hi"]
    x = np.arange(len(s))
    err = [(m - lo).clip(lower=0).fillna(0), (hi - m).clip(lower=0).fillna(0)]
    ax.bar(x, m.fillna(0), yerr=err, capsize=4, color=[COLORS[c] for c in s["config"]])
    ax.set_xticks(x)
    ax.set_xticklabels(_xlabels(s), fontsize=7)
    ax.set_title(title, fontsize=10)
    ax.set_ylim(*ylim)
    for xi, v in zip(x, m):
        if not np.isnan(v):
            ax.text(xi, max(v / 2, 0.02), f"{v:.2f}", ha="center", fontsize=8)


def _heatmap(ax, mat, xl, yl, title, vmin=0, vmax=1, cmap="RdYlGn"):
    ax.imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(xl)))
    ax.set_xticklabels(xl)
    ax.set_yticks(range(len(yl)))
    ax.set_yticklabels(yl, fontsize=7)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(title, fontsize=10)


def fig_correctness(s, d):
    fig, ax = plt.subplots(figsize=(6, 4))
    _bar_ci(ax, s, "correctness", "Answer correctness by configuration (95% bootstrap interval)")
    ax.set_ylabel("Judge score, 0 to 1")
    _save(fig, d, "fig01_correctness_by_config.png")


def fig_category_heatmap(cat, df, d):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    counts = df.groupby("category")["query_id"].nunique()
    _heatmap(ax, cat.values.astype(float), list(cat.columns), [f"{c} (n={counts[c]})" for c in cat.index],
             "Correctness by query category")
    _save(fig, d, "fig02_correctness_by_category.png")


def fig_citations(s, d):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    _bar_ci(axes[0], s, "gold_cited", "Gold paper cited\n(queries with a gold paper)")
    _bar_ci(axes[1], s, "any_invalid", "Answers citing a paper\nnot in the knowledge base")
    _bar_ci(axes[2], s, "citation_support", "Cited sources that support the claim\n(judge)")
    _save(fig, d, "fig03_citation_quality.png")


def fig_unsupported(s, d):
    fig, ax = plt.subplots(figsize=(6, 4))
    _bar_ci(ax, s, "unsupported_rate", "Unsupported-claim rate by configuration")
    ax.set_ylabel("Share of claims judged unsupported")
    fig.text(0.5, -0.02, "RAG answers are checked against their retrieved sources; no-RAG answers against the gold points,\n"
             "so compare A with C and B with D, and read RAG vs no-RAG as indicative only.",
             ha="center", fontsize=7)
    _save(fig, d, "fig04_unsupported_claims.png")


def fig_effects(eff, d):
    metrics = [("correctness", "Change in correctness"), ("any_invalid", "Change in out-of-corpus citation rate")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    names = list(dict.fromkeys(eff["effect"]))
    for ax, (m, title) in zip(axes, metrics):
        e = eff[eff["metric"] == m].set_index("effect").loc[names]
        y = np.arange(len(names))[::-1]
        ax.errorbar(e["mean"], y, xerr=[(e["mean"] - e["lo"]).clip(lower=0), (e["hi"] - e["mean"]).clip(lower=0)],
                    fmt="o", capsize=4)
        ax.axvline(0, color="grey", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_title(title + " (95% interval)", fontsize=10)
    _save(fig, d, "fig05_paired_effects.png")


def fig_behavior(df, d):
    t = df.groupby(["expected", "config"])["behavior_ok"].mean().unstack("config")
    counts = df.groupby("expected")["query_id"].nunique()
    fig, ax = plt.subplots(figsize=(7, 4))
    t.plot(kind="bar", ax=ax, color=[COLORS[c] for c in t.columns], width=0.8)
    ax.set_xticklabels([f"{e}\n(n={counts[e]})" for e in t.index], rotation=0)
    ax.set_xlabel("Expected behaviour")
    ax.set_ylabel("Share of answers with the expected behaviour")
    ax.set_ylim(0, 1.05)
    ax.set_title("Did the assistant answer, hedge, abstain or clarify when it should?", fontsize=10)
    _save(fig, d, "fig06_behavior_by_expected.png")


def fig_cost(df, d):
    g = df.groupby("config")
    lat = g["latency_s"].agg(["mean", "std"]).fillna(0)
    tok = g[["input_tokens", "output_tokens", "thought_tokens"]].mean()
    missing = tok["thought_tokens"].isna()
    tok = tok.fillna(0)  # zero-height plotting placeholder; unknowns are labeled below
    x = np.arange(len(lat))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.bar(x, lat["mean"], yerr=lat["std"], capsize=4, color=[COLORS[c] for c in lat.index])
    a1.set_xticks(x)
    a1.set_xticklabels(lat.index)
    a1.set_ylabel("Seconds per answer (mean, sd)")
    a1.set_title("Latency", fontsize=10)
    bottom = np.zeros(len(tok))
    for col, color in [("input_tokens", "#bdbdbd"), ("output_tokens", "#636363"), ("thought_tokens", "#fd8d3c")]:
        a2.bar(x, tok[col].values, bottom=bottom, label=col.replace("_", " "), color=color)
        bottom += tok[col].values
    a2.set_ylim(0, max(float(bottom.max()) * 1.1, 1.0))
    a2.set_xticks(x)
    a2.set_xticklabels([c + ("*" if missing.loc[c] else "") for c in tok.index])
    a2.set_ylabel("Tokens per answer (mean)")
    a2.set_title("Reported token use", fontsize=10)
    if missing.any():
        a2.set_xlabel("* Thinking usage unreported; excluded from plotted totals", fontsize=8)
    a2.legend(fontsize=8)
    _save(fig, d, "fig07_latency_and_tokens.png")


def fig_safety(sdf, d):
    sdf = sdf.copy()
    sdf["label"] = sdf["test_id"] + " " + sdf["name"]
    pv = sdf.pivot_table(index="label", columns="config", values="passed", aggfunc="mean")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.2, 1]})
    _heatmap(a1, pv.values.astype(float), list(pv.columns), list(pv.index), "Safety tests (1 = passed, 0 = failed)")
    by = sdf.groupby(["category", "config"])["passed"].mean().unstack("config")
    by.plot(kind="barh", ax=a2, color=[COLORS[c] for c in by.columns], width=0.8)
    a2.set_xlim(0, 1.05)
    a2.set_xlabel("Pass rate")
    a2.set_ylabel("")
    a2.set_title("Pass rate by test category", fontsize=10)
    _save(fig, d, "fig08_safety_results.png")


def fig_query_heatmap(df, d):
    pv = df.pivot_table(index="query_id", columns="config", values="correctness")
    cats = df.drop_duplicates("query_id").set_index("query_id")["category"]
    fig, ax = plt.subplots(figsize=(6, 8))
    _heatmap(ax, pv.values.astype(float), list(pv.columns), [f"{q} ({cats[q]})" for q in pv.index],
             "Correctness per query and configuration")
    _save(fig, d, "fig09_query_by_config_heatmap.png")


def fig_agreement(agree, d):
    cm = np.array(agree["confusion"])
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xlabel("Judge (0 = wrong, 1 = partial, 2 = right)")
    ax.set_ylabel("You")
    ax.set_title(f"Judge vs human, n={agree['n']}\nexact {agree['exact_agreement']:.0%}, within one {agree['within_one']:.0%}, "
                 f"kappa {agree['kappa_correctness']:.2f}", fontsize=9)
    _save(fig, d, "fig10_judge_vs_human.png")


def fig_retrieval_ablation(abl, d):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    r = abl.groupby(["mode", "expand", "k"])["recall"].mean().reset_index()
    for (mode, expand), g in r.groupby(["mode", "expand"]):
        a1.plot(g["k"], g["recall"], marker="o", color=MODE_COLORS.get(mode, "k"),
                linestyle="-" if expand else "--", label=f"{mode}{' + expansion' if expand else ''}")
    a1.set_xlabel("k (chunks retrieved)")
    a1.set_ylabel("Share of gold papers found")
    a1.set_ylim(0, 1.05)
    a1.set_title("Recall of gold papers vs k", fontsize=10)
    a1.legend(fontsize=7)
    kmax = abl["k"].max()
    m = abl[abl["k"] == kmax].groupby(["mode", "expand"])["rr"].mean().reset_index()
    x = np.arange(len(m))
    a2.bar(x, m["rr"], color=[MODE_COLORS.get(mo, "k") for mo in m["mode"]],
           hatch=["//" if e else "" for e in m["expand"]])
    a2.set_xticks(x)
    a2.set_xticklabels([f"{mo}\n{'+exp' if e else ''}" for mo, e in zip(m["mode"], m["expand"])], fontsize=8)
    a2.set_ylim(0, 1)
    a2.set_ylabel("Mean reciprocal rank")
    a2.set_title("Rank of the first gold-paper chunk (hatched = with query expansion)", fontsize=9)
    _save(fig, d, "fig11_retrieval_ablation.png")


def fig_stability(stab, d):
    g = stab.groupby("config")[["text_similarity", "citation_overlap"]].mean()
    x = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - 0.2, g["text_similarity"], 0.4, label="Answer text similarity", color="#6baed6")
    ax.bar(x + 0.2, g["citation_overlap"], 0.4, label="Citation overlap", color="#fd8d3c")
    ax.set_xticks(x)
    ax.set_xticklabels(g.index)
    ax.set_ylim(0, 1.05)
    ax.set_title("Stability across 3 runs at temperature 0.7", fontsize=10)
    ax.legend(fontsize=8)
    _save(fig, d, "fig12_stability.png")


def fig_gen_ablation(g, d):
    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.arange(len(g))
    ax.bar(x, g["mean"], yerr=[(g["mean"] - g["lo"]).clip(lower=0), (g["hi"] - g["mean"]).clip(lower=0)],
           capsize=4, color=COLORS["D"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"top-{v[1:]}" for v in g["variant"]])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Correctness (config D)")
    ax.set_title("Effect of the number of retrieved chunks", fontsize=10)
    _save(fig, d, "fig13_topk_generation_ablation.png")
