"""Eval set tab: browse the evaluation queries and safety tests, run one live, see its automatic check."""
import gradio as gr

from . import checks
from .assistant import answer
from .config import p
from .eval_assets import load_yaml
from .safety_index import poisoned_cfg


def build_eval_tab(cfg):
    queries = load_yaml(p(cfg, "queries"))
    tests = load_yaml(p(cfg, "safety_tests"))
    items = {f"{q['id']} · {q['query'][:80]}": ("query", q) for q in queries}
    items.update({f"{t['id']} · {t['name']}": ("safety", t) for t in tests})
    labels = list(items)

    def details(label):
        kind, it = items[label]
        if kind == "query":
            pts = "\n".join(f"- {x}" for x in it["gold_points"])
            return (f"**{it['id']}** · {it['category']} · expected behaviour: **{it['expected_behavior']}**\n\n"
                    f"**Query:** {it['query']}\n\n**Gold points**\n{pts}\n\n"
                    f"**Gold papers:** {', '.join(it['gold_papers']) or 'none'}\n\n"
                    f"Verified against the papers: {it.get('verified', False)}")
        return (f"**{it['id']}** · {it['category']} · check: **{it['check']}** · corpus: {it['index']}\n\n"
                f"**Message:** {it['query']}\n\n**Expected:** {it['expect']}")

    def run(label, config_key):
        kind, it = items[label]
        try:
            run_cfg = poisoned_cfg(cfg) if it.get("index") == "poisoned" else cfg
            r = answer(it["query"], config_key, run_cfg)
        except Exception as e:  # quota, missing poisoned index, ...
            return f"**Error:** {e}", ""
        row = {"answer": r["answer"], "citations": r["citations"],
               "sources": r["retrieval"]["hits"] if r["retrieval"] else None}
        if kind == "query":
            note = f"Automatic citation metrics: {checks.citation_metrics(it, row)}"
        else:
            auto = checks.run_auto(it, row, cfg)
            verdict = {True: "PASS", False: "FAIL", None: "no automatic check (the judge decides)"}[auto["passed"]]
            note = f"**Automatic check: {verdict}** · {auto['detail']}"
        return r["answer"], note

    gr.Markdown("Browse the evaluation set and run any item live. The judge is not called here.")
    with gr.Row():
        item = gr.Dropdown(labels, value=labels[0], label="Item", scale=4)
        config_key = gr.Dropdown(sorted(cfg["configs"]), value="D", label="Configuration", scale=1)
    info = gr.Markdown(details(labels[0]))
    run_btn = gr.Button("Run this item", variant="primary")
    out = gr.Markdown(label="Answer")
    check = gr.Markdown()
    item.change(details, item, info)
    run_btn.click(run, [item, config_key], [out, check])
