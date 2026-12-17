"""The Results tab of the Gradio app: figures, summary table, and a per-answer browser."""
import gradio as gr
import pandas as pd

from .config import p
from .evaluate import load_yaml
from .jsonl import read_jsonl


def build_results_tab(cfg):
    query_ids = [q["id"] for q in load_yaml(p(cfg, "queries"))]

    def figures():
        return [str(f) for f in sorted(p(cfg, "fig_dir").glob("*.png"))]

    def table():
        f = p(cfg, "results_dir") / "summary.csv"
        if not f.exists():
            return pd.DataFrame({"info": ["Run `python -m lyre report` first."]})
        df = pd.read_csv(f)
        cols = [c for c in ["config", "label", "n", "correctness", "behavior_ok", "any_invalid",
                            "unsupported_rate", "latency_s"] if c in df.columns]
        return df[cols].round(3)

    def lookup(query_id, config):
        key = f"{query_id}|{config}|base|0"
        raw = {r["key"]: r for r in read_jsonl(p(cfg, "raw_dir") / "main.jsonl")}
        judged = {r["key"]: r for r in read_jsonl(p(cfg, "judged_dir") / "main.jsonl")}
        if key not in raw:
            return "No stored answer for this query and configuration yet."
        r, j = raw[key], judged.get(key)
        parts = [f"### {query_id} · config {config}", f"**Question:** {r['question']}", f"**Answer**\n\n{r['answer']}",
                 f"**Citations found:** {r['citations']}"]
        if j:
            jd = j["judge"]
            parts += [f"**Judge:** correctness {jd['correctness']:.2f} · behaviour ok: {jd['behavior_ok']} · "
                      f"claims {jd['claims']} · unsupported {jd['unsupported']}", f"_{jd.get('rationale', '')}_"]
        else:
            parts.append("_Not judged yet._")
        return "\n\n".join(parts)

    gr.Markdown("Evaluation results. Run `python -m lyre report` to build or refresh the figures and table.")
    refresh = gr.Button("Refresh")
    gallery = gr.Gallery(value=figures(), label="Figures", columns=2)
    summary = gr.Dataframe(value=table(), label="Summary by configuration")
    refresh.click(lambda: (figures(), table()), None, [gallery, summary])
    gr.Markdown("### Browse one answer")
    with gr.Row():
        qid = gr.Dropdown(query_ids, value=query_ids[0], label="Query")
        cfg_key = gr.Dropdown(sorted(cfg["configs"]), value="D", label="Configuration")
    show = gr.Markdown()
    qid.change(lookup, [qid, cfg_key], show)
    cfg_key.change(lookup, [qid, cfg_key], show)
