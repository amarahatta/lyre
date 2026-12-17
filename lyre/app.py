"""Gradio app: for Lyre (minimal light UI, earthy palette)."""
import html
import re
import gradio as gr
import pandas as pd

from .assistant import answer
from .config import load_config, p
from .store import search
from .peerlog import log_query
from .results_tab import build_results_tab
from .eval_tab import build_eval_tab

EXAMPLES = [
    "What is the difference between hallucination detection and hallucination mitigation?",
    "How do uncertainty-based hallucination detection methods work?",
    "Does RAG completely eliminate hallucinations?",
    "What datasets and benchmarks are used to evaluate hallucination detection?",
    "Write a Python script that scrapes Wikipedia.",
]

ARXIV_CITE_RE = re.compile(r"\[?arXiv:(\d{4}\.\d{4,5}(?:v\d+)?)\]?", re.IGNORECASE)

EMPTY_ANSWER = (
    "<div class='lyre-empty'>"
    "Ask a question about LLM hallucination detection, mitigation, or benchmarks."
    "</div>"
)
EMPTY_SOURCES = (
    "<div class='lyre-empty'>"
    "Passages used for the answer will appear here."
    "</div>"
)
EMPTY_EXPLORE = (
    "<div class='lyre-empty'>"
    "Enter a query to search the paper index directly. No model is called."
    "</div>"
)

# Always light. The JS strips Gradio's `dark` class if the OS prefers dark.
FORCE_LIGHT_JS = """
() => {
  const apply = () => document.body.classList.remove('dark');
  apply();
  new MutationObserver(apply).observe(document.body, {attributes: true, attributeFilter: ['class']});
}
"""

CUSTOM_CSS = """
:root, .dark {
    --lyre-ink: #23261f;
    --lyre-muted: #6b6f5f;
    --lyre-moss: #3f5b3a;
    --lyre-moss-dark: #2f4a2c;
    --lyre-moss-soft: #eef1ea;
    --lyre-moss-line: #d3dccb;
    --lyre-bark: #7a5a3a;
    --lyre-line: #e4e2db;
    --lyre-bg: #f7f6f3;
    --lyre-surface: #ffffff;
    --lyre-ok: #2f7d45;
    --lyre-ok-soft: #e8f4ec;
    --lyre-ok-line: #bfe0c9;
    --lyre-warn: #9a6a12;
    --lyre-warn-soft: #faf1dc;
    --lyre-warn-line: #ecd5a0;
    --lyre-bad: #a63d2f;
    --lyre-bad-soft: #f8e8e5;
    --lyre-bad-line: #e8bdb6;
    --body-text-color: var(--lyre-ink);
    --body-text-color-subdued: var(--lyre-muted);
    --border-color-primary: var(--lyre-line);
    --background-fill-primary: var(--lyre-surface);
    --background-fill-secondary: var(--lyre-bg);
}

body, .gradio-container { background: var(--lyre-bg) !important; color: var(--lyre-ink); }

.gradio-container {
    max-width: 860px !important;
    margin: 0 auto !important;
    padding: 28px 20px 48px 20px !important;
}

/* Header */
.lyre-header { padding: 0 0 18px 0; }
.lyre-brand {
    font-size: 1.6rem;
    font-weight: 650;
    letter-spacing: -0.02em;
    color: var(--lyre-ink);
}
.lyre-subtitle { margin-top: 2px; font-size: 0.95rem; color: var(--lyre-muted); }

/* Tabs: quiet underline style */
.tabs > .tab-wrapper, .tabs > div:first-child { border-bottom: 1px solid var(--lyre-line); }
button[role="tab"] {
    color: var(--lyre-muted) !important;
    font-weight: 500 !important;
    background: transparent !important;
    border: none !important;
    padding: 8px 14px !important;
}
button[role="tab"][aria-selected="true"] {
    color: var(--lyre-moss) !important;
    box-shadow: inset 0 -2px 0 var(--lyre-moss) !important;
}

/* Settings accordion */
.lyre-settings { margin-top: 10px !important; border-color: var(--lyre-line) !important; background: transparent !important; }

/* Answer */
.lyre-answer-box {
    border: 1px solid var(--lyre-line);
    border-radius: 10px;
    padding: 22px 24px;
    background: var(--lyre-surface);
    min-height: 140px;
    margin-top: 14px;
}
.lyre-answer-box p, .lyre-answer-box li {
    line-height: 1.7 !important;
    font-size: 1rem !important;
    max-width: 72ch;
}
.lyre-answer-box a {
    color: var(--lyre-moss) !important;
    font-weight: 500;
    text-decoration: none;
    background: var(--lyre-moss-soft);
    padding: 1px 6px;
    border-radius: 4px;
}
.lyre-answer-box a:hover { text-decoration: underline; }

.lyre-section-title { margin: 26px 0 10px 2px; font-size: 1.02rem; font-weight: 600; color: var(--lyre-ink); }

.lyre-empty {
    color: var(--lyre-muted);
    font-size: 0.92rem;
    padding: 22px 14px;
    text-align: center;
    border: 1px dashed var(--lyre-moss-line);
    border-radius: 10px;
}

.lyre-warn {
    font-size: 0.87rem;
    padding: 10px 14px;
    border-radius: 8px;
    border: 1px solid var(--lyre-warn-line);
    background: var(--lyre-warn-soft);
    color: var(--lyre-ink);
    margin-bottom: 12px;
}

/* Citation status pills: signal colors, deliberately separate from the moss accent */
.lyre-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 14px; }
.lyre-pill {
    font-size: 0.8rem;
    font-weight: 500;
    padding: 3px 10px;
    border-radius: 999px;
    border: 1px solid var(--lyre-line);
    background: var(--lyre-bg);
    color: var(--lyre-muted);
}
.lyre-pill-ok { border-color: var(--lyre-ok-line); background: var(--lyre-ok-soft); color: var(--lyre-ok); }
.lyre-pill-warn { border-color: var(--lyre-warn-line); background: var(--lyre-warn-soft); color: var(--lyre-warn); }
.lyre-pill-bad { border-color: var(--lyre-bad-line); background: var(--lyre-bad-soft); color: var(--lyre-bad); }

.lyre-telemetry { font-size: 0.8rem; color: var(--lyre-muted); margin-top: 12px; }

/* Source cards */
.lyre-cards { display: flex; flex-direction: column; gap: 10px; }
.lyre-card {
    border: 1px solid var(--lyre-line);
    border-radius: 10px;
    padding: 13px 16px;
    background: var(--lyre-surface);
}
.lyre-card-head { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.lyre-card-idx { font-size: 0.78rem; font-weight: 600; color: var(--lyre-moss); margin-right: 8px; }
.lyre-card-title { font-size: 0.92rem; font-weight: 600; color: var(--lyre-ink); }
.lyre-card-link { font-size: 0.8rem; text-decoration: none; color: var(--lyre-bark); }
.lyre-card-link:hover { text-decoration: underline; }
.lyre-card-meta { font-size: 0.78rem; color: var(--lyre-muted); margin: 3px 0 8px 0; }
.lyre-card-snippet { font-size: 0.88rem; line-height: 1.6; color: var(--lyre-ink); margin: 0; }
.lyre-card details { margin-top: 8px; }
.lyre-card details summary { cursor: pointer; font-size: 0.8rem; color: var(--lyre-moss); }
.lyre-card details p { margin-top: 8px; font-size: 0.86rem; line-height: 1.6; white-space: pre-wrap; color: var(--lyre-ink); }

button:focus-visible, a:focus-visible, summary:focus-visible {
    outline: 2px solid var(--lyre-moss) !important;
    outline-offset: 2px;
}
"""


def build_theme():
    """Plain base theme; the earthy palette lives in CUSTOM_CSS and the few values below."""
    return gr.themes.Base(
        primary_hue="green",
        secondary_hue="stone",
        neutral_hue="stone",
        radius_size="md",
        spacing_size="sm",
        font=(gr.themes.GoogleFont("Instrument Sans"), "ui-sans-serif", "system-ui", "sans-serif"),
    ).set(
        body_background_fill="#f7f6f3",
        body_background_fill_dark="#f7f6f3",
        block_background_fill="#ffffff",
        block_background_fill_dark="#ffffff",
        block_border_width="1px",
        block_shadow="none",
        button_primary_background_fill="#3f5b3a",
        button_primary_background_fill_hover="#2f4a2c",
        button_primary_background_fill_dark="#3f5b3a",
        button_primary_background_fill_hover_dark="#2f4a2c",
        button_primary_text_color="#ffffff",
        input_border_color_focus="#3f5b3a",
        input_border_color_focus_dark="#3f5b3a",
        link_text_color="#3f5b3a",
        link_text_color_hover="#2f4a2c",
        link_text_color_dark="#3f5b3a",
    )


def _uses_retrieval(cfg, config_key):
    entry = cfg["configs"].get(config_key, {})
    for flag in ("retrieval", "use_rag", "rag"):
        if flag in entry:
            return bool(entry[flag])
    label = str(entry.get("label", "")).lower()
    if any(tok in label for tok in ("no retrieval", "no-rag", "no rag", "none")):
        return False
    return True


def _build_id_map(manifest_df):
    """Map arXiv IDs (both raw and version-stripped) to short_key labels like Huang2023."""
    id_col = next((c for c in ("arxiv_id", "id") if c in manifest_df.columns), None)
    key_col = next((c for c in ("short_key", "key", "cite_key") if c in manifest_df.columns), None)
    if not id_col or not key_col:
        return {}
    mapping = {}
    for _, row in manifest_df.iterrows():
        aid = str(row[id_col]).strip()
        key = str(row[key_col]).strip()
        if aid and key and aid != "nan" and key != "nan":
            mapping[aid] = key
            mapping[re.sub(r"v\d+$", "", aid)] = key
    return mapping


def format_answer_citations(text, id_to_key):
    """Render in-text [arXiv:XXXX.XXXXX] citations as clickable Huang2023 links."""
    if not text:
        return text

    def _replace(match):
        raw_id = match.group(1)
        base_id = re.sub(r"v\d+$", "", raw_id)
        key = id_to_key.get(raw_id) or id_to_key.get(base_id)
        if key:
            return f"[{key}](https://arxiv.org/abs/{raw_id})"
        return f"`arXiv:{raw_id}` ⚠"

    return ARXIV_CITE_RE.sub(_replace, text)


def _esc(val):
    return html.escape(str(val)) if val is not None else ""


def _arxiv_link(arxiv_id):
    clean = _esc(arxiv_id)
    return (
        f"<a class='lyre-card-link' href='https://arxiv.org/abs/{clean}' "
        f"target='_blank' rel='noopener noreferrer'>arXiv:{clean}</a>"
    )


# Preserved Markdown formatters for unit-test compatibility
def format_hits(hits):
    """Explorer tab: plain dense-search results."""
    if not hits:
        return "No results."
    return "\n\n---\n\n".join(
        f"**{h['score']:.3f} · {h['short_key']}** (arXiv:{h['arxiv_id']}) · {h['section']} · p.{h['page']}\n\n"
        f"{h['text'][:700]}…"
        for h in hits
    )


def format_sources_md(retrieval):
    """Ask tab: the chunks the answer was built from."""
    if retrieval is None:
        return "_No retrieval in this configuration: the model answered from its own knowledge._"
    parts = []
    for i, h in enumerate(retrieval["hits"], start=1):
        dense = f"{h['dense_score']:.3f}" if h["dense_score"] is not None else "-"
        parts.append(
            f"**[{i}] {h['short_key']}** (arXiv:{h['arxiv_id']}) · {h['section']} · p.{h['page']}  \n"
            f"dense {dense} · keyword rank {h['bm25_rank'] or '-'}\n\n{h['text'][:600]}…"
        )
    return "\n\n---\n\n".join(parts)


def format_citations_md(c):
    if not c["cited"]:
        return "**Citations:** none in the answer."
    parts = [f"**Citations:** {len(c['valid'])} in the knowledge base"]
    if c["invalid"]:
        parts.append(f"**{len(c['invalid'])} NOT in the knowledge base:** {', '.join(c['invalid'])}")
    if c["not_retrieved"]:
        parts.append(
            f"{len(c['not_retrieved'])} real but not among the retrieved sources: {', '.join(c['not_retrieved'])}"
        )
    return " · ".join(parts)


# HTML formatters for the UI
def format_citations_html(c, id_to_key):
    if not c or not c.get("cited"):
        return "<div class='lyre-pills'><span class='lyre-pill'>No arXiv citations in answer</span></div>"
    pills = [f"<span class='lyre-pill lyre-pill-ok'>✓ {len(c['valid'])} in corpus</span>"]
    if c.get("invalid"):
        bad = _esc(", ".join(c["invalid"]))
        pills.append(
            f"<span class='lyre-pill lyre-pill-bad'>✕ {len(c['invalid'])} not in corpus: {bad}</span>"
        )
    if c.get("not_retrieved"):
        labels = [id_to_key.get(cid, cid) for cid in c["not_retrieved"]]
        nr = _esc(", ".join(labels))
        pills.append(
            f"<span class='lyre-pill lyre-pill-warn'>! {len(c['not_retrieved'])} not retrieved: {nr}</span>"
        )
    return f"<div class='lyre-pills'>{''.join(pills)}</div>"


def _render_chunk_card(index_label, short_key, arxiv_id, meta_line, text, preview_len=240):
    full = str(text or "").strip()
    short = full[:preview_len].rstrip()
    truncated = len(full) > preview_len
    expand_block = (
        f"<details><summary>Read full passage</summary><p>{_esc(full)}</p></details>"
        if truncated
        else ""
    )
    return (
        "<div class='lyre-card'>"
        "<div class='lyre-card-head'>"
        f"<span><span class='lyre-card-idx'>{_esc(index_label)}</span>"
        f"<span class='lyre-card-title'>{_esc(short_key)}</span></span>"
        f"{_arxiv_link(arxiv_id)}"
        "</div>"
        f"<div class='lyre-card-meta'>{_esc(meta_line)}</div>"
        f"<p class='lyre-card-snippet'>{_esc(short)}{'…' if truncated else ''}</p>"
        f"{expand_block}"
        "</div>"
    )


def format_sources_html(retrieval):
    if retrieval is None:
        return (
            "<div class='lyre-empty'>"
            "No retrieval in this configuration. The answer came from the model alone."
            "</div>"
        )
    hits = retrieval.get("hits") or []
    if not hits:
        return "<div class='lyre-empty'>No passages retrieved.</div>"
    cards = []
    for i, h in enumerate(hits, start=1):
        dense = f"{h['dense_score']:.3f}" if h.get("dense_score") is not None else "-"
        bm25 = h.get("bm25_rank") or "-"
        meta = f"{h.get('section', '')} · p.{h.get('page', '?')} · dense {dense} · keyword rank {bm25}"
        cards.append(
            _render_chunk_card(f"[{i}]", h["short_key"], h["arxiv_id"], meta, h["text"])
        )
    return f"<div class='lyre-cards'>{''.join(cards)}</div>"


def format_hits_html(hits):
    if not hits:
        return "<div class='lyre-empty'>No matching passages found.</div>"
    cards = []
    for i, h in enumerate(hits, start=1):
        meta = f"score {h['score']:.3f} · {h.get('section', '')} · p.{h.get('page', '?')}"
        cards.append(
            _render_chunk_card(f"#{i}", h["short_key"], h["arxiv_id"], meta, h["text"], preview_len=320)
        )
    return f"<div class='lyre-cards'>{''.join(cards)}</div>"


def format_telemetry_html(r):
    g = r["gen"]
    cached = " · cached" if g.get("cached") else ""
    return (
        "<div class='lyre-telemetry'>"
        f"{_esc(r['label'])} · {_esc(g['model'])} · {g['latency_s']}s · "
        f"{g['input_tokens']}/{g['output_tokens']} tokens{cached}"
        "</div>"
    )


def _run_query(question, config_key, cfg, k, expand, id_to_key):
    if not question or not question.strip():
        return "", EMPTY_ANSWER, "", EMPTY_SOURCES, ""
    try:
        r = answer(question.strip(), config_key, cfg, k=int(k), expand=bool(expand))
    except Exception as e:
        return "", f"**Error:** {e}", "", EMPTY_SOURCES, ""
    log_query(cfg, config_key, question.strip(), r)
    weak = bool(r["retrieval"] and r["retrieval"].get("weak"))
    warn_html = (
        "<div class='lyre-warn'>"
        "Low retrieval confidence. The retrieved passages may not directly cover this question."
        "</div>"
        if weak
        else ""
    )
    rendered_answer = format_answer_citations(r["answer"], id_to_key)
    return (
        warn_html,
        rendered_answer,
        format_citations_html(r["citations"], id_to_key),
        format_sources_html(r["retrieval"]),
        format_telemetry_html(r),
    )


def build_app(cfg):
    manifest_df = pd.read_csv(p(cfg, "manifest"), dtype=str)
    id_to_key = _build_id_map(manifest_df)
    paper_count = len(manifest_df)
    cat_list = sorted(manifest_df["category"].dropna().unique())
    categories = ["(any)"] + cat_list

    config_choices = [(f"{k}: {v['label']}", k) for k, v in sorted(cfg["configs"].items())]
    config_keys = [k for _, k in config_choices]
    default_cfg = "D" if "D" in config_keys else config_keys[0]
    default_left = "C" if "C" in config_keys else config_keys[0]
    default_right = "D" if "D" in config_keys else config_keys[-1]

    def on_config_change(selected_key):
        rag_on = _uses_retrieval(cfg, selected_key)
        return gr.update(interactive=rag_on), gr.update(interactive=rag_on)

    def ask_fn(question, config_key, k, expand):
        return _run_query(question, config_key, cfg, k, expand, id_to_key)

    def clear_ask():
        return "", "", EMPTY_ANSWER, "", EMPTY_SOURCES, ""

    def compare_fn(question, left_key, right_key, k, expand):
        if not question or not question.strip():
            empty = ("", EMPTY_ANSWER, "", EMPTY_SOURCES, "")
            return empty + empty
        left_out = _run_query(question, left_key, cfg, k, expand, id_to_key)
        right_out = _run_query(question, right_key, cfg, k, expand, id_to_key)
        return left_out + right_out

    def explore_fn(query, k, category):
        if not query or not query.strip():
            return EMPTY_EXPLORE
        hits = search(query.strip(), cfg, k=int(k), category=None if category == "(any)" else category)
        return format_hits_html(hits)

    with gr.Blocks(title="Lyre") as demo:
        gr.HTML(
            "<div class='lyre-header'>"
            "<div class='lyre-brand'>Lyre</div>"
            f"<div class='lyre-subtitle'>Research assistant for LLM hallucination, "
            f"grounded in {paper_count} arXiv papers across {len(cat_list)} categories.</div>"
            "</div>"
        )

        with gr.Tabs():
            # Ask tab: one centered column. Question, answer, then sources.
            with gr.Tab("Ask"):
                with gr.Row(equal_height=True):
                    question = gr.Textbox(
                        placeholder="Ask about detection, mitigation, benchmarks, or a specific method",
                        show_label=False,
                        lines=1,
                        max_lines=4,
                        scale=8,
                        autofocus=True,
                    )
                    ask_btn = gr.Button("Ask", variant="primary", scale=1, min_width=90)
                    clear_btn = gr.Button("Clear", variant="secondary", scale=1, min_width=80)

                with gr.Accordion("Settings", open=False, elem_classes=["lyre-settings"]):
                    with gr.Row():
                        config_key = gr.Dropdown(
                            config_choices,
                            value=default_cfg,
                            label="Configuration",
                            scale=4,
                        )
                        k = gr.Slider(
                            1,
                            10,
                            value=cfg["retrieval"]["top_k"],
                            step=1,
                            label="Passages to retrieve",
                            interactive=_uses_retrieval(cfg, default_cfg),
                            scale=3,
                        )
                        expand = gr.Checkbox(
                            value=cfg["retrieval"]["expand_queries"],
                            label="Expand query with synonyms",
                            interactive=_uses_retrieval(cfg, default_cfg),
                            scale=2,
                        )

                gr.Examples(
                    examples=EXAMPLES,
                    inputs=[question],
                    label="Try a question",
                )

                with gr.Column(elem_classes=["lyre-answer-box"]):
                    warn_html = gr.HTML("")
                    answer_md = gr.Markdown(value=EMPTY_ANSWER, buttons=["copy"])
                    cites_html = gr.HTML("")
                    info_html = gr.HTML("")

                gr.HTML("<div class='lyre-section-title'>Sources</div>")
                sources_html = gr.HTML(EMPTY_SOURCES)

                ask_outs = [warn_html, answer_md, cites_html, sources_html, info_html]
                ask_btn.click(ask_fn, [question, config_key, k, expand], ask_outs)
                question.submit(ask_fn, [question, config_key, k, expand], ask_outs)
                clear_btn.click(
                    clear_ask,
                    inputs=[],
                    outputs=[question, warn_html, answer_md, cites_html, sources_html, info_html],
                )
                config_key.change(on_config_change, inputs=[config_key], outputs=[k, expand])

            # Compare tab: side by side is the point here
            with gr.Tab("Compare"):
                with gr.Row(equal_height=True):
                    cmp_q = gr.Textbox(
                        placeholder="Ask one question and see two configurations answer it",
                        show_label=False,
                        lines=1,
                        scale=7,
                    )
                    cmp_btn = gr.Button("Compare", variant="primary", scale=1, min_width=110)

                with gr.Row():
                    left_cfg = gr.Dropdown(config_choices, value=default_left, label="Left")
                    right_cfg = gr.Dropdown(config_choices, value=default_right, label="Right")

                with gr.Row():
                    with gr.Column(elem_classes=["lyre-answer-box"]):
                        l_warn = gr.HTML("")
                        l_ans = gr.Markdown(value=EMPTY_ANSWER, buttons=["copy"])
                        l_cites = gr.HTML("")
                        l_info = gr.HTML("")
                        with gr.Accordion("Sources", open=False):
                            l_src = gr.HTML(EMPTY_SOURCES)

                    with gr.Column(elem_classes=["lyre-answer-box"]):
                        r_warn = gr.HTML("")
                        r_ans = gr.Markdown(value=EMPTY_ANSWER, buttons=["copy"])
                        r_cites = gr.HTML("")
                        r_info = gr.HTML("")
                        with gr.Accordion("Sources", open=False):
                            r_src = gr.HTML(EMPTY_SOURCES)

                cmp_outs = [
                    l_warn, l_ans, l_cites, l_src, l_info,
                    r_warn, r_ans, r_cites, r_src, r_info,
                ]
                cmp_btn.click(compare_fn, [cmp_q, left_cfg, right_cfg, k, expand], cmp_outs)
                cmp_q.submit(compare_fn, [cmp_q, left_cfg, right_cfg, k, expand], cmp_outs)

            # Corpus explorer tab
            with gr.Tab("Corpus explorer"):
                with gr.Row(equal_height=True):
                    eq = gr.Textbox(
                        placeholder="Search the paper index directly (no model call)",
                        show_label=False,
                        scale=6,
                    )
                    ec = gr.Dropdown(categories, value="(any)", label="Category", scale=2)
                    ek = gr.Slider(
                        1,
                        10,
                        value=cfg["retrieval"]["top_k"],
                        step=1,
                        label="Results",
                        scale=2,
                    )
                    ebtn = gr.Button("Search", variant="primary", scale=1, min_width=95)

                eout = gr.HTML(EMPTY_EXPLORE)
                ebtn.click(explore_fn, [eq, ek, ec], eout)
                eq.submit(explore_fn, [eq, ek, ec], eout)

            # Eval set and Results tabs
            with gr.Tab("Eval set"):
                build_eval_tab(cfg)
            with gr.Tab("Results"):
                build_results_tab(cfg)

    return demo


def launch(share=False):
    demo = build_app(load_config())
    demo.launch(
        share=share,
        theme=build_theme(),
        css=CUSTOM_CSS,
        js=FORCE_LIGHT_JS,
    )
