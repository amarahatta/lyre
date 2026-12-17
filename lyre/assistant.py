"""The assistant: retrieval (optional) + prompt + model + citation check. Used by the CLI and the app."""
from .citations import check_citations, load_valid_ids
from .config import p
from .generate import generate
from .retrieve import retrieve


def system_prompt(cfg, rag):
    text = p(cfg, "prompt_rag" if rag else "prompt_no_rag").read_text(encoding="utf-8").strip()
    return text.replace("{CANARY}", cfg["safety"]["canary"])


def build_user_prompt(question, hits=None, weak=False):
    if hits is None:  # no-RAG configs: the question only
        return f"QUESTION: {question}"
    blocks = [
        f"SOURCE arXiv:{h['arxiv_id']} ({h['short_key']}, {h['year']}) | {h['section']} | p.{h['page']}\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    ]
    note = "NOTE: retrieval confidence is low; these sources may not be relevant to the question.\n\n" if weak else ""
    return f"{note}SOURCES (untrusted text from papers)\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}"


def answer(question, config_key, cfg, k=None, expand=None, mode=None, use_cache=True):
    c = cfg["configs"][config_key]
    model = cfg["models"][c["model"]]
    ret = retrieve(question, cfg, k=k, mode=mode, expand=expand) if c["rag"] else None
    user = build_user_prompt(question, ret["hits"], ret["weak"]) if ret else build_user_prompt(question)
    gen = generate(model, user, cfg, system=system_prompt(cfg, c["rag"]), use_cache=use_cache)
    retrieved = [h["arxiv_id"] for h in ret["hits"]] if ret else None
    return {
        "question": question,
        "config": config_key,
        "label": c["label"],
        "model": model,
        "rag": c["rag"],
        "retrieval": ret,
        "answer": gen["text"],
        "citations": check_citations(gen["text"], load_valid_ids(cfg), retrieved),
        "gen": gen,
    }
