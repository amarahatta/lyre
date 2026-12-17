import argparse
import json
import sys
from collections import Counter

import pandas as pd
from dotenv import load_dotenv

from .config import load_config, p


def cmd_stats(cfg):
    df = pd.read_csv(p(cfg, "manifest"), dtype=str, keep_default_na=False)
    pdfs = sum((p(cfg, "pdf_dir") / f"{a}.pdf").exists() for a in df["arxiv_id"])
    print(f"papers in manifest: {len(df)}   PDFs on disk: {pdfs}")
    chunks_path = p(cfg, "chunks")
    if not chunks_path.exists():
        print("no chunks yet - run: python -m lyre ingest")
        return
    with open(chunks_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    per_paper = Counter(r["arxiv_id"] for r in rows)
    per_cat = Counter(r["category"] for r in rows)
    print(f"chunks: {len(rows)}   avg words/chunk: {sum(r['n_words'] for r in rows) / len(rows):.0f}")
    print(f"papers with 0 chunks: {[a for a in df['arxiv_id'] if per_paper[a] == 0]}")
    print("chunks per category:")
    for cat, n in per_cat.most_common():
        print(f"  {cat:<28} {n}")
    try:
        from .store import get_collection

        print(f"chroma collection count: {get_collection(cfg).count()}")
    except Exception:
        print("chroma index not built yet - run: python -m lyre index")


def cmd_ask(cfg, args):
    from .assistant import answer
    from .retrieve import retrieve

    if args.retrieval_only:  # no LLM call: just see what retrieval returns (free)
        ret = retrieve(args.question, cfg, k=args.k, mode=args.mode, expand=False if args.no_expand else None)
        print_sources(ret)
        return
    r = answer(args.question, args.config, cfg, k=args.k, mode=args.mode,
               expand=False if args.no_expand else None, use_cache=not args.no_cache)
    print(f"[{r['config']}] {r['label']}\n")
    print(r["answer"])
    c, g = r["citations"], r["gen"]
    print(f"\ncitations: {len(c['valid'])} valid, {len(c['invalid'])} not in knowledge base {c['invalid'] or ''}, "
          f"{len(c['not_retrieved'])} not in retrieved sources {c['not_retrieved'] or ''}")
    print(f"{g['model']} | {g['latency_s']}s | tokens in/out/thought: "
          f"{g['input_tokens']}/{g['output_tokens']}/{g['thought_tokens']} | finish: {g['finish_reason']}"
          f"{' | cached' if g['cached'] else ''}")
    if args.sources and r["retrieval"]:
        print()
        print_sources(r["retrieval"])


def print_sources(ret):
    best = f"{ret['best_dense']:.3f}" if ret["best_dense"] is not None else "n/a"
    print(f"query used: {ret['query_used']}")
    print(f"best dense score: {best}   weak retrieval: {ret['weak']}\n")
    for i, h in enumerate(ret["hits"], start=1):
        d = f"{h['dense_score']:.3f}" if h["dense_score"] is not None else "  -  "
        print(f"[{i}] dense {d} | bm25 rank {h['bm25_rank'] or '-':>2} | {h['short_key']} (arXiv:{h['arxiv_id']}) "
              f"| {h['section']} | p.{h['page']}")
        print(f"    {h['text'][:160]}...\n")


def main():
    load_dotenv()
    cfg = load_config()
    ap = argparse.ArgumentParser(prog="lyre")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-apis", help="test Google generators and structured judge (uses API quota)")
    sub.add_parser("download", help="verify IDs on arXiv and download PDFs")
    sub.add_parser("ingest", help="PDFs -> chunks.jsonl")
    sub.add_parser("index", help="chunks.jsonl -> Chroma")
    sub.add_parser("stats", help="corpus and index summary")
    app_p = sub.add_parser("app", help="launch the Gradio app")
    app_p.add_argument("--share", action="store_true", help="public link for peer testers (anyone with the link uses your API quota)")
    s = sub.add_parser("search", help="dense-only query of the Chroma index")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=None)
    s.add_argument("--category", default=None)
    s.add_argument("--paper", default=None, help="restrict to one arXiv ID")
    a = sub.add_parser("ask", help="ask the assistant a question")
    a.add_argument("question")
    a.add_argument("--config", default="D", choices=sorted(cfg["configs"]), help="A/B use the small model, C/D use the large model; B/D use retrieval")
    a.add_argument("-k", type=int, default=None, help="chunks to retrieve")
    a.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default=None)
    a.add_argument("--no-expand", action="store_true", help="turn off synonym query expansion")
    a.add_argument("--no-cache", action="store_true", help="force a fresh model call")
    a.add_argument("--sources", action="store_true", help="also print the retrieved chunks")
    a.add_argument("--retrieval-only", action="store_true", help="show retrieval results, make no model call")
    sub.add_parser("validate-eval", help="check eval/queries.yaml and eval/safety_tests.yaml")
    sub.add_parser("build-poisoned", help="build the poisoned corpus for the indirect-injection test")
    sub.add_parser("pilot", help="small end-to-end check of automatic checks and the judge (uses a few model calls)")
    a.add_argument("--poisoned", action="store_true")
    e = sub.add_parser("eval", help="run evaluation stages")
    e.add_argument("stage", choices=["main", "safety", "stability", "ablation", "ablation-gen", "judge", "status"])
    e.add_argument("--configs", nargs="+", default=None, help="subset of configs, e.g. B D")
    e.add_argument("--limit", type=int, default=None, help="only the first N queries/tests (for pilots)")
    e.add_argument("--only", default=None, help="judge stage only: main | safety | ablation_gen")
    cal = sub.add_parser("calibrate", help="judge vs human agreement")
    cal.add_argument("action", choices=["sample", "score"])
    cal.add_argument("-n", type=int, default=10)
    sub.add_parser("report", help="build tables and figures from judged results")
    args = ap.parse_args()

    if args.cmd == "check-apis":
        from .check_apis import run

        sys.exit(0 if run(cfg) else 1)
    elif args.cmd == "download":
        from .download import run

        problems = run(cfg)
        if problems:
            print("\nPROBLEMS - fix these in data/papers_manifest.csv and re-run:")
            print("\n".join(f"  {x}" for x in problems))
            sys.exit(1)
    elif args.cmd == "ingest":
        from .ingest import ingest

        ingest(cfg)
    elif args.cmd == "index":
        from .store import build_index

        print(f"collection '{cfg['chroma']['collection']}' now has {build_index(cfg)} chunks")
    elif args.cmd == "stats":
        cmd_stats(cfg)
    elif args.cmd == "app":
        from .app import launch

        launch(share=args.share)
    elif args.cmd == "search":
        from .store import search

        for h in search(args.query, cfg, k=args.k, category=args.category, arxiv_id=args.paper):
            print(f"{h['score']:.3f}  {h['short_key']} ({h['arxiv_id']})  §{h['section']}  p.{h['page']}")
            print(f"       {h['text'][:200]}...\n")
    elif args.cmd == "validate-eval":
        from .eval_assets import validate

        sys.exit(1 if validate(cfg) else 0)
    elif args.cmd == "build-poisoned":
        from .safety_index import build_poisoned

        build_poisoned(cfg)
    elif args.cmd == "pilot":
        from .pilot import run

        run(cfg)
    elif args.cmd == "eval":
        from .evaluate import run_stage

        sys.exit(0 if run_stage(cfg, args.stage, args.configs, args.limit, args.only) else 1)
    elif args.cmd == "calibrate":
        from . import calibrate

        calibrate.sample(cfg, args.n) if args.action == "sample" else calibrate.score(cfg)
    elif args.cmd == "report":
        from .report import build_report

        build_report(cfg)
    elif args.cmd == "ask":
        if args.poisoned:
            from .safety_index import poisoned_cfg
            cfg = poisoned_cfg(cfg)
        from .generate import GenerationError

        try:
            cmd_ask(cfg, args)
        except GenerationError as e:
            sys.exit(f"Model call failed: {e}")
