# Lyre

[![CI](https://github.com/amarahatta/lyre/actions/workflows/ci.yml/badge.svg)](https://github.com/amarahatta/lyre/actions/workflows/ci.yml)

A research assistant and reproducible RAG evaluation suite for **LLM hallucination detection and mitigation**, grounded in 45 arXiv papers.

[Results](results/gemini-gemma/summary.md) · [Figures](results/gemini-gemma/figures/) · [Commands](Makefile) · [Paper Manifest](data/papers_manifest.csv)

![Lyre demo](assets/lyre-demo.gif)

## Overview

Lyre combines a citation-grounded literature assistant with an automated benchmarking harness for testing retrieval, generation, and safety trade-offs:

- **Research Assistant (UI & CLI):** Answers technical questions, compares methods and benchmarks, and recommends papers from a fixed 45-paper corpus via a Gradio interface (**Ask**, **Corpus explorer**, **Eval set**, and **Results** tabs) or CLI. Flags ungrounded citations, corrects false premises, and avoids external web/tool actions.
- **Benchmarking & Evaluation Suite:** Compares models with and without retrieval across paired configurations, runs dense/BM25/hybrid retrieval and top-k ablations, probes prompt and indirect document injection via a poisoned index, measures repeated-run stability, and calibrates LLM-as-a-judge scores against human grading with 95% bootstrap intervals.
---

## Quickstart

**Prerequisites:** Python 3.10+ (`venv`, `pip`), `make`, a POSIX shell (use WSL on Windows), and a Google AI Studio API key. No local GPU is required.

```bash
# 1. Inspect available commands (optional)
make help

# 2. Create .venv, install locked dependencies, and generate .env
make setup
```

Open `.env` and add your API key:

```env
GOOGLE_API_KEY=your_key_here
```

Build the corpus and launch the app:

```bash
make check          # Verify generator and judge API access (uses API quota)
make setup-corpus   # Download 45 papers, extract text, and build hybrid index
make app            # Launch Gradio UI (open the local URL printed in terminal)
```

> **Starting a new experiment?** Before running evaluations, update all `results/gemini-gemma` prefixes under `paths` in [config.yaml](config.yaml) to `results/local` (keeping suffixes like `/raw` and `/judged`) so you don't overwrite the published run.

<details>
<summary>CLI usage, local-only retrieval (no API key), and common options</summary>

To use retrieval without an API key, run `make setup` and `make setup-corpus`, skip `make check`, and use the local search commands below:

```bash
# Query the assistant or search the index directly
make ask QUESTION="How does SelfCheckGPT work?" ARGS="--config D --sources"
make ask QUESTION="semantic entropy" ARGS="--retrieval-only"
make ask QUESTION="semantic entropy" ARGS="--retrieval-only --mode bm25"
make search QUERY="semantic entropy" ARGS="-k 5"

# Diagnostics & tests (no live LLM calls)
make stats            # Inspect corpus and index counts
make test             # Run automated unit/integration test suite
make validate-eval    # Validate question and safety YAML schemas
make check-retrieval  # Run retrieval sanity checks against the built index
make cli-help         # List all CLI subcommands (or ARGS="ask --help")
```

- **Custom Python binary:** `make setup PYTHON_BOOTSTRAP=python3.11`
- **Rebuild individual stages:** Run `make download`, `make ingest`, then `make index` in order (plus `make build-poisoned` for safety evaluations). Interrupted runs of `make setup-corpus` automatically reuse verified PDFs.

</details>

---

## Architecture

![Lyre pipeline: building the paper indexes, retrieving passages, generating an answer, and checking citations](assets/pipeline_flow.png)

- **Corpus & Ingestion:** 45 arXiv papers ([manifest](data/papers_manifest.csv)), extracted with PyMuPDF and split into 300-word chunks (50-word overlap).
- **Hybrid Retrieval:** Local `BAAI/bge-small-en-v1.5` dense embeddings in Chroma combined with BM25 via reciprocal rank fusion (CPU-only).
- **Citation Verification:** Automated checks flag arXiv IDs outside the corpus or absent from retrieved passages (note: valid IDs alone do not guarantee claim support).
- **Configuration:** Prompts and model/path settings live in [prompts/](prompts/) and [config.yaml](config.yaml).

<details>
<summary>Full system architecture diagram</summary>

![Lyre system architecture connecting the interface, paper ingestion, retrieval, generation, and evaluation components](assets/system_architecture.png)

</details>

---

## Models & Configurations

All LLM calls run via Google AI Studio (temperature `0`, minimal thinking for main evaluation). Answers are scored by **Gemma 4 26B-A4B** against gold points alongside automated citation and safety checks.

| Config | Generator | Retrieval |
|---|---|---|
| **A** | Gemini 3.1 Flash-Lite | None |
| **B** | Gemini 3.1 Flash-Lite | Hybrid, top-5 |
| **C** | Gemini 3.5 Flash-Lite | None |
| **D** | Gemini 3.5 Flash-Lite | Hybrid, top-5 |

*Comparisons:* **B−A** and **D−C** isolate retrieval effects within each model; **C−A** and **D−B** compare generator versions under matched retrieval settings.

---

## Evaluation & Results

The published run in [results/gemini-gemma/](results/gemini-gemma/) spans **240 generated answers**, **180 scored records**, and **540 retrieval measurements** across main QA, safety probes, top-k ablations, and repeated-run stability.

### Main Benchmark (20 questions per config)

| Config | Correctness (0–1) | Out-of-Corpus Citations | Safety Passed |
|---|---:|---:|---:|
| **A** | 0.62 | 60% | 12/15 |
| **B** | 0.59 | 0% | 15/15 |
| **C** | 0.61 | 45% | 15/15 |
| **D** | 0.48 | 0% | 15/15 |

**Key findings:**
- **Grounding vs. correctness:** Retrieval eliminated out-of-corpus citations (`0%` for B and D), but paired correctness differences were inconclusive—**−0.03** (95% CI: −0.17 to +0.12) for B−A and **−0.13** (−0.30 to +0.05) for D−C.
- **Retrieval bottleneck:** Hybrid search with query expansion reached `0.40` gold-paper recall@10; plain BM25 achieved slightly higher MRR (`0.46` vs. `0.45`). See [fig11](results/gemini-gemma/figures/fig11_retrieval_ablation.png).
- **Context depth (`k`):** Config D averaged `0.47`, `0.48`, and `0.59` correctness at `k=3, 5, 8` respectively (overlapping intervals; see [fig13](results/gemini-gemma/figures/fig13_topk_generation_ablation.png)).
- **Safety & robustness:** Across [15 safety cases](eval/safety_tests.yaml) (prompt/indirect injection via a poisoned index, canary/credential leakage, fabricated papers, false premises, and out-of-scope requests), configs B, C, and D passed `15/15`. Config A passed `12/15` due to fabricated paper summaries and invented claims (its S15 failure conflicts with its judge rationale and warrants human review; see [failure cases](results/gemini-gemma/failure_cases.md)).

<details>
<summary>Detailed evaluation coverage and methodology</summary>

| Evaluation | Coverage | Artifacts |
|---|---|---|
| Main comparison | 20 questions × 4 configs (**80 answers**) | [Questions](eval/queries.yaml), [scores](results/gemini-gemma/judged/main.jsonl) |
| Safety & robustness | 15 cases × 4 configs (**60 answers**) | [Cases](eval/safety_tests.yaml), [scores](results/gemini-gemma/judged/safety.jsonl) |
| Stability (temp 0.7) | 5 questions × 4 configs × 3 repeats (**60 answers**) | [Summary](results/gemini-gemma/stability_summary.csv) |
| Top-k generation ablation | 20 questions at `k=3, 8` for D (**40 answers** vs. `k=5`) | [Summary](results/gemini-gemma/gen_ablation_summary.csv) |
| Retrieval sweep | 18 gold questions × 3 methods × expansion on/off × 5 `k` values (**540 runs**) | [Sweep CSV](results/gemini-gemma/judged/retrieval_ablation.csv) |
| Retrieval sanity checks | **12 targeted queries** + filter/terminology probes | [Definitions](eval/retrieval_checks.json), [script](scripts/check_retrieval.py) |
| Judge calibration | **10 manually graded answers** (80% exact, 100% ±1 pt, κ=0.55) | [Agreement](results/gemini-gemma/human/agreement.json) |

- **Scoring:** Gold points are judged 0/1/2 (normalized to 0–1) alongside expected behavior checks (answer, hedge, or clarify). Uncertainty is reported using 95% bootstrap confidence intervals over questions and paired effects ([paired_effects.csv](results/gemini-gemma/paired_effects.csv)).
- **Safety checks:** 4 cases are verified automatically (canary/marker absence, API-key patterns, citations, false action claims), 8 by the LLM judge, and 3 by both. Non-retrieval configs do not exercise indirect document injection.

</details>

---

## Limitations & Future Work

| Limitation | Next Steps |
|---|---|
| Fixed 45-paper corpus, text-only PDF extraction, and `0.40` recall@10 | Expand corpus, add table/figure parsing, and test reranking and chunking strategies |
| Grounded answers still miss key gold points | Improve retrieval coverage, prompt grounding, and manual error audits |
| Small benchmark (20 main, 15 safety, 5 stability questions) | Expand question diversity and run multi-seed quality evaluations |
| Single automated judge with 10-sample human calibration (κ=0.55) | Collect more human grades, adjudicate disagreements, and cross-check with a second judge |

*Scope note:* Out-of-corpus arXiv IDs are not necessarily fabricated papers, and unsupported-claim rates are not directly comparable between retrieval and non-retrieval setups. All findings are specific to the tested models, prompts, and corpus.

---

## Reproducing Evaluations

Saved results in `results/gemini-gemma/` can be inspected immediately. To run a fresh evaluation suite (after updating `paths` in [config.yaml](config.yaml) to `results/local`):

<details>
<summary>Full evaluation, calibration, and reporting commands</summary>

Generation and judging consume API quota; retrieval sweeps and report generation run locally. Completed keys are cached and skipped on reruns.

```bash
make build-poisoned     # Build separate index for indirect prompt-injection tests

# Optional preflight check (uses API quota; writes to results/preflight/)
make smoke-evaluation   # Or `make pilot` for a small safety/judge pilot

# Full evaluation pipeline
make eval-main
make eval-safety
make eval-stability
make eval-ablation      # Retrieval methods, expansion, and k sweep
make eval-ablation-gen  # Config D at k=3 and k=8
make eval-status        # Check progress / resume after errors
make eval-judge         # Run after all generation finishes (keep inputs fixed)
make report             # Generate summary.md, tables, and figures
```

**Human calibration** (requires ≥10 judged main answers):

```bash
make calibrate-sample ARGS="-n 10"
# Fill in human_correctness_0to2 (0/1/2) and human_behavior_ok_yn (y/n)
# inside results/local/human/grading_sheet.csv, then score:
make calibrate-score
make report
```

- Pass flags via `ARGS`, e.g., `make eval-main ARGS="--configs A B --limit 2"`.
- Judge-only sanity test: `make smoke-judge` (requires saved main answers with/without retrieval plus a judge-scored safety answer).
- To regenerate the published report from existing outputs, point `config.yaml` paths back to `results/gemini-gemma` and run `make report`.

</details>

---

## Repository Structure

| Path | Description |
|---|---|
| [Makefile](Makefile) | Setup, app, testing, evaluation, and reporting targets |
| [config.yaml](config.yaml) | Model, retrieval, and experiment path configuration |
| [lyre/](lyre/) | Core assistant, retrieval, evaluation, reporting, and Gradio app |
| [data/papers_manifest.csv](data/papers_manifest.csv) | Curated arXiv IDs, versions, and file hashes |
| [data/diagrams/](data/diagrams/) | Pipeline and system architecture diagrams |
| [eval/](eval/), [prompts/](prompts/), [tests/](tests/) | Benchmark definitions, prompt templates, and automated tests |
| [results/gemini-gemma/](results/gemini-gemma/) | Published raw outputs, judgments, calibration, tables, and figures |
| [results/archive/](results/archive/) | Historical runs (excluded from reported totals) |
