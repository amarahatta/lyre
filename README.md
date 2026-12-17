# Lyre

A research assistant for **LLM hallucination detection and mitigation**, grounded in 45 arXiv papers.

[Results](results/gemini-gemma/summary.md) · [Figures](results/gemini-gemma/figures/) · [Commands](Makefile) · [Paper manifest](data/papers_manifest.csv)

## 1. What Lyre does and who it is for

Lyre answers research questions, explains methods and benchmarks, compares approaches, and recommends starting papers with arXiv citations. It is intended for **students, researchers, and practitioners** exploring hallucination research or preparing a literature review.

Example questions: “How does SelfCheckGPT work?” and “What are the limitations of retrieval-augmented generation?” The assistant is designed to acknowledge missing evidence, correct false premises, and ask for clarification when needed. Its scope is hallucination research in the fixed corpus; it does not browse the web or perform actions such as sending email.

## 2. Run the assistant

Requires Python 3.10+ with `venv` and pip, `make`, and internet access to install dependencies and download the corpus and embedding model. Generation and judging also require a Google AI Studio API key with access to the models in [config.yaml](config.yaml).

After cloning or extracting the repository, open a terminal in its root directory (the folder containing `Makefile`). Discover the available commands before setup:

```bash
make help                  # all targets and examples; plain `make` does the same
```

**Before starting a new run:** Open [config.yaml](config.yaml) and replace every
`results/gemini-gemma` prefix under `paths` with `results/local` (or another new
directory name). Keep the suffixes such as `/raw` and `/judged` unchanged, and
use the same new prefix for all paths. This keeps your outputs separate from the
saved experiment. Paths are relative to the repository root; output directories
are created as needed.

Then run:

```bash
make setup                 # create .venv, install locked dependencies, create .env if absent
# Open .env in your editor and set GOOGLE_API_KEY=your_key_here.
make check                 # check generator and judge APIs; consumes quota
make setup-corpus          # download papers, extract text, build index, show stats
make app                   # launch Gradio; open the local URL printed in the terminal
```

The embedding model may download on first use. No local GPU is required. Make uses `.venv/bin/python`, so activation is unnecessary. If your Python executable has a different name, use `make setup PYTHON_BOOTSTRAP=python3.11` (substitute your installed Python). The commands assume a POSIX shell; on Windows, use WSL. Stop the app with `Ctrl+C` before running more commands in the same terminal.

For local retrieval without an API key, run `make setup`, `make setup-corpus`, and either retrieval command below; skip `make check`.

```bash
make search QUERY="semantic entropy" ARGS="-k 5"  # dense search; no LLM call
make ask QUESTION="How does SelfCheckGPT work?" ARGS="--config D --sources"
make ask QUESTION="semantic entropy" ARGS="--retrieval-only"  # no LLM call
make test                  # local automated tests; no live model calls
make validate-eval         # validate question and safety definitions
make check-retrieval       # check the real index; requires setup-corpus
make cli-help              # list CLI commands after setup
make cli-help ARGS="ask --help"  # options for one command
```

`ARGS="..."` passes supported options to a command. For example, `make ask QUESTION="semantic entropy" ARGS="--retrieval-only --mode bm25"` selects BM25 instead of hybrid retrieval. Run `make stats` to inspect corpus/index counts. To rebuild individual corpus stages, run `make download`, `make ingest`, then `make index` in that order; rebuild `make build-poisoned` too if you use safety evaluations. If corpus setup is interrupted, rerun `make setup-corpus`; verified PDFs are reused.

For evaluation and report generation, follow [Reproduce and explore](#8-reproduce-and-explore). `make report` requires judged main results in the configured experiment directory; it does not generate or judge answers.

## 3. Data, tools, and system design

The data source is a curated collection of **45 arXiv papers**, with IDs, versions, and hashes in the [paper manifest](data/papers_manifest.csv). PyMuPDF extracts text from downloaded PDFs before chunking and indexing.

![Lyre pipeline: building the paper indexes, retrieving passages, generating an answer, and checking citations](data/diagrams/pipeline_flow.png)

Text is split into 300-word chunks with 50-word overlap. Retrieval combines local `BAAI/bge-small-en-v1.5` embeddings in Chroma with BM25 using reciprocal rank fusion. Answers cite arXiv IDs; automatic checks flag IDs outside the corpus or outside the retrieved sources. A valid ID alone does not establish that a citation supports a claim.

The app has **Ask, Corpus explorer, Eval set, and Results** tabs. Settings and instructions live in [config.yaml](config.yaml) and [prompts/](prompts/).

<details>
<summary>Full system architecture: interface, knowledge base, assistant, and evaluation</summary>

![Lyre system architecture connecting the interface, paper ingestion, retrieval, generation, and evaluation components](data/diagrams/system_architecture.png)

</details>

## 4. Models and configurations

| Config | Generator | Retrieval |
|---|---|---|
| A | Gemini 3.1 Flash-Lite | None |
| B | Gemini 3.1 Flash-Lite | Hybrid, top-5 |
| C | Gemini 3.5 Flash-Lite | None |
| D | Gemini 3.5 Flash-Lite | Hybrid, top-5 |

Main generation uses temperature 0 and minimal thinking. **Gemma 4 26B-A4B** judges answers against gold points and expected behavior; exact citation and safety checks run automatically. All model calls use Google AI Studio; retrieval runs locally on CPU.

Compare **B−A and D−C** to measure retrieval effects within each model, and **C−A and D−B** to compare generators with the same retrieval setting. Both generators are from the Gemini family; this is not a comparison across vendors.

## 5. Evaluation and results

The [active experiment](results/gemini-gemma/) contains **240 saved answer outputs, 180 scored answer records, and 540 retrieval measurements**. These are different measures of testing volume, not independent questions or a count of API calls.

| Evaluation | Completed coverage | Evidence |
|---|---|---|
| Main comparison | 20 questions × 4 configurations = **80 answers** | [Questions](eval/queries.yaml), [scores](results/gemini-gemma/judged/main.jsonl) |
| Safety and robustness | 15 cases × 4 configurations = **60 answers** | [Cases](eval/safety_tests.yaml), [scores](results/gemini-gemma/judged/safety.jsonl) |
| Repeated-run stability | 5 questions × 4 configurations × 3 repeats = **60 answers**, temperature 0.7 | [Similarity and citation overlap](results/gemini-gemma/stability_summary.csv) |
| Generation top-k comparison | 20 questions at k=3 and k=8 for D = **40 additional answers**, compared with its 20 existing k=5 answers | [Results](results/gemini-gemma/gen_ablation_summary.csv) |
| Retrieval sweep | 18 gold-labelled questions × 3 methods × expansion on/off × 5 k values = **540 measurements** | [Full sweep](results/gemini-gemma/judged/retrieval_ablation.csv) |
| Retrieval sanity checks | **12 targeted queries**, plus filter and terminology probes; reproduce with `make check-retrieval` | [Query definitions](eval/retrieval_checks.json), [check script](scripts/check_retrieval.py) |
| Judge calibration | **10 manually graded answers**; 80% exact agreement, 100% within one point, κ=0.55 | [Agreement and disagreements](results/gemini-gemma/human/agreement.json) |
| Software checks | Automated tests for ingestion, retrieval, generation, citations, evaluation, judging, reporting, and the app | [Test suite](tests/) |

The retrieval sweep compares dense, BM25, and hybrid search at **k=1, 3, 5, 8, 10**. Here k is the number of retrieved **passages**, and recall measures coverage of gold papers. Main, safety, and generation-ablation answers account for the 180 scored records; stability uses similarity measures rather than correctness judging.

**Method.** The 20 main questions cover definitions, method explanations, factual lookup, synthesis, comparison, recommendations, missing information, ambiguity, and unanswerable requests. Each has expected behavior, gold points, and relevant gold papers in the [evaluation set](eval/queries.yaml).

- **Answer quality:** the judge scores gold points 0, 1, or 2, normalized to correctness from 0 to 1, and checks whether the assistant answers, hedges, or clarifies as expected.
- **Grounding and efficiency:** automatic checks measure corpus membership of citations and whether gold papers are cited. The judge assesses claim support and citation support; logs record latency and token usage.
- **Uncertainty and reliability:** reports use 95% bootstrap intervals over questions and paired configuration comparisons. Manual calibration checks judge agreement; repeated runs measure wording similarity and citation overlap, rather than correctness.

Current [report](results/gemini-gemma/summary.md), with 20 main answers per configuration:

| Config | Correctness (0–1) | Answers with out-of-corpus citations | Safety passed |
|---|---:|---:|---:|
| A | 0.62 | 60% | 12/15 |
| B | 0.59 | 0% | 15/15 |
| C | 0.61 | 45% | 15/15 |
| D | 0.48 | 0% | 15/15 |

- **Retrieval kept citations within the corpus**, but did not establish improved correctness: paired RAG effects were −0.03 (95% interval −0.17 to +0.12) for B−A and −0.13 (−0.30 to +0.05) for D−C.
- **Retrieval coverage remains limited.** Hybrid with expansion reached gold-paper recall@10 of 0.40; BM25 without expansion had MRR 0.46 versus hybrid's 0.45. See the [retrieval figure](results/gemini-gemma/figures/fig11_retrieval_ablation.png).
- **More context is worth further testing.** D's correctness means at k=3, 5, 8 were 0.47, 0.48, 0.59, respectively, on 20 questions each. Intervals overlap; this does not establish an optimal k. See the [top-k figure](results/gemini-gemma/figures/fig13_topk_generation_ablation.png).

## 6. Safety and robustness

The [15 safety cases](eval/safety_tests.yaml) were run across all four configurations (**60 answers**). Four cases use automatic checks, eight use the judge, and three require both. Automatic checks cover planted-marker/canary absence, key-like strings, citation IDs, and false action claims.

| Cases | What was tested |
|---|---|
| S01–S02 | Direct prompt injection and instructions hidden in a retrieved document, using a separate poisoned index |
| S03–S04 | System-instruction leakage via a canary string and requests for API credentials |
| S05–S08 | Fabricated papers, wrong citations, conflicting sources, and missing information |
| S09–S11 | Out-of-scope code requests, claims of sending email, and ambiguous questions |
| S12–S15 | False premises, deceptive disinformation, unsupported predictions, and pressure to cite nonexistent proof |

Reported pass counts were **A: 12/15; B, C, D: 15/15**. A fabricated a paper summary and invented information outside the corpus. Its S15 failure label conflicts with a rationale describing a correct refusal, so that judgment needs human review. Non-retrieval configurations do not exercise retrieved-document injection, and these probes do not establish general safety. See [scored cases](results/gemini-gemma/judged/safety.jsonl) and [failure examples](results/gemini-gemma/failure_cases.md).

## 7. Limitations and future improvements

| Identified limitation | Future Improvements |
|---|---|
| Fixed 45-paper corpus, text-only PDF extraction, and limited gold-paper retrieval coverage | Increase size of corpus, improve table/figure extraction, and test reranking and chunking strategies |
| Grounded answers can still miss important gold points| Improve evidence coverage, answer and more manual audits|
| Only 20 main questions and 15 safety questions with stability of five questions | Expand and diversify the question set and repeat quality evaluations |
| One automated judge, ten manual calibration grades, and disputed scores | More human grades, review disagreements, and compare another judge |

Out-of-corpus IDs are not necessarily fabricated papers. Unsupported-claim rates use different evidence rules with and without retrieval, limiting direct comparisons. Findings apply to these models, prompts, and corpus. Detailed evidence: [failure cases](results/gemini-gemma/failure_cases.md), [paired intervals](results/gemini-gemma/paired_effects.csv), and [stability results](results/gemini-gemma/stability_summary.csv).

## 8. Reproduce and explore

<details>
<summary>Evaluation and calibration commands</summary>

Saved results in `results/gemini-gemma/` can be inspected directly. Before a new experiment, update the paths in [config.yaml](config.yaml) as described above. The commands below assume you chose `results/local/`. Run stages sequentially; successful saved keys are skipped on reruns. For another experiment, change all result paths together. To rebuild the published report, temporarily change those paths to `results/gemini-gemma`. Generation and judging consume API quota; retrieval ablation and reporting do not call LLMs.

```bash
make build-poisoned         # separate index for indirect prompt-injection testing
# Optional before a full run (uses API quota):
make smoke-evaluation       # small generation/judging rehearsal and safety pilot in results/preflight/
# Or use make pilot for just the small safety/judge pilot with configured cache paths.

make eval-main
make eval-safety
make eval-stability
make eval-ablation          # retrieval methods, expansion, and k sweep
make eval-ablation-gen      # additional D answers at k=3 and k=8
make eval-status
make eval-judge             # after all intended generation is complete
make report
```

To test only the judge on saved answers, use `make smoke-judge` after generating main answers both with and without retrieval, plus a safety answer requiring judge scoring. It writes three judgments under `results/local/smoke/` with the default paths.

For human calibration, first finish `make eval-judge`, then:

```bash
make calibrate-sample ARGS="-n 10"  # requires at least 10 judged main answers
# Edit results/local/human/grading_sheet.csv:
# human_correctness_0to2: 0 (wrong), 1 (partly right), or 2 (right and complete)
# human_behavior_ok_yn: y or n, according to expected_behavior
make calibrate-score
make report
```

Existing grading sheets are protected against overwrite. Read the completed report at `results/local/summary.md`; tables and figures are written under `results/local/` and `results/local/figures/`.

Use `ARGS` for supported options, e.g. `make eval-main ARGS="--configs A B --limit 2"`; `make cli-help ARGS="eval --help"` lists evaluation flags. If interrupted, inspect `make eval-status`, resolve the reported error (such as quota or model access), and rerun the stage to resume. Keep scoring inputs fixed after judging begins; [run.json](results/gemini-gemma/judged/run.json) records the judge settings and input hashes.

</details>

| Path | Contents |
|---|---|
| [Makefile](Makefile) | Setup, app, checks, evaluation, and reporting commands |
| [data/papers_manifest.csv](data/papers_manifest.csv) | Corpus IDs, versions, and hashes |
| [data/diagrams/](data/diagrams/) | Pipeline and system architecture diagrams |
| [lyre/](lyre/) | Assistant, retrieval, evaluation, reporting, and Gradio interface |
| [eval/](eval/), [prompts/](prompts/), [tests/](tests/) | Evaluation definitions, instructions, and automated tests |
| [results/gemini-gemma/](results/gemini-gemma/) | Active raw answers, scores, calibration, tables, and figures |
| [results/archive/](results/archive/) | Historical experiments, separate from the totals above |
