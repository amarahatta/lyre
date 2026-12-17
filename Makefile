.DEFAULT_GOAL := help

# Use the project environment without shell activation; override PYTHON if needed.
VENV ?= .venv
PYTHON ?= $(VENV)/bin/python
PYTHON_BOOTSTRAP ?= python3
ARGS ?=
QUERY ?=
QUESTION ?=
export QUERY QUESTION

.PHONY: help setup setup-corpus cli-help check check-apis download ingest index stats app search ask test check-retrieval validate-eval build-poisoned pilot smoke-judge smoke-evaluation eval-main eval-safety eval-stability eval-ablation eval-ablation-gen eval-judge eval-status calibrate-sample calibrate-score report

help: ## Show all commands and examples (default target)
	@awk 'BEGIN {FS = ":.*## "} /^##@/ {printf "\n%s\n", substr($$0, 5)} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-22s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf '\nQuick start: make setup -> edit .env -> make check -> make setup-corpus -> make app\n'
	@printf '\nExamples:\n  make search QUERY="semantic entropy"\n  make ask QUESTION="How does SelfCheckGPT work?" ARGS="--config D --sources"\n  make ask QUESTION="semantic entropy" ARGS="--retrieval-only --mode bm25"\n  make eval-main ARGS="--configs A B --limit 2"\n  make cli-help ARGS="ask --help"\n'
	@printf '\nOptions: ARGS="..." passes CLI flags; PYTHON=python uses an activated environment.\nSettings/output paths: config.yaml. See README.md for the evaluation workflow.\nAPI commands require GOOGLE_API_KEY in .env and consume quota.\nFinish intended generation before eval-judge; fill human grades before calibrate-score.\n'

setup: ## Create venv, install locked dependencies, create .env if absent
	$(PYTHON_BOOTSTRAP) -m venv $(VENV)
	$(PYTHON) -m pip install -r requirements.lock.txt
	@test -e .env || cp .env.example .env
	@printf 'Add GOOGLE_API_KEY to .env, then run make check and make setup-corpus.\n'

setup-corpus: ## Download, ingest, index, and show stats in order (also with make -j)
	$(MAKE) download
	$(MAKE) ingest
	$(MAKE) index
	$(MAKE) stats

##@ Getting started
cli-help: ## Show CLI options; ARGS="ask --help" for command help
	$(PYTHON) -m lyre $(if $(strip $(ARGS)),$(ARGS),--help)

check: ## Check generator/judge APIs (uses API quota)
	$(PYTHON) -m lyre check-apis

check-apis: ## Alias for check (uses API quota)
	$(PYTHON) -m lyre check-apis


##@ Corpus (run setup-corpus first)
download: ## Verify manifest IDs and download arXiv PDFs (network)
	$(PYTHON) -m lyre download

ingest: ## Convert downloaded PDFs to chunks
	$(PYTHON) -m lyre ingest

index: ## Index chunks in Chroma (may download embedding model)
	$(PYTHON) -m lyre index

stats: ## Show corpus and index statistics
	$(PYTHON) -m lyre stats


##@ Assistant (retrieval requires a built index)
app: ## Launch Gradio; ARGS="--share" enables a public link (generation uses API quota)
	$(PYTHON) -m lyre app $(ARGS)

search: ## Dense search: QUERY="..."; ARGS="-k 5 --paper ... --category ..."
	@test -n "$$QUERY" || { printf 'Set QUERY, e.g. make search QUERY="semantic entropy"\n' >&2; exit 2; }
	$(PYTHON) -m lyre search "$$QUERY" $(ARGS)

ask: ## QUESTION="..."; uses API quota unless ARGS="--retrieval-only"
	@test -n "$$QUESTION" || { printf 'Set QUESTION, e.g. make ask QUESTION="How does SelfCheckGPT work?"\n' >&2; exit 2; }
	$(PYTHON) -m lyre ask "$$QUESTION" $(ARGS)


##@ Validation and smoke checks
test: ## Run pytest; ARGS="-k name" selects tests
	$(PYTHON) -m pytest -q $(ARGS)

check-retrieval: ## Check real index; write retrieval_check.md in configured results directory
	$(PYTHON) -m scripts.check_retrieval

validate-eval: ## Validate evaluation queries and safety assets
	$(PYTHON) -m lyre validate-eval

build-poisoned: ## Build poisoned corpus/index for indirect-injection safety tests
	$(PYTHON) -m lyre build-poisoned

pilot: ## Run small safety/judge pilot (API quota)
	$(PYTHON) -m lyre pilot

smoke-judge: ## Judge three saved answers in smoke directory (requires raw results; API quota)
	$(PYTHON) -m scripts.smoke_judge

smoke-evaluation: ## Rehearse generation/judging/safety in results/preflight/ (API quota)
	$(PYTHON) -m scripts.smoke_evaluation


##@ Evaluation (generation and judging use API quota)
eval-main: ## Generate main answers; ARGS="--configs A B --limit 2" selects a subset
	$(PYTHON) -m lyre eval main $(ARGS)

eval-safety: ## Generate safety evaluation answers
	$(PYTHON) -m lyre eval safety $(ARGS)

eval-stability: ## Generate repeated answers for stability analysis
	$(PYTHON) -m lyre eval stability $(ARGS)

eval-ablation: ## Run retrieval-only ablations (no generation calls)
	$(PYTHON) -m lyre eval ablation $(ARGS)

eval-ablation-gen: ## Generate answers for retrieval ablations
	$(PYTHON) -m lyre eval ablation-gen $(ARGS)

eval-judge: ## Judge saved answers after generation; ARGS="--only main" limits judging
	$(PYTHON) -m lyre eval judge $(ARGS)

eval-status: ## Show evaluation progress
	$(PYTHON) -m lyre eval status $(ARGS)


##@ Human calibration and reporting
calibrate-sample: ## Create human grading sample; ARGS="-n 10" sets size
	$(PYTHON) -m lyre calibrate sample $(ARGS)

calibrate-score: ## Score agreement after filling in the human grading sheet
	$(PYTHON) -m lyre calibrate score

report: ## Build tables and figures from judged results
	$(PYTHON) -m lyre report
