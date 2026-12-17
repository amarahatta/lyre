"""Identify judging inputs without copying source code or credentials."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone

from .config import ROOT, p


def file_record(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
            if path.exists() else None}


def inputs(cfg):
    return {"model": cfg["models"]["judge"], "settings": cfg["judge"],
            "prompts": {k: file_record(p(cfg, k)) for k in ("prompt_judge_main", "prompt_judge_safety")},
            "assets": {k: file_record(p(cfg, k)) for k in ("queries", "safety_tests", "manifest")},
            "raw": {n: file_record(p(cfg, "raw_dir") / f"{n}.jsonl")
                    for n in ("main", "safety", "stability", "ablation_gen")}}



def scoring_inputs(value):
    """Pacing and retired budget controls do not affect the scoring rubric."""
    operational = {"ledger_path", "daily_token_limit", "daily_safety_margin",
                   "tpm_limit", "min_interval_seconds", "retries"}
    return {**value, "settings": {k: v for k, v in value["settings"].items()
                                   if k not in operational}}


def ensure_run(cfg):
    directory = p(cfg, "judged_dir")
    record = directory / "run.json"
    current = inputs(cfg)
    message = "Judging inputs differ or scores lack a run record; use a fresh judgment destination."
    if record.exists():
        if scoring_inputs(json.loads(record.read_text())["inputs"]) != scoring_inputs(current):
            raise ValueError(message)
        return
    if any(f.stat().st_size for f in directory.glob("*.jsonl")):
        raise ValueError(message)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True))
    directory.mkdir(parents=True, exist_ok=True)
    with record.open("x") as f:
        json.dump({"inputs": current, "git_commit": commit, "git_dirty": dirty,
                   "created_at": datetime.now(timezone.utc).isoformat()}, f, indent=2)
