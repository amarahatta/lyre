"""Append each question asked in the app to results/peer/log.jsonl, so peer testing leaves evidence."""
import json
import time

from .config import p


def log_query(cfg, config_key, question, result):
    if not cfg.get("peer_testing", {}).get("log", False):
        return
    path = p(cfg, "peer_dir") / "log.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "config": config_key, "question": question,
           "answer": result["answer"], "weak_retrieval": bool(result["retrieval"] and result["retrieval"]["weak"]),
           "invalid_citations": result["citations"]["invalid"]}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
