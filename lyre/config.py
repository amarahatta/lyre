from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def p(cfg, key):
    """Absolute path for a key under `paths:` in config.yaml."""
    return ROOT / cfg["paths"][key]
