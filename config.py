"""Resolve config and artifact locations independently of the current directory."""
from pathlib import Path
import os
import yaml

ROOT = Path(__file__).resolve().parent

def load_config(path=None):
    with Path(path or ROOT / "config.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)

def artifact_dir(cfg):
    location = Path(os.environ.get("SENTINEL_ARTIFACT_DIR", cfg["paths"]["artifact_dir"]))
    return location if location.is_absolute() else ROOT / location
