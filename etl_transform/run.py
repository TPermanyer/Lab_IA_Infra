"""Etapa Transform: Bronze -> Silver -> Gold. No descarga nada."""

import logging
from pathlib import Path

import yaml

from etl_transform import gold, silver

log = logging.getLogger(__name__)


def run(config_path: Path, bronze_dir: Path, silver_dir: Path, gold_dir: Path) -> dict:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    silver_summary = silver.build(bronze_dir, silver_dir, cfg)
    gold_summary = gold.build(silver_dir, gold_dir)
    log.info("transform: Gold en %s: %s", gold_dir,
             {name: t["rows"] for name, t in gold_summary["tables"].items()})
    return {"silver": silver_summary, "gold": gold_summary}
