"""Etapa Load: Silver y Gold -> PostgreSQL. No descarga ni transforma nada."""

import logging
from pathlib import Path

from etl_load import db, load

log = logging.getLogger(__name__)


def run(silver_dir: Path, gold_dir: Path, conninfo: str | None = None) -> dict:
    summary = load.load(silver_dir, gold_dir, conninfo or db.conninfo_from_env())
    changed = {t: c for t, c in summary["tables"].items() if c["inserted"] or c["updated"] or c["deleted"]}
    log.info("load: carga %d en %s terminada; %s", summary["run_id"], summary["database"],
             f"tablas con cambios: {list(changed)}" if changed else "ningún cambio (ya estaba al día)")
    return summary
