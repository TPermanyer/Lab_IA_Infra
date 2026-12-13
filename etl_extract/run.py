"""Etapa Extract: descarga cada fuente y la guarda en Bronze."""

import logging
from pathlib import Path

import yaml

from etl_extract import parquet_source
from etl_extract.bronze import Snapshot, find_snapshot
from etl_extract.remote import make_client

log = logging.getLogger(__name__)

SOURCES = {"openfake": parquet_source.extract, "defactify": parquet_source.extract}


def run(config_path: Path, bronze_dir: Path, force: bool = False, only: str | None = None) -> list[Path]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    results = []
    with make_client() as client:
        for name, extract in SOURCES.items():
            if only and name != only:
                continue
            existing = find_snapshot(bronze_dir, name, config[name])
            if existing and not force:
                log.info("%s: ya descargado en %s, no se repite", name, existing)
                results.append(existing)
                continue
            log.info("%s: descargando de %s", name, config[name]["repo"])
            snapshot = Snapshot(bronze_dir, name, config[name])
            extract(client, config[name], snapshot)
            path = snapshot.finish()
            log.info("%s: %d imágenes guardadas en %s (%d fallidas) %s", name,
                     snapshot.counts.total(), path, snapshot.failed, dict(snapshot.counts))
            results.append(path)
    return results
