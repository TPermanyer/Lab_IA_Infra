"""Capa Bronze: guarda lo descargado tal como llega, en carpetas con fecha.

    data/bronze/<fuente>/<fecha>/
        images/<grupo>/<archivo>     bytes originales, sin modificar
        metadata_<fecha>.jsonl       una línea por imagen
        manifest_<fecha>.json        de dónde, cuándo, cuántas y con qué configuración

Se escribe en `<fecha>.partial` y se renombra al terminar, así que una carpeta
sin `.partial` siempre está completa. Nunca se modifica una ya terminada.
"""

import hashlib
import json
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path


def fingerprint(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def find_snapshot(root: Path, source: str, config: dict) -> Path | None:
    """Última descarga completa hecha con esta misma configuración, si existe."""
    for manifest in sorted((root / source).glob("*/manifest_*.json"), reverse=True):
        if manifest.parent.suffix == ".partial":
            continue
        if json.loads(manifest.read_text())["config_fingerprint"] == fingerprint(config):
            return manifest.parent
    return None


class Snapshot:
    def __init__(self, root: Path, source: str, config: dict):
        self._started = datetime.now(UTC)
        name = self._started.strftime("%Y-%m-%d")
        if (root / source / name).exists():
            name = self._started.strftime("%Y-%m-%dT%H%M%S")
        self.source = source
        self.final_dir = root / source / name
        self.counts: Counter[str] = Counter()
        self.failed = 0
        self._config = config
        self._dir = self.final_dir.with_name(name + ".partial")
        self._records: list[dict] = []
        shutil.rmtree(self._dir, ignore_errors=True)
        self._dir.mkdir(parents=True)

    def add(self, group: str, filename: str, data: bytes, metadata: dict) -> None:
        # Los nombres vienen de fuera: se quita cualquier ruta que traigan.
        path = Path("images") / Path(group).name / Path(filename).name
        target = self._dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as fh:  # "x": falla antes que sobrescribir
            fh.write(data)
        self._records.append({
            **metadata,
            "bronze_path": path.as_posix(),
            "bronze_sha256": hashlib.sha256(data).hexdigest(),
            "bronze_bytes": len(data),
        })
        self.counts[group] += 1

    def finish(self) -> Path:
        name = self.final_dir.name
        with (self._dir / f"metadata_{name}.jsonl").open("w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in self._records)
        manifest = {
            "source": self.source,
            "started_at": self._started.isoformat(),
            "finished_at": datetime.now(UTC).isoformat(),
            "records": len(self._records),
            "failed": self.failed,
            "counts": dict(self.counts),
            "config": self._config,
            "config_fingerprint": fingerprint(self._config),
        }
        (self._dir / f"manifest_{name}.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        self._dir.rename(self.final_dir)
        return self.final_dir
