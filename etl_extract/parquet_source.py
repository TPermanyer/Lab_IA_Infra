"""Fuentes cuyas imágenes vienen dentro de archivos Parquet (OpenFake y Defactify).

Se leen los Parquet y no la API del visor de Hugging Face porque esa API
recomprime las imágenes a JPEG, lo que falsearía el análisis de formatos.
Solo se descargan los bloques necesarios (~100 MB cada uno), no el dataset entero.
"""

import hashlib
import logging
import random

import httpx
import pyarrow.parquet as pq

from etl_extract.bronze import Snapshot
from etl_extract.remote import ExtractError, hf_url, open_remote

log = logging.getLogger(__name__)


def extension(data: bytes) -> str:
    """El nombre original a veces miente (hay PNG llamados .jpg): se miran los bytes."""
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return "bin"


def matches(row: dict, where: dict) -> bool:
    # Sin distinguir mayúsculas: en OpenFake el tipo aparece como "base" y como "Base".
    return all(str(row.get(col)).lower() == str(value).lower() for col, value in where.items())


def extract(client: httpx.Client, config: dict, snapshot: Snapshot) -> None:
    quotas = config["quotas"]

    def missing() -> dict[str, int]:
        return {q["name"]: q["n"] - snapshot.counts[q["name"]] for q in quotas
                if snapshot.counts[q["name"]] < q["n"]}

    # Se lee un bloque al azar de cada archivo, por turnos, hasta completar las cuotas.
    rng = random.Random(config["seed"])
    order = list(range(config["n_files"]))
    rng.shuffle(order)
    used: set[tuple[int, int]] = set()
    for step in range(config["max_blocks"]):
        if not missing():
            return
        number = order[step % len(order)]
        path = config["files"].format(number)
        url = hf_url(config["repo"], config["revision"], path)
        parquet = pq.ParquetFile(open_remote(client, url))
        free = [g for g in range(parquet.num_row_groups) if (number, g) not in used]
        if not free:
            continue
        group = rng.choice(free)
        used.add((number, group))
        _read_group(parquet, group, url, f"{path}#{group}", config, snapshot)
        log.info("%s: %s, bloque %d; faltan %s", snapshot.source, path, group, missing() or "0")
    if missing():
        raise ExtractError(f"{snapshot.source}: no se han completado las cuotas, faltan {missing()}")


def _read_group(parquet: pq.ParquetFile, group: int, url: str, block: str, config: dict,
                snapshot: Snapshot) -> None:
    image_col, sha_col, id_col = config["image_column"], config.get("sha256_column"), config.get("id_column")
    for i, row in enumerate(parquet.read_row_group(group).to_pylist()):
        quota = next((q for q in config["quotas"] if matches(row, q["where"])), None)
        if quota is None or snapshot.counts[quota["name"]] >= quota["n"]:
            continue
        image = row.pop(image_col)
        data = image["bytes"]
        record_id = row[id_col] if id_col else f"{block.rsplit('/', 1)[-1].replace('.parquet#', '_b')}_{i}"
        if sha_col and hashlib.sha256(data).hexdigest() != row[sha_col]:
            snapshot.failed += 1
            log.warning("%s: la huella no coincide en %s", snapshot.source, record_id)
            continue
        snapshot.add(quota["name"], f"{record_id}.{extension(data)}", data, {
            "source_url": url, "source_block": block, "source_row": i,
            "original_path": image.get("path"), **row,
        })
