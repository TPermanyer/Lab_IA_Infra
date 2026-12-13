"""Capa Silver: Bronze limpio, validado, sin duplicados y anonimizado.

    data/silver/
        images.parquet       una fila por imagen (esquema SILVER_SCHEMA, versión SCHEMA_VERSION)
        images/<id[:2]>/<id>.jpg   imagen normalizada (RGB, size x size, JPEG, sin EXIF)
        rejected.jsonl       lo que no ha llegado a Silver y por qué
        manifest.json        de qué Bronze sale, con qué código y configuración, recuentos

Silver se reconstruye entero en cada ejecución a partir de Bronze: es
determinista, así que ejecutar dos veces da el mismo resultado (idempotente).
Se escribe en una carpeta temporal y se cambia al final: si algo falla a medias,
el Silver anterior queda intacto.
"""

import hashlib
import json
import logging
import shutil
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from etl_transform import images, text
from etl_transform.sources import ADAPTERS, Filtered, Invalid, model_family

log = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"

SILVER_SCHEMA = pa.schema([
    pa.field("image_id", pa.string(), nullable=False),        # SHA-256 de los bytes originales
    pa.field("source", pa.string(), nullable=False),
    pa.field("source_record_id", pa.string(), nullable=False),
    pa.field("label", pa.string(), nullable=False),           # real | fake
    pa.field("is_ai", pa.bool_(), nullable=False),
    pa.field("model", pa.string(), nullable=False),           # generador, o dataset de origen si es real
    pa.field("model_family", pa.string(), nullable=False),
    pa.field("release_date", pa.string()),                    # YYYY-MM (solo OpenFake)
    pa.field("caption", pa.string()),                         # limpio y anonimizado; None si no es inglés
    pa.field("caption_kind", pa.string(), nullable=False),
    pa.field("caption_lang", pa.string()),
    pa.field("caption_words", pa.int32(), nullable=False),
    pa.field("caption_masked", pa.int32(), nullable=False),   # URLs, correos y @usuarios enmascarados
    pa.field("format", pa.string(), nullable=False),          # del archivo original: jpg | png | webp
    pa.field("width", pa.int32(), nullable=False),
    pa.field("height", pa.int32(), nullable=False),
    pa.field("megapixels", pa.float64(), nullable=False),
    pa.field("aspect_ratio", pa.float64(), nullable=False),
    pa.field("file_bytes", pa.int64(), nullable=False),
    pa.field("bits_per_pixel", pa.float64(), nullable=False),
    pa.field("color_mode", pa.string(), nullable=False),
    pa.field("has_alpha", pa.bool_(), nullable=False),
    pa.field("jpeg_quality", pa.int32()),
    pa.field("has_exif", pa.bool_(), nullable=False),
    pa.field("has_gps", pa.bool_(), nullable=False),
    pa.field("has_camera_info", pa.bool_(), nullable=False),
    pa.field("brightness", pa.float64(), nullable=False),     # 0-1, sobre la imagen normalizada
    pa.field("saturation", pa.float64(), nullable=False),     # 0-1
    pa.field("sharpness", pa.float64(), nullable=False),      # varianza del laplaciano
    pa.field("dhash", pa.string(), nullable=False),
    pa.field("near_duplicate_of", pa.string()),
    pa.field("silver_path", pa.string(), nullable=False),
    pa.field("bronze_snapshot", pa.string(), nullable=False),
    pa.field("bronze_path", pa.string(), nullable=False),
], metadata={"schema_version": SCHEMA_VERSION})


class TransformError(Exception):
    """Fallo que detiene la transformación, con un mensaje claro."""


def latest_snapshots(bronze_dir: Path) -> dict[str, Path]:
    """La última descarga completa (sin `.partial`) de cada fuente conocida."""
    found = {}
    for source in sorted(ADAPTERS):
        done = [d for d in (bronze_dir / source).glob("*")
                if d.is_dir() and d.suffix != ".partial" and list(d.glob("manifest_*.json"))]
        if done:
            found[source] = max(done, key=lambda d: d.name)
    return found


def read_bronze(snapshot: Path) -> list[dict]:
    lines = (snapshot / f"metadata_{snapshot.name}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def code_version() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent, check=True).stdout.strip() or None
    except Exception:
        return None


class Rejections:
    def __init__(self):
        self.rows: list[dict] = []
        self.counts: Counter[tuple[str, str]] = Counter()

    def add(self, kind: str, reason: str, source: str, record: dict) -> None:
        self.rows.append({"kind": kind, "reason": reason, "source": source,
                          "source_record_id": record.get("row_id") or record.get("source_record_id"),
                          "bronze_path": record.get("bronze_path")})
        self.counts[(kind, reason.split(":")[0])] += 1


def process_record(record: dict, source: str, snapshot: Path, cfg: dict, out_dir: Path) -> dict:
    """Bronze -> fila de Silver. Lanza Filtered o Invalid si no puede llegar a Silver."""
    row = ADAPTERS[source](record, cfg["sources"][source])

    path = snapshot / record["bronze_path"]
    if not path.is_file():
        raise Invalid("imagen_no_encontrada")
    data = path.read_bytes()
    image_id = hashlib.sha256(data).hexdigest()
    if image_id != record.get("bronze_sha256"):
        raise Invalid("imagen_modificada_en_bronze")

    try:
        img = images.open_image(data, cfg["image"])
    except images.ImageError as exc:
        raise Invalid(str(exc)) from exc
    features = images.describe(img, len(data))
    norm = images.normalize(img, cfg["image"]["size"])

    silver_path = f"images/{image_id[:2]}/{image_id}.jpg"
    target = out_dir / silver_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(images.encode(norm, cfg["image"]["jpeg_quality"]))

    caption, masked = text.clean(row.pop("caption"))
    lang = text.language(caption)
    if lang == "other":  # solo analizamos texto en inglés; la imagen sí se queda
        caption = None
    return {
        "image_id": image_id,
        "source": source,
        **row,
        "is_ai": row["label"] == "fake",
        "model_family": model_family(row["model"]),
        "caption": caption,
        "caption_lang": lang,
        "caption_words": len(text.words(caption)),
        "caption_masked": masked,
        **features,
        **images.color_stats(norm),
        "dhash": images.dhash(norm),
        "near_duplicate_of": None,
        "silver_path": silver_path,
        "bronze_snapshot": f"{source}/{snapshot.name}",
        "bronze_path": record["bronze_path"],
    }


def deduplicate(rows: list[dict], rejected: Rejections) -> list[dict]:
    """Un registro = una imagen: la clave es el SHA-256 de sus bytes (`image_id`).

    Se usa el contenido y no el id de la fuente porque Defactify no tiene id y la
    misma foto puede aparecer en dos fuentes. También se elimina un mismo id de
    fuente repetido. Se queda el primero en orden (fuente, id): determinista.
    """
    rows.sort(key=lambda r: (r["source"], r["source_record_id"]))
    kept, by_image, seen_ids = [], {}, set()
    for row in rows:
        key = (row["source"], row["source_record_id"])
        first = by_image.get(row["image_id"])
        if key in seen_ids:
            rejected.add("duplicate", "id_de_fuente_repetido", row["source"], row)
        elif first is None:
            by_image[row["image_id"]] = row
            seen_ids.add(key)
            kept.append(row)
        elif first["label"] != row["label"]:
            rejected.add("quarantine", f"duplicado_con_etiqueta_distinta: {first['source_record_id']}",
                         row["source"], row)
        else:
            rejected.add("duplicate", f"imagen_repetida: {first['source_record_id']}", row["source"], row)
    return kept


def mark_near_duplicates(rows: list[dict], max_distance: int) -> int:
    """Marca (sin borrar) imágenes casi iguales a otra anterior."""
    marked = 0
    for i, row in enumerate(rows):
        for prev in rows[:i]:
            if prev["near_duplicate_of"] is None and images.hamming(row["dhash"], prev["dhash"]) <= max_distance:
                row["near_duplicate_of"] = prev["image_id"]
                marked += 1
                break
    return marked


def build(bronze_dir: Path, silver_dir: Path, cfg: dict) -> dict:
    snapshots = latest_snapshots(bronze_dir)
    if not snapshots:
        raise TransformError(f"No hay ninguna descarga completa en {bronze_dir}: ejecuta antes Extract")

    tmp = silver_dir.with_name(silver_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    rejected, rows, read = Rejections(), [], Counter()
    for source, snapshot in snapshots.items():
        records = read_bronze(snapshot)
        read[source] = len(records)
        log.info("transform: %s, %d registros de %s", source, len(records), snapshot)
        for record in records:
            try:
                rows.append(process_record(record, source, snapshot, cfg, tmp))
            except Filtered as exc:
                rejected.add("filtered", str(exc), source, record)
            except Invalid as exc:
                rejected.add("quarantine", str(exc), source, record)

    total = sum(read.values())
    rows = deduplicate(rows, rejected)
    quarantined = sum(n for (kind, _), n in rejected.counts.items() if kind == "quarantine")
    near = mark_near_duplicates(rows, cfg["dedup"]["near_duplicate_max_distance"])

    # Imágenes normalizadas de registros descartados por duplicado: fuera.
    keep_paths = {r["silver_path"] for r in rows}
    for path in tmp.glob("images/*/*.jpg"):
        if path.relative_to(tmp).as_posix() not in keep_paths:
            path.unlink()

    ratio = quarantined / total if total else 0.0
    if ratio > cfg["quality"]["max_quarantine_ratio"]:
        shutil.rmtree(tmp, ignore_errors=True)
        top = ", ".join(f"{r}={n}" for (k, r), n in rejected.counts.most_common() if k == "quarantine")
        raise TransformError(f"{quarantined} de {total} registros en cuarentena ({ratio:.1%}), más del "
                             f"{cfg['quality']['max_quarantine_ratio']:.0%} permitido: {top}")

    table = pa.Table.from_pylist(rows, schema=SILVER_SCHEMA)  # falla si algún tipo no cuadra
    pq.write_table(table, tmp / "images.parquet")
    with (tmp / "rejected.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rejected.rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "code_version": code_version(),
        "bronze_snapshots": {s: f"{s}/{p.name}" for s, p in snapshots.items()},
        "config": cfg,
        "counts": {
            "read": dict(read),
            "silver": len(rows),
            "near_duplicates_marked": near,
            "rejected": {f"{k}:{r}": n for (k, r), n in sorted(rejected.counts.items())},
            "quarantine_ratio": round(ratio, 4),
        },
    }
    (tmp / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    old = silver_dir.with_name(silver_dir.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if silver_dir.exists():
        silver_dir.rename(old)
    tmp.rename(silver_dir)
    shutil.rmtree(old, ignore_errors=True)
    log.info("transform: Silver con %d imágenes en %s; descartadas %s", len(rows), silver_dir,
             dict(summary["counts"]["rejected"]) or 0)
    return summary
