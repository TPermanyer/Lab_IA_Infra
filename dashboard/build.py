"""Etapa Dashboard: PostgreSQL -> data/dashboard/index.html.

Solo lee la capa Gold: gold.dashboard_images (una fila por imagen, para que los filtros
recalculen todo en el navegador) y gold.quality_report. Los incrusta en un único HTML que
se abre con doble clic. No guarda imágenes ni textos: solo las métricas que se dibujan.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

from psycopg.rows import dict_row

from etl_load import db

log = logging.getLogger(__name__)

TEMPLATE = Path(__file__).with_name("template.html")
COLUMNS = ["source", "label", "model", "format", "width", "height", "file_bytes", "bits_per_pixel",
           "jpeg_quality", "has_exif", "brightness", "saturation", "sharpness", "caption_words"]


def render(images: list[dict], quality: list[dict], generated_at: str) -> str:
    data = {"images": images, "quality": quality, "generated_at": generated_at}
    # "</" cerraría el <script> que contiene los datos.
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload)


def build(out_path: Path, conninfo: str | None = None) -> Path:
    with db.connect(conninfo or db.conninfo_from_env()) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f"SELECT {', '.join(COLUMNS)} FROM gold.dashboard_images ORDER BY image_id")
        images = cur.fetchall()
        cur.execute("SELECT kind, reason, n_records FROM gold.quality_report ORDER BY kind, reason")
        quality = cur.fetchall()
    if not images:
        raise db.LoadError("gold.dashboard_images está vacía: ejecuta antes `python main.py --stage load`.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render(images, quality, datetime.now().strftime("%Y-%m-%d %H:%M")), encoding="utf-8")
    log.info("dashboard: %d imágenes en %s", len(images), out_path)
    return out_path
