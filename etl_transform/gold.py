"""Capa Gold: tablas pequeñas y listas para analizar. El dashboard solo lee esta capa.

Se construyen solo a partir de Silver. Cada tabla responde a una pregunta:

    class_summary.parquet        ¿En qué se diferencian reales e IA (tamaño, compresión,
                                 EXIF, color, nitidez, texto)? Por fuente, etiqueta y modelo,
                                 con filas "all" para los totales.
    format_distribution.parquet  ¿El formato de archivo delata la clase? (sesgo PNG/JPEG)
    dimensions.parquet           ¿Las resoluciones delatan al generador? (p. ej. 1024x1024)
    quality_report.parquet       ¿Qué se ha descartado en Transform y por qué?
    dashboard_images.parquet     Una fila por imagen, solo con las métricas que dibuja el
                                 dashboard. No está agregada: los filtros recalculan medianas,
                                 y una mediana no se puede sacar de las medianas de cada grupo.

`key` de cada tabla = columnas que identifican una fila; Load puede usarlas para
hacer upserts idempotentes.
"""

import json
import shutil
from pathlib import Path

import pandas as pd

ALL = "all"

KEYS = {
    "class_summary": ["source", "label", "model"],
    "format_distribution": ["source", "label", "format"],
    "dimensions": ["source", "label", "model", "width", "height"],
    "quality_report": ["kind", "reason"],
    "dashboard_images": ["image_id"],
}

# Sin textos, rutas ni huellas: el dashboard no los necesita.
DASHBOARD_COLUMNS = ["image_id", "source", "label", "model", "format", "width", "height", "file_bytes",
                     "bits_per_pixel", "jpeg_quality", "has_exif", "brightness", "saturation",
                     "sharpness", "caption_words"]


def _summary(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    grouped = df.groupby(by, dropna=False)
    out = grouped.agg(
        n_images=("image_id", "size"),
        median_width=("width", "median"),
        median_height=("height", "median"),
        median_megapixels=("megapixels", "median"),
        median_file_kb=("file_bytes", lambda s: s.median() / 1024),
        median_bits_per_pixel=("bits_per_pixel", "median"),
        median_jpeg_quality=("jpeg_quality", "median"),
        pct_jpg=("format", lambda s: (s == "jpg").mean() * 100),
        pct_png=("format", lambda s: (s == "png").mean() * 100),
        pct_square=("aspect_ratio", lambda s: (s.sub(1).abs() < 0.01).mean() * 100),
        pct_exif=("has_exif", lambda s: s.mean() * 100),
        pct_gps=("has_gps", lambda s: s.mean() * 100),
        pct_camera_info=("has_camera_info", lambda s: s.mean() * 100),
        mean_brightness=("brightness", "mean"),
        mean_saturation=("saturation", "mean"),
        median_sharpness=("sharpness", "median"),
        median_caption_words=("caption_words", "median"),
        pct_near_duplicates=("near_duplicate_of", lambda s: s.notna().mean() * 100),
    ).reset_index()
    for col in ("source", "label", "model"):
        if col not in out:
            out[col] = ALL
    return out


def class_summary(df: pd.DataFrame) -> pd.DataFrame:
    parts = [_summary(df, ["source", "label", "model"]),
             _summary(df, ["source", "label"]),
             _summary(df, ["label"])]
    out = pd.concat(parts, ignore_index=True)
    first = ["source", "label", "model"]
    out = out[first + [c for c in out.columns if c not in first]]
    return out.round(4).sort_values(first, ignore_index=True)


def format_distribution(df: pd.DataFrame) -> pd.DataFrame:
    both = pd.concat([df, df.assign(source=ALL)])
    out = both.groupby(["source", "label", "format"]).size().rename("n_images").reset_index()
    out["pct_of_class"] = (out["n_images"] / out.groupby(["source", "label"])["n_images"].transform("sum")
                           * 100).round(2)
    return out.sort_values(["source", "label", "format"], ignore_index=True)


def dimensions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby(["source", "label", "model", "width", "height"]).size().rename("n_images").reset_index()
    out["pct_of_model"] = (out["n_images"] / out.groupby(["source", "model"])["n_images"].transform("sum")
                           * 100).round(2)
    return out.sort_values(["source", "model", "n_images"], ascending=[True, True, False], ignore_index=True)


def quality_report(manifest: dict) -> pd.DataFrame:
    counts = manifest["counts"]
    rows = [{"kind": "read", "reason": source, "n_records": n} for source, n in counts["read"].items()]
    rows += [{"kind": key.split(":", 1)[0], "reason": key.split(":", 1)[1], "n_records": n}
             for key, n in counts["rejected"].items()]
    rows += [{"kind": "silver", "reason": "images", "n_records": counts["silver"]},
             {"kind": "silver", "reason": "near_duplicates_marked", "n_records": counts["near_duplicates_marked"]}]
    return pd.DataFrame(rows, columns=["kind", "reason", "n_records"])


def dashboard_images(df: pd.DataFrame) -> pd.DataFrame:
    # pandas lee como float una columna de enteros con nulos (los PNG no tienen calidad JPEG).
    out = df[DASHBOARD_COLUMNS].astype({"jpeg_quality": "Int64"})
    return out.sort_values("image_id", ignore_index=True)


def build(silver_dir: Path, gold_dir: Path) -> dict:
    df = pd.read_parquet(silver_dir / "images.parquet")
    manifest = json.loads((silver_dir / "manifest.json").read_text(encoding="utf-8"))
    tables = {
        "class_summary": class_summary(df),
        "format_distribution": format_distribution(df),
        "dimensions": dimensions(df),
        "quality_report": quality_report(manifest),
        "dashboard_images": dashboard_images(df),
    }
    tmp = gold_dir.with_name(gold_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for name, table in tables.items():
        table.to_parquet(tmp / f"{name}.parquet", index=False)
    summary = {
        "schema_version": manifest["schema_version"],
        "built_from": {"silver_created_at": manifest["created_at"], "bronze": manifest["bronze_snapshots"],
                       "code_version": manifest["code_version"]},
        "tables": {name: {"rows": len(t), "key": KEYS[name], "columns": list(t.columns)}
                   for name, t in tables.items()},
    }
    (tmp / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(gold_dir, ignore_errors=True)
    tmp.rename(gold_dir)
    return summary
