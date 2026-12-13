"""Cada fuente describe lo mismo con columnas distintas. Aquí se traduce cada
registro de Bronze a un esquema común:

    source_record_id, label ('real'/'fake'), model, release_date,
    caption (texto sin limpiar), caption_kind

Dos tipos de descarte, con motivos distintos:
- `Filtered`: el registro es válido pero no nos interesa (p. ej. un vídeo).
- `Invalid`: el registro está mal (etiquetas incoherentes, campos que faltan);
  va a cuarentena para poder revisarlo.
"""

import re
from pathlib import PurePosixPath

from etl_transform.text import slug

YEAR_MONTH = re.compile(r"^(19|20)\d{2}-(0[1-9]|1[0-2])$")
LABELS = {"real", "fake"}


class Filtered(Exception):
    pass


class Invalid(Exception):
    pass


def _required(record: dict, *fields: str) -> None:
    missing = [f for f in fields if record.get(f) in (None, "")]
    if missing:
        raise Invalid(f"faltan_campos: {','.join(missing)}")


def openfake(record: dict, cfg: dict) -> dict:
    _required(record, "row_id", "label", "model", "type")
    kind = slug(record["type"])
    if kind not in cfg["keep_types"]:
        raise Filtered(f"tipo_excluido: {kind}")
    label = slug(record["label"])
    if label not in LABELS:
        raise Invalid(f"etiqueta_desconocida: {label}")
    if (kind == "real") != (label == "real"):
        raise Invalid(f"etiqueta_incoherente: label={label} type={kind}")
    if record.get("image_sha256") and record["image_sha256"] != record.get("bronze_sha256"):
        raise Invalid("huella_distinta_a_la_fuente")
    release = record.get("release_date")
    return {
        "source_record_id": str(record["row_id"]),
        "label": label,
        "model": slug(record["model"]),
        # Fecha fuera de formato: no invalida la imagen, solo se pierde la fecha.
        "release_date": release if release and YEAR_MONTH.match(str(release)) else None,
        "caption": record.get("prompt"),
        "caption_kind": slug(record.get("prompt_kind")) or "unknown",
    }


def defactify(record: dict, cfg: dict) -> dict:
    _required(record, "Label_A", "Label_B", "bronze_path")
    try:
        label_a, label_b = int(record["Label_A"]), int(record["Label_B"])
    except (TypeError, ValueError) as exc:
        raise Invalid("etiqueta_no_numerica") from exc
    models = {int(k): v for k, v in cfg["label_b_models"].items()}
    if label_b not in models or label_a not in (0, 1):
        raise Invalid(f"etiqueta_desconocida: A={label_a} B={label_b}")
    if (label_a == 0) != (label_b == 0):
        raise Invalid(f"etiqueta_incoherente: A={label_a} B={label_b}")
    return {
        # Defactify no tiene identificador: Extract usa "<archivo>_b<bloque>_<fila>".
        "source_record_id": PurePosixPath(record["bronze_path"]).stem,
        "label": "real" if label_b == 0 else "fake",
        "model": models[label_b],
        "release_date": None,
        # Para las reales es la descripción de COCO; para las de IA, el prompt
        # usado, que es la descripción de una foto de COCO.
        "caption": record.get("Caption"),
        "caption_kind": "coco_caption",
    }


ADAPTERS = {"openfake": openfake, "defactify": defactify}


def model_family(model: str | None) -> str | None:
    """Agrupa versiones: 'midjourney-7' y 'midjourney-6' -> 'midjourney'."""
    if not model:
        return None
    for prefix, family in (("sd-", "stable-diffusion"), ("sdxl", "stable-diffusion"),
                           ("stable-diffusion", "stable-diffusion"), ("dall", "dall-e"),
                           ("midjourney", "midjourney"), ("flux", "flux"), ("z-image", "z-image"),
                           ("gpt-image", "gpt-image"), ("imagen", "imagen")):
        if model.startswith(prefix) and model != "imagenet":
            return family
    return model
