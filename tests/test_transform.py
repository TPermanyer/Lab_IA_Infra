"""Tests de Transform (Bronze -> Silver -> Gold), sin conexión: se fabrica un
Bronze pequeño con la misma clase `Snapshot` que usa Extract."""

import hashlib
import io
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image

from etl_extract.bronze import Snapshot
from etl_transform import gold, images, run, silver, text
from etl_transform.sources import Filtered, Invalid, defactify, model_family, openfake

CONFIG = Path(__file__).parents[1] / "config" / "transform.yaml"
CFG = yaml.safe_load(CONFIG.read_text())


def picture(fmt="JPEG", size=(320, 240), color=(200, 30, 30), exif_gps=False, mode="RGB") -> bytes:
    img = Image.new(mode, size, color if mode == "RGB" else color + (128,))
    for x in range(0, size[0], 7):  # algo de textura para que no sea un color plano
        img.putpixel((x, x * size[1] // size[0]), (0, 0, 0) if mode == "RGB" else (0, 0, 0, 255))
    buffer = io.BytesIO()
    kwargs = {}
    if exif_gps:
        exif = Image.Exif()
        exif[0x010F] = "Canon"
        exif.get_ifd(0x8825)[2] = (41.0, 23.0, 0.0)
        kwargs["exif"] = exif
    if fmt == "JPEG":
        kwargs["quality"] = 80
    img.save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


def of_record(i, label="fake", model="flux.2-klein-9b", kind="base", data=None, prompt="A red car on a road."):
    data = data or picture(color=(i * 20 % 255, 50, 90))
    return data, {"row_id": f"openfake-{i}", "label": label, "model": model, "type": kind,
                  "prompt": prompt, "prompt_kind": "qwen_caption", "release_date": None,
                  "image_sha256": hashlib.sha256(data).hexdigest()}


def make_bronze(root: Path, records) -> Path:
    s = Snapshot(root, "openfake", {"test": True})
    for i, (data, meta) in enumerate(records):
        s.add(meta["model"], f"{meta['row_id']}_{i}.bin", data, meta)
    return s.finish()


# --- texto ---

def test_clean_fixes_encoding_masks_personal_data_and_spaces():
    raw = "  a photo by @john_doe — mail me at john@example.com\n\nsee https://x.com/p?id=1  caféâ€™s  "
    cleaned, masked = text.clean(raw.replace("—", "â€”"))
    assert cleaned == "A photo by <USER> — mail me at <EMAIL> see <URL> café's"  # ftfy también unifica las comillas
    assert masked == 3


def test_clean_handles_empty_values():
    assert text.clean(None) == (None, 0)
    assert text.clean("   ​ ") == (None, 0)


@pytest.mark.parametrize("caption, lang", [
    ("A giraffe is eating from a leafy tree in the park.", "en"),
    ("Una jirafa come de un árbol frondoso en el parque.", "other"),
    ("一只长颈鹿在公园里吃树叶，阳光很好。 很 好 看", "other"),
    ("Giraffe", None),
])
def test_language(caption, lang):
    assert text.language(caption) == lang


def test_slug():
    assert text.slug("  Midjourney 7 ") == "midjourney-7"


# --- imágenes ---

def test_describe_original_and_normalize_without_metadata():
    data = picture(size=(400, 200), exif_gps=True)
    img = images.open_image(data, CFG["image"])
    info = images.describe(img, len(data))
    assert (info["format"], info["width"], info["height"], info["aspect_ratio"]) == ("jpg", 400, 200, 2.0)
    assert info["has_exif"] and info["has_gps"] and info["has_camera_info"]
    assert abs(info["jpeg_quality"] - 80) <= 3

    out = Image.open(io.BytesIO(images.encode(images.normalize(img, 64), 90)))
    assert out.size == (64, 64) and out.mode == "RGB" and len(out.getexif()) == 0


def test_png_with_transparency_is_flattened():
    data = picture(fmt="PNG", mode="RGBA")
    img = images.open_image(data, CFG["image"])
    info = images.describe(img, len(data))
    assert info["format"] == "png" and info["has_alpha"] and info["jpeg_quality"] is None
    assert images.normalize(img, 32).mode == "RGB"


@pytest.mark.parametrize("data, reason", [
    (b"esto no es una imagen", "no_decodificable"),
    (picture()[:300], "no_decodificable"),
    (picture(size=(30, 30)), "demasiado_pequena"),
])
def test_bad_images_are_rejected(data, reason):
    with pytest.raises(images.ImageError, match=reason):
        images.open_image(data, CFG["image"])


def test_dhash_survives_recompression():
    img = Image.open(io.BytesIO(picture(size=(512, 512))))
    small = img.resize((300, 300))
    assert images.hamming(images.dhash(img), images.dhash(small)) <= 4


# --- fuentes ---

def test_openfake_filters_and_validates():
    cfg = CFG["sources"]["openfake"]
    with pytest.raises(Filtered):
        openfake({"row_id": "1", "label": "fake", "model": "m", "type": "video"}, cfg)
    with pytest.raises(Invalid, match="incoherente"):
        openfake({"row_id": "1", "label": "fake", "model": "m", "type": "real"}, cfg)
    with pytest.raises(Invalid, match="faltan_campos: label"):
        openfake({"row_id": "1", "model": "m", "type": "real"}, cfg)
    row = openfake({"row_id": "1", "label": "Fake", "model": "Midjourney 7", "type": "Base",
                    "release_date": "2025-4"}, cfg)
    assert (row["label"], row["model"], row["release_date"]) == ("fake", "midjourney-7", None)


def test_defactify_maps_generator_and_checks_both_labels():
    cfg = CFG["sources"]["defactify"]
    base = {"bronze_path": "images/sdxl/validation-00000-of-00002_b0_7.jpg", "Caption": "a dog"}
    row = defactify({**base, "Label_A": 1, "Label_B": 2}, cfg)
    assert (row["label"], row["model"], row["source_record_id"]) == ("fake", "sdxl", "validation-00000-of-00002_b0_7")
    with pytest.raises(Invalid, match="incoherente"):
        defactify({**base, "Label_A": 0, "Label_B": 2}, cfg)
    with pytest.raises(Invalid, match="desconocida"):
        defactify({**base, "Label_A": 1, "Label_B": 9}, cfg)


@pytest.mark.parametrize("model, family", [
    ("sd-2.1", "stable-diffusion"), ("sdxl", "stable-diffusion"), ("midjourney-7", "midjourney"),
    ("flux.2-klein-9b", "flux"), ("imagenet", "imagenet"), ("coco", "coco"),
])
def test_model_family(model, family):
    assert model_family(model) == family


# --- etapa completa ---

@pytest.fixture
def bronze(tmp_path):
    same = picture(color=(1, 2, 3))
    records = [of_record(i) for i in range(6)]
    records += [
        of_record(10, data=same), of_record(11, data=same),                # imagen repetida
        of_record(12, label="real", model="imagenet", kind="real",
                  data=picture(exif_gps=True, color=(9, 99, 9)),
                  prompt="Una foto de un coche rojo en la carretera."),     # texto en otro idioma
        of_record(13, kind="video"),                                       # fuera de alcance
    ]
    make_bronze(tmp_path / "bronze", records)
    return tmp_path


def run_all(root: Path, config=CONFIG):
    return run.run(config, root / "bronze", root / "silver", root / "gold")


def test_bronze_to_silver_and_gold(bronze):
    result = run_all(bronze)
    df = pq.read_table(bronze / "silver/images.parquet").to_pandas()

    assert len(df) == 8 and df["image_id"].is_unique
    assert result["silver"]["counts"]["rejected"] == {"duplicate:imagen_repetida": 1,
                                                      "filtered:tipo_excluido": 1}
    real = df[df["label"] == "real"].iloc[0]
    assert real["has_gps"] and pd.isna(real["caption"]) and real["caption_lang"] == "other"
    for path in df["silver_path"]:
        img = Image.open(bronze / "silver" / path)
        assert img.size == (256, 256) and len(img.getexif()) == 0
    assert len(list((bronze / "silver/images").glob("*/*.jpg"))) == 8
    rejected = [json.loads(line) for line in (bronze / "silver/rejected.jsonl").read_text().splitlines()]
    assert {r["kind"] for r in rejected} == {"duplicate", "filtered"}

    summary = pd.read_parquet(bronze / "gold/class_summary.parquet")
    overall = summary[(summary["source"] == "all") & (summary["label"] == "real")].iloc[0]
    assert overall["n_images"] == 1 and overall["pct_gps"] == 100
    formats = pd.read_parquet(bronze / "gold/format_distribution.parquet")
    assert set(formats["source"]) == {"openfake", "all"}
    dash = pd.read_parquet(bronze / "gold/dashboard_images.parquet")
    assert list(dash.columns) == gold.DASHBOARD_COLUMNS and dash["image_id"].is_unique
    assert len(dash) == pd.read_parquet(bronze / "silver/images.parquet").shape[0]
    manifest = json.loads((bronze / "gold/manifest.json").read_text())
    assert manifest["tables"]["dimensions"]["key"] == ["source", "label", "model", "width", "height"]


def test_running_twice_gives_the_same_silver(bronze):
    run_all(bronze)
    first = pq.read_table(bronze / "silver/images.parquet")
    run_all(bronze)
    assert pq.read_table(bronze / "silver/images.parquet").equals(first)
    assert not (bronze / "silver.tmp").exists() and not (bronze / "silver.old").exists()


def test_too_many_bad_records_stop_the_pipeline_and_keep_old_silver(bronze, tmp_path):
    run_all(bronze)
    before = (bronze / "silver/images.parquet").read_bytes()
    make_bronze(bronze / "bronze", [of_record(i, data=b"roto" + bytes([i])) for i in range(5)]
                + [of_record(99)])
    with pytest.raises(silver.TransformError, match="cuarentena"):
        run_all(bronze)
    assert (bronze / "silver/images.parquet").read_bytes() == before


def test_tampered_bronze_goes_to_quarantine(bronze, tmp_path):
    snapshot = next((bronze / "bronze/openfake").iterdir())
    victim = sorted(snapshot.glob("images/*/*"))[0]
    victim.write_bytes(picture(color=(255, 255, 255)))
    cfg = {**CFG, "quality": {"max_quarantine_ratio": 1.0}}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    result = run_all(bronze, tmp_path / "cfg.yaml")
    assert result["silver"]["counts"]["rejected"]["quarantine:imagen_modificada_en_bronze"] == 1


def test_without_bronze_there_is_a_clear_error(tmp_path):
    with pytest.raises(silver.TransformError, match="Extract"):
        run_all(tmp_path)
