"""Tests de Load (Silver y Gold -> PostgreSQL).

Los de arriba no necesitan base de datos. Los de integración (los que usan el
fixture `db`) crean una base temporal en el PostgreSQL de las variables POSTGRES_*
(por defecto, el de `docker compose up -d`) y la borran al acabar; si no hay
PostgreSQL disponible, se saltan solos y el resto de tests sigue pasando.
"""

import json
import re
import uuid
from pathlib import Path

import psycopg
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from psycopg import sql

from etl_load import db as dbmod
from etl_load import load, run
from etl_load.db import LoadError
from etl_transform import gold, silver
from etl_transform import run as transform
from tests.test_transform import CONFIG, make_bronze, of_record, picture


def build_silver_gold(root: Path, n_fake: int = 6) -> Path:
    records = [of_record(i) for i in range(n_fake)]
    records.append(of_record(50, label="real", model="imagenet", kind="real",
                             data=picture(fmt="PNG", exif_gps=True, color=(9, 99, 9))))
    make_bronze(root / "bronze", records)
    transform.run(CONFIG, root / "bronze", root / "silver", root / "gold")
    return root


@pytest.fixture
def layers(tmp_path):
    return build_silver_gold(tmp_path)


# --- sin base de datos ---

def sql_columns(table: str) -> list[str]:
    body = re.search(rf"CREATE TABLE IF NOT EXISTS {re.escape(table)} \((.*?)\n\);",
                     load.SCHEMA_FILE.read_text(), re.S).group(1)
    names = [line.split()[0] for line in body.splitlines() if line.strip() and not line.strip().startswith("--")]
    return [n for n in names if n.islower() and n not in ("primary", "unique", "check")]


def test_schema_sql_matches_silver_schema():
    assert load.SUPPORTED_SCHEMA_VERSION == silver.SCHEMA_VERSION
    assert sql_columns("silver.images") == silver.SILVER_SCHEMA.names


def test_schema_sql_matches_gold_tables(layers):
    manifest = json.loads((layers / "gold/manifest.json").read_text())
    assert set(manifest["tables"]) == set(gold.KEYS)
    for name, meta in manifest["tables"].items():
        assert sql_columns(f"gold.{name}") == meta["columns"]
        pk = re.search(rf"TABLE IF NOT EXISTS gold\.{name} \(.*?PRIMARY KEY \((.*?)\)",
                       load.SCHEMA_FILE.read_text(), re.S).group(1)
        assert [c.strip() for c in pk.split(",")] == meta["key"]


def test_read_rows_turns_nan_into_null(tmp_path):
    pq.write_table(pa.table({"a": [1.5, float("nan")], "b": ["x", None]}), tmp_path / "t.parquet")
    assert load.read_rows(tmp_path / "t.parquet") == (["a", "b"], [(1.5, "x"), (None, None)])


def test_without_transform_there_is_a_clear_error(tmp_path):
    with pytest.raises(LoadError, match="Transform"):
        load.plan(tmp_path / "silver", tmp_path / "gold")


def test_unknown_silver_schema_version_is_rejected(layers):
    path = layers / "silver/manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "schema_version": "2.0"}))
    with pytest.raises(LoadError, match="versión de esquema"):
        load.plan(layers / "silver", layers / "gold")


def test_gold_must_come_from_the_current_silver(layers):
    path = layers / "silver/manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "created_at": "otro"}))
    with pytest.raises(LoadError, match="Gold"):
        load.plan(layers / "silver", layers / "gold")


def test_connection_settings_come_from_env_and_hide_the_password(monkeypatch):
    monkeypatch.setenv("POSTGRES_HOST", "db.example")
    monkeypatch.setenv("POSTGRES_PASSWORD", "secreto")
    monkeypatch.delenv("POSTGRES_PORT", raising=False)
    info = dbmod.conninfo_from_env()
    assert "secreto" in info and "db.example" in info
    assert dbmod.describe(info) == "vtl@db.example:5432/visual_trust"


def test_unreachable_database_gives_a_clear_error():
    info = psycopg.conninfo.make_conninfo(host="127.0.0.1", port=1, dbname="x", user="x", connect_timeout=2)
    with pytest.raises(LoadError, match="docker compose up -d"):
        dbmod.connect(info)


# --- integración con PostgreSQL ---

@pytest.fixture(scope="module")
def server():
    admin = dbmod.conninfo_from_env()
    try:
        conn = psycopg.connect(admin, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip(f"no hay PostgreSQL en {dbmod.describe(admin)} (docker compose up -d)")
    with conn:
        yield conn, admin


@pytest.fixture
def db(server):
    conn, admin = server
    name = f"vtl_test_{uuid.uuid4().hex[:8]}"
    try:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    except psycopg.Error as exc:
        pytest.skip(f"no se puede crear una base de pruebas: {exc}")
    info = psycopg.conninfo.make_conninfo(admin, dbname=name)
    yield info
    conn.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


def query(info: str, q: str):
    with psycopg.connect(info) as conn:
        return conn.execute(q).fetchall()


def load_all(root: Path, info: str) -> dict:
    return run.run(root / "silver", root / "gold", info)


def test_load_creates_the_tables_and_mirrors_the_parquet(layers, db):
    result = load_all(layers, db)

    silver_rows = pq.read_table(layers / "silver/images.parquet").num_rows
    assert result["tables"]["silver.images"] == {"rows": silver_rows, "inserted": silver_rows,
                                                 "updated": 0, "unchanged": 0, "deleted": 0}
    for name in gold.KEYS:
        assert result["tables"][f"gold.{name}"]["rows"] == pq.read_table(layers / f"gold/{name}.parquet").num_rows

    assert query(db, "SELECT label, is_ai, format, has_gps FROM silver.images WHERE label = 'real'") \
        == [("real", False, "png", True)]
    # median_jpeg_quality de un grupo solo con PNG: NaN en Parquet -> NULL en la base
    assert query(db, "SELECT median_jpeg_quality FROM gold.class_summary "
                     "WHERE source = 'openfake' AND label = 'real' AND model = 'imagenet'") == [(None,)]
    [(status, counts, version)] = query(db, "SELECT status, counts, schema_version FROM etl.load_runs")
    assert status == "succeeded" and version == "1.0" and counts["silver.images"]["inserted"] == silver_rows


def test_loading_twice_changes_nothing(layers, db):
    load_all(layers, db)
    second = load_all(layers, db)
    for counts in second["tables"].values():
        assert counts["inserted"] == counts["updated"] == counts["deleted"] == 0
        assert counts["unchanged"] == counts["rows"]
    assert query(db, "SELECT count(*) FROM etl.load_runs WHERE status = 'succeeded'") == [(2,)]


def test_changed_rows_are_updated_and_missing_rows_deleted(layers, db):
    load_all(layers, db)
    with psycopg.connect(db) as conn:  # alguien toca la base a mano
        conn.execute("UPDATE silver.images SET caption = 'tocado' WHERE label = 'real'")

    images = load_all(layers, db)["tables"]["silver.images"]  # se repara solo esa fila
    assert (images["inserted"], images["updated"], images["deleted"]) == (0, 1, 0)
    assert query(db, "SELECT count(*) FROM silver.images WHERE caption = 'tocado'") == [(0,)]

    # Nueva descarga con dos imágenes menos: las 5 que quedan cambian de
    # bronze_snapshot (se actualizan) y las 2 que faltan se borran.
    build_silver_gold(layers, n_fake=4)
    images = load_all(layers, db)["tables"]["silver.images"]
    assert (images["rows"], images["inserted"], images["updated"], images["deleted"]) == (5, 0, 5, 2)
    assert query(db, "SELECT n_images FROM gold.class_summary WHERE source = 'all' AND label = 'fake'") == [(4,)]


def test_invalid_data_rolls_back_everything(layers, db):
    load_all(layers, db)
    before = query(db, "SELECT image_id, label FROM silver.images ORDER BY image_id")

    path = layers / "silver/images.parquet"
    table = pq.read_table(path)
    labels = pc.if_else(pc.equal(table["label"], "real"), "maybe", table["label"])
    pq.write_table(table.set_column(table.column_names.index("label"), "label", labels), path)

    with pytest.raises(LoadError, match="no se ha aplicado nada"):
        load_all(layers, db)
    assert query(db, "SELECT image_id, label FROM silver.images ORDER BY image_id") == before
    [(status, error)] = query(db, "SELECT status, error FROM etl.load_runs ORDER BY run_id DESC LIMIT 1")
    assert status == "failed" and "label" in error


def test_column_mismatch_is_reported(layers, db):
    load_all(layers, db)
    with psycopg.connect(db) as conn:
        conn.execute("ALTER TABLE gold.quality_report ADD COLUMN extra text")
    with pytest.raises(LoadError, match="solo en la base: \\['extra'\\]"):
        load_all(layers, db)
