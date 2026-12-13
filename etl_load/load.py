"""Etapa Load: Silver y Gold (Parquet) -> PostgreSQL.

Cada tabla de la base es un espejo de su Parquet:

    data/silver/images.parquet               -> silver.images
    data/gold/<tabla>.parquet                -> gold.<tabla>

Cómo se carga una tabla (todo dentro de UNA transacción):

1. Las filas del Parquet se copian (COPY) a una tabla temporal.
2. Upsert por la clave: `INSERT ... ON CONFLICT (clave) DO UPDATE`, y solo se
   actualizan las filas que de verdad han cambiado. La clave de Silver es
   `image_id`; las de Gold salen de data/gold/manifest.json.
3. Se borran de la base las filas que ya no están en el Parquet (Silver y Gold
   se reconstruyen enteros en Transform, así que pueden desaparecer filas).

Así la carga es idempotente: ejecutarla dos veces deja la base igual y la
segunda vez no cambia ninguna fila. Si algo falla, no se aplica nada (rollback) y
la base queda como estaba. Cada carga, buena o mala, queda en etl.load_runs.
"""

import json
import logging
import math
from pathlib import Path

import psycopg
import pyarrow.parquet as pq
from psycopg import sql
from psycopg.types.json import Jsonb

from etl_load.db import LoadError, connect, describe

log = logging.getLogger(__name__)

SCHEMA_FILE = Path(__file__).with_name("schema.sql")
SUPPORTED_SCHEMA_VERSION = "1.0"  # versión de Silver para la que está escrito schema.sql
LOCK_ID = 7_202_611  # pg_advisory_xact_lock: dos cargas a la vez se esperan, no se pisan


def read_manifest(path: Path) -> dict:
    if not path.is_file():
        raise LoadError(f"No existe {path}: ejecuta antes Transform (`python main.py --stage transform`)")
    return json.loads(path.read_text(encoding="utf-8"))


def plan(silver_dir: Path, gold_dir: Path) -> tuple[list[dict], dict, dict]:
    """Qué tablas cargar, de qué archivo y con qué clave. Comprueba que Silver y
    Gold son coherentes entre sí y con el esquema de la base."""
    silver = read_manifest(silver_dir / "manifest.json")
    gold = read_manifest(gold_dir / "manifest.json")
    if silver.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        raise LoadError(f"Silver tiene la versión de esquema {silver.get('schema_version')!r} y Load espera "
                        f"{SUPPORTED_SCHEMA_VERSION!r}: actualiza etl_load/schema.sql y SUPPORTED_SCHEMA_VERSION")
    if gold["built_from"]["silver_created_at"] != silver["created_at"]:
        raise LoadError("Gold no se ha construido con el Silver actual: vuelve a ejecutar Transform")

    tables = [{"table": "silver.images", "path": silver_dir / "images.parquet", "key": ["image_id"]}]
    tables += [{"table": f"gold.{name}", "path": gold_dir / f"{name}.parquet", "key": meta["key"]}
               for name, meta in gold["tables"].items()]
    for t in tables:
        if not t["path"].is_file():
            raise LoadError(f"Falta {t['path']}: vuelve a ejecutar Transform")
    return tables, silver, gold


def read_rows(path: Path) -> tuple[list[str], list[tuple]]:
    """Columnas y filas de un Parquet, con tipos de Python. NaN -> NULL."""
    table = pq.read_table(path)
    columns = table.column_names
    rows = [tuple(None if isinstance(v, float) and math.isnan(v) else v for v in row.values())
            for row in table.to_pylist()]
    return columns, rows


def table_columns(cur: psycopg.Cursor, table: str) -> list[str]:
    schema, name = table.split(".")
    cur.execute("SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position", (schema, name))
    return [r[0] for r in cur.fetchall()]


def check_columns(cur: psycopg.Cursor, table: str, columns: list[str]) -> None:
    in_db = table_columns(cur, table)
    missing, extra = sorted(set(columns) - set(in_db)), sorted(set(in_db) - set(columns))
    if missing or extra:
        raise LoadError(f"{table}: las columnas del Parquet no coinciden con la base "
                        f"(solo en Parquet: {missing or '-'}; solo en la base: {extra or '-'}). "
                        "Actualiza etl_load/schema.sql")


def upsert_table(cur: psycopg.Cursor, table: str, columns: list[str], key: list[str],
                 rows: list[tuple]) -> dict:
    """Deja `table` igual que `rows` y cuenta qué ha cambiado."""
    target = sql.Identifier(*table.split("."))
    stage = sql.Identifier("stage_" + table.replace(".", "_"))
    cols = sql.SQL(", ").join(map(sql.Identifier, columns))
    values = [c for c in columns if c not in key]

    cur.execute(sql.SQL("CREATE TEMP TABLE {} (LIKE {}) ON COMMIT DROP").format(stage, target))
    with cur.copy(sql.SQL("COPY {} ({}) FROM STDIN").format(stage, cols)) as copy:
        for row in rows:
            copy.write_row(row)

    if values:
        on_conflict = sql.SQL("DO UPDATE SET {} WHERE ({}) IS DISTINCT FROM ({})").format(
            sql.SQL(", ").join(sql.SQL("{0} = EXCLUDED.{0}").format(sql.Identifier(c)) for c in values),
            sql.SQL(", ").join(sql.SQL("t.{}").format(sql.Identifier(c)) for c in values),
            sql.SQL(", ").join(sql.SQL("EXCLUDED.{}").format(sql.Identifier(c)) for c in values))
    else:
        on_conflict = sql.SQL("DO NOTHING")
    # xmax = 0 solo en filas recién insertadas; las que no cambian no se devuelven.
    cur.execute(sql.SQL("INSERT INTO {target} AS t ({cols}) SELECT {cols} FROM {stage} "
                        "ON CONFLICT ({key}) {on_conflict} RETURNING (t.xmax = 0)").format(
        target=target, cols=cols, stage=stage, on_conflict=on_conflict,
        key=sql.SQL(", ").join(map(sql.Identifier, key))))
    flags = [r[0] for r in cur.fetchall()]
    inserted, updated = sum(flags), len(flags) - sum(flags)

    cur.execute(sql.SQL("DELETE FROM {target} AS t WHERE NOT EXISTS "
                        "(SELECT 1 FROM {stage} AS s WHERE {match})").format(
        target=target, stage=stage,
        match=sql.SQL(" AND ").join(sql.SQL("s.{0} = t.{0}").format(sql.Identifier(c)) for c in key)))
    deleted = cur.rowcount

    cur.execute(sql.SQL("SELECT count(*) FROM {}").format(target))
    total = cur.fetchone()[0]
    if total != len(rows):  # no debería pasar nunca: comprobación final
        raise LoadError(f"{table}: la base tiene {total} filas y el Parquet {len(rows)}")
    return {"rows": total, "inserted": inserted, "updated": updated,
            "unchanged": len(rows) - inserted - updated, "deleted": deleted}


def load(silver_dir: Path, gold_dir: Path, conninfo: str) -> dict:
    tables, silver, gold = plan(silver_dir, gold_dir)
    data = {t["table"]: read_rows(t["path"]) for t in tables}

    with connect(conninfo) as conn:
        log.info("load: conectado a %s", describe(conninfo))
        with conn.transaction():
            conn.execute(SCHEMA_FILE.read_text(encoding="utf-8"))
        run_id = conn.execute(
            "INSERT INTO etl.load_runs (schema_version, silver_created_at, bronze_snapshots, code_version) "
            "VALUES (%s, %s, %s, %s) RETURNING run_id",
            (silver["schema_version"], silver["created_at"], Jsonb(silver["bronze_snapshots"]),
             gold["built_from"].get("code_version"))).fetchone()[0]
        try:
            counts = {}
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_ID,))
                for t in tables:
                    columns, rows = data[t["table"]]
                    check_columns(cur, t["table"], columns)
                    counts[t["table"]] = upsert_table(cur, t["table"], columns, t["key"], rows)
                    log.info("load: %s %s", t["table"], counts[t["table"]])
                cur.execute("UPDATE etl.load_runs SET status = 'succeeded', finished_at = now(), counts = %s "
                            "WHERE run_id = %s", (Jsonb(counts), run_id))
        except Exception as exc:
            conn.execute("UPDATE etl.load_runs SET status = 'failed', finished_at = now(), error = %s "
                         "WHERE run_id = %s", (str(exc)[:2000], run_id))
            if isinstance(exc, LoadError):
                raise
            raise LoadError(f"La carga ha fallado y no se ha aplicado nada: {exc}") from exc
    return {"run_id": run_id, "database": describe(conninfo), "tables": counts}
