"""Conexión a PostgreSQL.

Los datos de conexión salen de las variables POSTGRES_* (normalmente de .env).
Los valores por defecto coinciden con los de docker-compose.yml, así que con
`docker compose up -d` no hace falta configurar nada.
"""

import os

import psycopg
from psycopg.conninfo import make_conninfo

DEFAULTS = {
    "POSTGRES_HOST": "localhost",
    "POSTGRES_PORT": "5432",
    "POSTGRES_DB": "visual_trust",
    "POSTGRES_USER": "vtl",
    "POSTGRES_PASSWORD": "vtl_local",
}


class LoadError(Exception):
    """Fallo que detiene la carga, con un mensaje claro."""


def conninfo_from_env() -> str:
    env = {name: os.environ.get(name) or default for name, default in DEFAULTS.items()}
    return make_conninfo(host=env["POSTGRES_HOST"], port=env["POSTGRES_PORT"], dbname=env["POSTGRES_DB"],
                         user=env["POSTGRES_USER"], password=env["POSTGRES_PASSWORD"],
                         connect_timeout=5, application_name="visual-trust-load")


def describe(conninfo: str) -> str:
    """`usuario@host:puerto/base`, sin la contraseña, para mensajes y logs."""
    p = psycopg.conninfo.conninfo_to_dict(conninfo)
    return f"{p.get('user', '?')}@{p.get('host', '?')}:{p.get('port', 5432)}/{p.get('dbname', '?')}"


def connect(conninfo: str) -> psycopg.Connection:
    try:
        return psycopg.connect(conninfo, autocommit=True)
    except psycopg.OperationalError as exc:
        first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        raise LoadError(f"No se puede conectar a PostgreSQL en {describe(conninfo)} ({first_line}). "
                        "¿Está arrancado? Prueba con `docker compose up -d` y revisa las "
                        "variables POSTGRES_* de .env.") from exc
