"""Punto de entrada del pipeline.

    uv run python main.py                     # Extract (lo que falte) + Transform + Load + Dashboard
    uv run python main.py --force             # repite la descarga
    uv run python main.py --stage transform   # reconstruye Silver y Gold desde Bronze, sin red
    uv run python main.py --stage load        # carga Silver y Gold en PostgreSQL
    uv run python main.py --stage dashboard   # genera data/dashboard/index.html desde PostgreSQL

Load y Dashboard necesitan PostgreSQL en marcha: `docker compose up -d`.
"""

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from dashboard.build import build as build_dashboard
from etl_extract.run import SOURCES, run
from etl_load.run import run as run_load
from etl_transform.run import run as run_transform

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("main")


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_dir / f"etl_{date.today()}.log", encoding="utf-8"),
        ],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="repite la descarga aunque ya exista")
    parser.add_argument("--only", choices=SOURCES, help="descarga solo una fuente")
    parser.add_argument("--stage", choices=["all", "extract", "transform", "load", "dashboard"], default="all",
                        help="etapa a ejecutar (por defecto, todas en orden)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    setup_logging(ROOT / "data" / "logs")
    data = ROOT / "data"
    stages = {
        "extract": lambda: run(ROOT / "config" / "datasets.yaml", data / "bronze", args.force, args.only),
        "transform": lambda: run_transform(ROOT / "config" / "transform.yaml", data / "bronze",
                                           data / "silver", data / "gold"),
        "load": lambda: run_load(data / "silver", data / "gold"),
        "dashboard": lambda: build_dashboard(data / "dashboard" / "index.html"),
    }
    for name, stage in stages.items():
        if args.stage not in ("all", name):
            continue
        try:
            stage()
        except Exception as exc:  # cualquier fallo detiene el pipeline con un mensaje claro
            log.error("Pipeline detenido en %s: %s", name.upper(), exc, exc_info=log.isEnabledFor(logging.DEBUG))
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
