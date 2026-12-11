"""Punto de entrada del pipeline.

    uv run python main.py            # descarga lo que falte
    uv run python main.py --force    # repite la descarga
"""

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from etl_extract.run import SOURCES, run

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
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    setup_logging(ROOT / "data" / "logs")
    try:
        run(ROOT / "config" / "datasets.yaml", ROOT / "data" / "bronze", args.force, args.only)
    except Exception as exc:  # cualquier fallo detiene el pipeline con un mensaje claro
        log.error("Pipeline detenido en EXTRACT: %s", exc, exc_info=log.isEnabledFor(logging.DEBUG))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
