"""Prueba rápida del pipeline con una muestra pequeña (unas 40 imágenes, ~2 min).

    uv run python scripts/sample_run.py          # descarga N imágenes por grupo y transforma
    uv run python scripts/sample_run.py --n 2

Usa la misma configuración que el pipeline, pero con cuotas pequeñas, y escribe
en data/sample/ para no mezclarse con los datos de verdad.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from etl_extract.run import run as run_extract  # noqa: E402
from etl_transform.run import run as run_transform  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=4, help="imágenes por grupo (por defecto 4)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    out = ROOT / "data" / "sample"
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / "config" / "datasets.yaml").read_text(encoding="utf-8"))
    for source in config.values():
        source["max_blocks"] = 4
        for quota in source["quotas"]:
            quota["n"] = args.n
    small = out / "datasets_sample.yaml"
    small.write_text(yaml.safe_dump(config), encoding="utf-8")

    run_extract(small, out / "bronze")
    result = run_transform(ROOT / "config" / "transform.yaml", out / "bronze", out / "silver", out / "gold")

    print("\nRecuentos:", result["silver"]["counts"])
    summary = pd.read_parquet(out / "gold" / "class_summary.parquet")
    cols = ["source", "label", "model", "n_images", "median_megapixels", "pct_png", "pct_square",
            "pct_exif", "median_jpeg_quality"]
    print(summary[summary["model"] == "all"][cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
