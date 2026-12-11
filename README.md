# Visual Trust Lab

¿En qué se diferencian las imágenes reales de las generadas por IA, y qué sesgos
de los datasets podrían engañar a un detector?

**Estado:** hechas las etapas Extract y Bronze. Faltan Transform, Load y el dashboard.

## Cómo ejecutarlo

Hace falta [uv](https://docs.astral.sh/uv/) (instala Python y las dependencias).

```bash
uv run python main.py
```

Descarga unas 1.000 imágenes (unos 10 minutos). Si se ejecuta otra vez, no vuelve a descargar nada.

## De dónde salen los datos

| Fuente | Reales | IA | Licencia |
|---|---|---|---|
| [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake), split `test` | 250: ImageNet, DOCCI | 250: FLUX.2, Z-Image, Midjourney 7 | CC BY-NC 4.0 |
| [Defactify](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset) | 250: COCO | 250: SD 2.1, SDXL, SD 3, DALL-E 3, Midjourney 6 | No declarada: solo uso académico |

En Defactify, cada imagen de IA se generó con la descripción de una foto real de COCO,
así que el contenido es comparable.

Qué se descarga, cuánto y por qué se excluye el resto está en
[`config/datasets.yaml`](config/datasets.yaml). La versión de cada dataset y la muestra
están fijadas, así que todo el mundo obtiene las mismas imágenes.

## Capa Bronze

```
data/                                  (no se sube a GitHub)
├── bronze/<fuente>/<fecha>/
│   ├── images/<clase o modelo>/       imágenes originales, sin tocar
│   ├── metadata_<fecha>.jsonl         una línea por imagen
│   └── manifest_<fecha>.json          origen, fecha, recuentos y configuración
└── logs/etl_<fecha>.log
```

En Bronze no se limpia nada: los duplicados, las etiquetas y los datos personales se
tratan en Silver.

## Tests

```bash
uv run pytest
```
