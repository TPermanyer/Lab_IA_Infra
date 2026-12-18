# Visual Trust Lab

¿En qué se diferencian las imágenes reales de las generadas por IA, y qué sesgos
de los datasets podrían engañar a un detector?

**Estado:** hechas Extract (Bronze), Transform (Silver y Gold), Load (PostgreSQL) y el dashboard.

## Cómo ejecutarlo desde cero

Hace falta Git, Python 3.11, 3.12 o 3.13 (con 3.14 o superior `pyarrow` no se instala) y
[Docker](https://docs.docker.com/get-docker/) para la base de datos PostgreSQL. La versión de
Python recomendada está en `.python-version`.

1. Clonar el repositorio en la versión entregada:

   ```bash
   git clone https://github.com/TPermanyer/Lab_IA_Infra.git
   cd Lab_IA_Infra
   git checkout v1.0
   ```

2. Instalar las dependencias, con una de estas dos opciones:

   - Con [uv](https://docs.astral.sh/uv/getting-started/installation/) (recomendado; descarga
     Python 3.13 si no está instalado y usa las versiones exactas de `uv.lock`):

     ```bash
     uv sync
     ```

   - Sin uv, con las mismas versiones fijadas en `requirements.txt`:

     ```bash
     python3.13 -m venv .venv
     source .venv/bin/activate          # en Windows: .venv\Scripts\activate
     pip install -r requirements.txt pytest
     ```

3. (Opcional) Copiar `.env.example` a `.env`. Solo hace falta poner un `HF_TOKEN` de Hugging
   Face si la descarga da errores 429, o cambiar las variables `POSTGRES_*` si se usa otro
   servidor de PostgreSQL; el archivo `.env` no se sube a GitHub.

4. Arrancar PostgreSQL (la primera vez descarga la imagen de Docker):

   ```bash
   docker compose up -d
   ```

5. Ejecutar el pipeline entero:

   ```bash
   uv run python main.py              # o, con el entorno activado: python main.py
   ```

   La primera vez descarga unas 1.000 imágenes (unos 6 minutos), crea `data/bronze`,
   `data/silver` y `data/gold` y lo carga en PostgreSQL. Si se ejecuta otra vez, no vuelve a
   descargar nada. Si una etapa falla, el pipeline se para con un mensaje que dice en cuál.

6. Comprobar que todo funciona:

   ```bash
   uv run pytest                      # o: python -m pytest
   ```

Otras órdenes útiles:

```bash
uv run python main.py --stage extract     # solo descarga a Bronze
uv run python main.py --stage transform   # reconstruye Silver y Gold desde Bronze, sin red
uv run python main.py --stage load        # carga Silver y Gold en PostgreSQL
uv run python main.py --stage dashboard   # regenera data/dashboard/index.html desde PostgreSQL
uv run python scripts/sample_run.py       # prueba rápida con ~40 imágenes en data/sample/
docker compose exec postgres psql -U vtl visual_trust   # consola SQL de la base
docker compose down                       # para PostgreSQL (con -v borra también sus datos)
```

Los datos no están en GitHub: los genera el paso 5. Las versiones de los datasets y la muestra
están fijadas en `config/datasets.yaml`, así que cualquiera obtiene las mismas imágenes.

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

## Transform: capas Silver y Gold

Código en [`etl_transform/`](etl_transform), configuración en
[`config/transform.yaml`](config/transform.yaml). Solo lee Bronze: si hay un bug, se arregla
y se reconstruye sin volver a descargar.

```
data/silver/
├── images.parquet        una fila por imagen, esquema fijo (versión en manifest.json)
├── images/<id[:2]>/<id>.jpg   imagen normalizada: RGB, 256x256, JPEG q95, sin EXIF
├── rejected.jsonl        lo que no ha llegado a Silver y el motivo
└── manifest.json         Bronze usado, versión del código y de la configuración, recuentos
data/gold/
├── class_summary.parquet        reales vs IA por fuente/modelo: tamaño, compresión, EXIF, color...
├── format_distribution.parquet  formato de archivo por clase (sesgo PNG/JPEG)
├── dimensions.parquet           resoluciones por modelo (p. ej. siempre 1024x1024)
├── quality_report.parquet       leídos, filtrados, en cuarentena y duplicados
├── dashboard_images.parquet     una fila por imagen, solo con las métricas del dashboard
└── manifest.json                tablas, claves (para que Load haga upserts) y origen
```

Qué se hace y por qué:

| Paso | Decisión |
|---|---|
| Identificar un registro | `image_id` = SHA-256 de los bytes originales. Defactify no tiene id y la misma foto puede estar en dos fuentes; el contenido sí identifica la imagen. |
| Duplicados | Misma imagen o mismo id de la fuente: se queda la primera (orden fijo). Misma imagen con etiquetas distintas: cuarentena. Casi duplicados (dHash, distancia ≤ 4): se marcan en `near_duplicate_of`, no se borran. |
| Normalizar texto | ftfy arregla la codificación (OpenFake trae "â€”" en vez de "—"), Unicode NFC, espacios y caracteres invisibles fuera, mayúscula inicial. Modelos y etiquetas en minúsculas (`Base` → `base`). |
| URLs | Se sustituyen por `<URL>`: no aportan al análisis y pueden identificar a alguien. |
| Filtrar | Tipos que no son imagen (vídeo) se descartan. Textos que no están en inglés: se borra el texto pero se mantiene la imagen. |
| GDPR | Ninguna fuente tiene ids de usuario. En los prompts, correos → `<EMAIL>` y @usuarios → `<USER>` (se enmascaran, no se hace hash, porque no hace falta enlazarlos). De la imagen solo se guarda *si* tiene EXIF, GPS o datos de cámara, nunca su contenido, y las imágenes de Silver no llevan EXIF. Se descarta `original_path` (nombres de archivo de la fuente). |
| Calidad | Campos obligatorios, etiquetas válidas y coherentes (`label` vs `type` en OpenFake, `Label_A` vs `Label_B` en Defactify), huella SHA-256 igual a la de Bronze, imagen decodificable, entre 64 px y 16.384 px, fecha `YYYY-MM`. Lo que falla va a cuarentena (`rejected.jsonl`) con el motivo. Si más del 5 % falla, el pipeline se para y el Silver anterior queda intacto. |
| Imágenes | Antes de tocarlas se miden formato, tamaño, compresión, calidad JPEG y EXIF. Después todas se normalizan igual, para que un detector no pueda guiarse por el formato o el tamaño. |

Ejemplo de una fila de Silver (texto recortado):

```json
{"image_id": "27c24f98dd21…", "source": "openfake", "source_record_id": "openfake-1a8e7fb0e1f443bdbe3168e5779fc952",
 "label": "fake", "is_ai": true, "model": "flux.2-klein-9b", "model_family": "flux",
 "caption": "This is a movie poster featuring a central romantic couple…", "caption_kind": "qwen_caption",
 "caption_lang": "en", "format": "jpg", "width": 1024, "height": 1024, "jpeg_quality": 95,
 "has_exif": false, "brightness": 0.4086, "saturation": 0.3729, "dhash": "e098dc96b39b8ca3",
 "silver_path": "images/27/27c24f98dd21….jpg", "bronze_path": "images/flux.2-klein-9b/openfake-1a8e….jpg"}
```

## Load: PostgreSQL

Código en [`etl_load/`](etl_load), esquema en [`etl_load/schema.sql`](etl_load/schema.sql) y
servidor en [`docker-compose.yml`](docker-compose.yml). Solo lee Silver y Gold: no descarga
ni transforma nada.

```
PostgreSQL 16 (base visual_trust)
├── silver.images            una fila por imagen, como data/silver/images.parquet
├── gold.class_summary       las cinco tablas de data/gold
├── gold.format_distribution
├── gold.dimensions
├── gold.quality_report
├── gold.dashboard_images    una fila por imagen con las métricas que dibuja el dashboard
└── etl.load_runs            una fila por carga: cuándo, de qué datos, qué ha cambiado y si ha ido bien
```

Qué se hace y por qué:

| Paso | Decisión |
|---|---|
| Dónde | PostgreSQL en Docker: una base de datos de verdad (servidor, varios clientes a la vez, permisos) que se levanta con una orden y no depende de ninguna cuenta en la nube. |
| Imágenes | Se quedan en `data/silver/images/`; la base guarda la ruta (`silver_path`). Guardar archivos binarios en la base la haría pesada sin aportar nada al análisis. |
| Esquema | Explícito en `schema.sql`, con tipos, claves primarias y restricciones (`label` solo `real`/`fake`, porcentajes entre 0 y 100, `is_ai` coherente con `label`, `near_duplicate_of` apunta a una imagen que existe). La base rechaza datos incoherentes por sí misma. Las claves de Gold son las de `data/gold/manifest.json`. |
| Cómo se carga | Cada tabla es un espejo de su Parquet: COPY a una tabla temporal, upsert por clave (`INSERT ... ON CONFLICT DO UPDATE`, solo de las filas que han cambiado) y borrado de las filas que ya no están. Ejecutarlo dos veces no cambia nada (idempotente). |
| Si algo falla | Todo va en una transacción: o se carga todo o nada, y la base queda como estaba. El fallo queda registrado en `etl.load_runs`. |
| Comprobaciones | Antes de cargar: que Silver tiene la versión de esquema que espera Load, que Gold sale de ese mismo Silver y que las columnas del Parquet coinciden con las de la base. Después: que cada tabla tiene tantas filas como su Parquet. |
| Credenciales | En `.env` (variables `POSTGRES_*`); los valores por defecto coinciden con los de `docker-compose.yml`. La contraseña de ejemplo es solo para uso local. |

Ejemplo de consulta:

```sql
SELECT source, model, n_images, pct_png, pct_square, pct_exif
FROM gold.class_summary
WHERE label = 'fake' AND model <> 'all'
ORDER BY source, model;
```

## Dashboard

`python main.py` acaba generando `data/dashboard/index.html`: un único archivo que se abre con doble
clic en el navegador (necesita internet para cargar ECharts). Código en [`dashboard/`](dashboard).

Solo lee la capa Gold de PostgreSQL: `gold.dashboard_images` y `gold.quality_report`. La primera tiene
una fila por imagen porque los filtros recalculan medianas en el navegador, y la mediana de un grupo no
se puede sacar de las medianas de sus partes. En el HTML solo van métricas, sin textos ni imágenes. Al
hacer clic en una barra o en una fila se filtra por ese modelo.

## Tests

```bash
uv run pytest
```

Hay 58 tests: 18 de Extract, 26 de Transform, 13 de Load y 1 del dashboard. Los 5 tests de integración de
Load crean una base temporal en el PostgreSQL de `docker compose up -d` y la borran al
acabar; si PostgreSQL no está arrancado, se saltan solos.
