-- Esquema de la etapa Load en PostgreSQL. Se aplica en cada carga y es
-- idempotente (IF NOT EXISTS): crearlo dos veces no cambia nada.
--
--   silver.images            una fila por imagen (= data/silver/images.parquet)
--   gold.*                   las tablas de análisis (el dashboard solo lee Gold)
--   etl.load_runs            una fila por cada carga: cuándo, de qué datos y qué cambió
--
-- Las imágenes NO se guardan aquí: siguen en data/silver/images/ y la base
-- guarda su ruta (silver_path). Las columnas y tipos reflejan SILVER_SCHEMA
-- (etl_transform/silver.py, versión 1.0) y las tablas de etl_transform/gold.py.
-- Si cambian, hay que cambiar también este archivo (Load lo comprueba y avisa).

CREATE SCHEMA IF NOT EXISTS silver;
CREATE SCHEMA IF NOT EXISTS gold;
CREATE SCHEMA IF NOT EXISTS etl;

-- ---------------------------------------------------------------- Silver

CREATE TABLE IF NOT EXISTS silver.images (
    image_id          char(64)         PRIMARY KEY CHECK (image_id ~ '^[0-9a-f]{64}$'),
    source            text             NOT NULL,
    source_record_id  text             NOT NULL,
    label             text             NOT NULL CHECK (label IN ('real', 'fake')),
    is_ai             boolean          NOT NULL,
    model             text             NOT NULL,
    model_family      text             NOT NULL,
    release_date      text             CHECK (release_date ~ '^\d{4}-\d{2}$'),
    caption           text,
    caption_kind      text             NOT NULL,
    caption_lang      text,
    caption_words     integer          NOT NULL CHECK (caption_words >= 0),
    caption_masked    integer          NOT NULL CHECK (caption_masked >= 0),
    format            text             NOT NULL,
    width             integer          NOT NULL CHECK (width > 0),
    height            integer          NOT NULL CHECK (height > 0),
    megapixels        double precision NOT NULL,
    aspect_ratio      double precision NOT NULL,
    file_bytes        bigint           NOT NULL CHECK (file_bytes > 0),
    bits_per_pixel    double precision NOT NULL,
    color_mode        text             NOT NULL,
    has_alpha         boolean          NOT NULL,
    jpeg_quality      integer          CHECK (jpeg_quality BETWEEN 1 AND 100),
    has_exif          boolean          NOT NULL,
    has_gps           boolean          NOT NULL,
    has_camera_info   boolean          NOT NULL,
    brightness        double precision NOT NULL CHECK (brightness BETWEEN 0 AND 1),
    saturation        double precision NOT NULL CHECK (saturation BETWEEN 0 AND 1),
    sharpness         double precision NOT NULL,
    dhash             text             NOT NULL,
    near_duplicate_of char(64)         REFERENCES silver.images (image_id) DEFERRABLE INITIALLY DEFERRED,
    silver_path       text             NOT NULL,
    bronze_snapshot   text             NOT NULL,
    bronze_path       text             NOT NULL,
    UNIQUE (source, source_record_id),
    CHECK (is_ai = (label = 'fake'))
);

-- Los filtros típicos: por fuente, clase y modelo.
CREATE INDEX IF NOT EXISTS images_source_label_model ON silver.images (source, label, model);

-- ---------------------------------------------------------------- Gold
-- La clave primaria de cada tabla es la `key` de data/gold/manifest.json.
-- 'all' en source/label/model = fila de totales.

CREATE TABLE IF NOT EXISTS gold.class_summary (
    source                text             NOT NULL,
    label                 text             NOT NULL,
    model                 text             NOT NULL,
    n_images              bigint           NOT NULL CHECK (n_images > 0),
    median_width          double precision,
    median_height         double precision,
    median_megapixels     double precision,
    median_file_kb        double precision,
    median_bits_per_pixel double precision,
    median_jpeg_quality   double precision,  -- NULL si ninguna imagen del grupo es JPEG
    pct_jpg               double precision CHECK (pct_jpg BETWEEN 0 AND 100),
    pct_png               double precision CHECK (pct_png BETWEEN 0 AND 100),
    pct_square            double precision CHECK (pct_square BETWEEN 0 AND 100),
    pct_exif              double precision CHECK (pct_exif BETWEEN 0 AND 100),
    pct_gps               double precision CHECK (pct_gps BETWEEN 0 AND 100),
    pct_camera_info       double precision CHECK (pct_camera_info BETWEEN 0 AND 100),
    mean_brightness       double precision,
    mean_saturation       double precision,
    median_sharpness      double precision,
    median_caption_words  double precision,
    pct_near_duplicates   double precision CHECK (pct_near_duplicates BETWEEN 0 AND 100),
    PRIMARY KEY (source, label, model)
);

CREATE TABLE IF NOT EXISTS gold.format_distribution (
    source       text             NOT NULL,
    label        text             NOT NULL,
    format       text             NOT NULL,
    n_images     bigint           NOT NULL CHECK (n_images > 0),
    pct_of_class double precision NOT NULL CHECK (pct_of_class BETWEEN 0 AND 100),
    PRIMARY KEY (source, label, format)
);

CREATE TABLE IF NOT EXISTS gold.dimensions (
    source       text             NOT NULL,
    label        text             NOT NULL,
    model        text             NOT NULL,
    width        integer          NOT NULL,
    height       integer          NOT NULL,
    n_images     bigint           NOT NULL CHECK (n_images > 0),
    pct_of_model double precision NOT NULL CHECK (pct_of_model BETWEEN 0 AND 100),
    PRIMARY KEY (source, label, model, width, height)
);

CREATE TABLE IF NOT EXISTS gold.quality_report (
    kind      text   NOT NULL,
    reason    text   NOT NULL,
    n_records bigint NOT NULL CHECK (n_records >= 0),
    PRIMARY KEY (kind, reason)
);

-- Una fila por imagen, solo con las métricas que dibuja el dashboard: sus filtros
-- recalculan medianas, y eso no se puede hacer con tablas ya agregadas.
CREATE TABLE IF NOT EXISTS gold.dashboard_images (
    image_id       char(64)         NOT NULL,
    source         text             NOT NULL,
    label          text             NOT NULL CHECK (label IN ('real', 'fake')),
    model          text             NOT NULL,
    format         text             NOT NULL,
    width          integer          NOT NULL CHECK (width > 0),
    height         integer          NOT NULL CHECK (height > 0),
    file_bytes     bigint           NOT NULL CHECK (file_bytes > 0),
    bits_per_pixel double precision NOT NULL,
    jpeg_quality   integer          CHECK (jpeg_quality BETWEEN 1 AND 100),  -- NULL si no es JPEG
    has_exif       boolean          NOT NULL,
    brightness     double precision NOT NULL CHECK (brightness BETWEEN 0 AND 1),
    saturation     double precision NOT NULL CHECK (saturation BETWEEN 0 AND 1),
    sharpness      double precision NOT NULL,
    caption_words  integer          NOT NULL CHECK (caption_words >= 0),
    PRIMARY KEY (image_id)
);

-- ---------------------------------------------------------------- Trazabilidad

CREATE TABLE IF NOT EXISTS etl.load_runs (
    run_id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    started_at        timestamptz NOT NULL DEFAULT now(),
    finished_at       timestamptz,
    status            text        NOT NULL DEFAULT 'running'
                      CHECK (status IN ('running', 'succeeded', 'failed')),
    schema_version    text,
    silver_created_at timestamptz,
    bronze_snapshots  jsonb,
    code_version      text,
    counts            jsonb,      -- por tabla: filas insertadas, actualizadas, sin cambios y borradas
    error             text
);
