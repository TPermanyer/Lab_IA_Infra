"""Inspección y normalización de imágenes.

De cada imagen original (Bronze) se extraen sus características (formato,
tamaño, compresión, EXIF...) ANTES de tocarla: son justo las diferencias entre
reales e IA que queremos estudiar. Después se genera la versión normalizada de
Silver: RGB, recortada a un cuadrado, redimensionada y recodificada igual para
todas, sin EXIF. Así un futuro detector no puede "hacer trampa" mirando el
formato, el tamaño o los metadatos.
"""

import io
import warnings

import numpy as np
from PIL import Image, ImageOps

# Tabla de cuantización de luminancia estándar de JPEG (IJG, calidad 50).
_STD_LUMA_SUM = sum([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
])

EXIF_GPS_IFD = 0x8825
EXIF_MAKE, EXIF_MODEL = 0x010F, 0x0110


class ImageError(ValueError):
    """La imagen no se puede usar; el mensaje es el motivo de la cuarentena."""


def open_image(data: bytes, cfg: dict) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        width, height = img.size
    except Exception as exc:
        raise ImageError(f"no_decodificable: {type(exc).__name__}") from exc
    if min(width, height) < cfg["min_side"]:
        raise ImageError(f"demasiado_pequena: {width}x{height}")
    if max(width, height) > cfg["max_side"] or width * height > cfg["max_megapixels"] * 1e6:
        raise ImageError(f"demasiado_grande: {width}x{height}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            img.load()  # decodifica entera: detecta archivos truncados
    except Exception as exc:
        raise ImageError(f"no_decodificable: {type(exc).__name__}") from exc
    return img


def jpeg_quality(img: Image.Image) -> int | None:
    """Calidad JPEG aproximada (1-100) a partir de la tabla de luminancia."""
    tables = getattr(img, "quantization", None)
    if img.format != "JPEG" or not tables:
        return None
    scale = sum(tables[min(tables)]) * 100 / _STD_LUMA_SUM
    quality = (200 - scale) / 2 if scale <= 100 else 5000 / scale
    return int(round(min(max(quality, 1), 100)))


def describe(img: Image.Image, n_bytes: int) -> dict:
    """Características de la imagen original."""
    width, height = img.size
    exif = img.getexif()
    return {
        "format": (img.format or "unknown").lower().replace("jpeg", "jpg"),
        "width": width,
        "height": height,
        "megapixels": round(width * height / 1e6, 4),
        "aspect_ratio": round(width / height, 4),
        "file_bytes": n_bytes,
        "bits_per_pixel": round(n_bytes * 8 / (width * height), 4),
        "color_mode": img.mode,
        "has_alpha": img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info,
        "jpeg_quality": jpeg_quality(img),
        # Solo se guarda SI hay EXIF/GPS/cámara, nunca su contenido (GDPR).
        "has_exif": len(exif) > 0,
        "has_gps": bool(exif.get_ifd(EXIF_GPS_IFD)),
        "has_camera_info": EXIF_MAKE in exif or EXIF_MODEL in exif,
    }


def normalize(img: Image.Image, size: int) -> Image.Image:
    """RGB, orientación EXIF aplicada, recorte central y size x size píxeles."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        img = Image.new("RGB", rgba.size, (255, 255, 255))
        img.paste(rgba, mask=rgba.getchannel("A"))
    else:
        img = img.convert("RGB")
    return ImageOps.fit(img, (size, size), Image.Resampling.LANCZOS)


def encode(img: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)  # sin exif=: no se copia ningún metadato
    return buffer.getvalue()


def dhash(img: Image.Image) -> str:
    """Huella perceptual de 64 bits: casi igual para la misma foto recomprimida."""
    small = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def color_stats(img: Image.Image) -> dict:
    """Brillo, saturación y nitidez de la imagen normalizada (todas al mismo tamaño)."""
    gray = np.asarray(img.convert("L"), dtype=np.float64)
    sat = np.asarray(img.convert("HSV").getchannel("S"), dtype=np.float64)
    lap = gray[1:-1, :-2] + gray[1:-1, 2:] + gray[:-2, 1:-1] + gray[2:, 1:-1] - 4 * gray[1:-1, 1:-1]
    return {
        "brightness": round(float(gray.mean()) / 255, 4),
        "saturation": round(float(sat.mean()) / 255, 4),
        "sharpness": round(float(lap.var()), 2),
    }


def hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()
