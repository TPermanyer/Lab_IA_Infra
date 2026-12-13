"""Normalización y anonimización de texto (prompts y descripciones).

Orden: arreglar la codificación, enmascarar datos personales y URLs, limpiar
espacios y caracteres de control, y detectar si el texto está en inglés.
"""

import re
import unicodedata

import ftfy

URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
EMAIL = re.compile(r"(?i)\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
HANDLE = re.compile(r"(?<![\w@<])@[A-Za-z0-9_][A-Za-z0-9_.]{1,29}")
CONTROL = re.compile(r"[\u0000-\u0008\u000b-\u001f\u007f-\u009f​-‏﻿]")
SPACES = re.compile(r"\s+")
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")

# Palabras muy frecuentes en inglés: basta con ellas para distinguir un prompt
# en inglés de uno en otro idioma, sin añadir un modelo de idioma.
EN_STOPWORDS = frozenset("""
a an the and or of in on at to with for from by is are was were be been it its this that
these those as into over under while her his their there no not but some very
""".split())


def clean(text: str | None) -> tuple[str | None, int]:
    """Devuelve el texto limpio y cuántos elementos se han enmascarado.

    - Codificación: ftfy repara el "mojibake" (p. ej. "â€”" -> "—"), luego NFC.
    - GDPR: correos -> <EMAIL>, @usuarios -> <USER>. Se enmascaran en lugar de
      hacer hash porque no necesitamos enlazarlos entre registros.
    - URLs -> <URL>: no aportan nada al análisis y pueden identificar a alguien.
    - Espacios repetidos, saltos de línea y caracteres invisibles fuera.
    - Mayúscula inicial, para que las descripciones de COCO ("a toilet sits...")
      y las de OpenFake se vean igual.
    """
    if text is None:
        return None, 0
    text = unicodedata.normalize("NFC", ftfy.fix_text(str(text)))
    masked = 0
    for pattern, token in ((URL, "<URL>"), (EMAIL, "<EMAIL>"), (HANDLE, "<USER>")):
        text, n = pattern.subn(token, text)
        masked += n
    text = SPACES.sub(" ", CONTROL.sub(" ", text)).strip()
    if not text:
        return None, masked
    return text[0].upper() + text[1:], masked


def words(text: str | None) -> list[str]:
    return WORD.findall(text or "")


def language(text: str | None) -> str | None:
    """'en', 'other' o None si no hay texto o es demasiado corto para decidir."""
    tokens = [w.lower() for w in words(text)]
    if len(tokens) < 4:
        return None
    latin = sum(all(ord(c) < 0x250 for c in w) for w in tokens) / len(tokens)
    stop = sum(w in EN_STOPWORDS for w in tokens) / len(tokens)
    return "en" if latin > 0.9 and stop >= 0.08 else "other"


def slug(value) -> str | None:
    """Valores categóricos en minúsculas y sin espacios: 'Midjourney 7' -> 'midjourney-7'."""
    if value is None:
        return None
    value = SPACES.sub("-", str(value).strip().lower())
    return value or None
