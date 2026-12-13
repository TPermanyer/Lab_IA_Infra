"""Lectura de archivos remotos por trozos (HTTP Range), con reintentos.

Permite abrir un ZIP o un Parquet de varios GB y bajar solo lo necesario.
La política de reintentos adapta la de Alex en la rama `api-de-datos`.
"""

import io
import logging
import os
import time

import httpx

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 5
BACKOFF_BASE = 2.0
BACKOFF_MAX = 60.0
TIMEOUT = 60.0
BUFFER_SIZE = 1024 * 1024
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class ExtractError(Exception):
    """Fallo que detiene la extracción, con un mensaje claro."""


def hf_url(repo: str, revision: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


def make_client() -> httpx.Client:
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return httpx.Client(follow_redirects=True, timeout=TIMEOUT, headers=headers)


class RemoteFile(io.RawIOBase):
    """Archivo remoto de solo lectura en el que se puede saltar de posición."""

    def __init__(self, client: httpx.Client, url: str):
        self._client = client
        self._url = url
        self._pos = 0
        self.size = 0
        self._fetch(0, 0)  # una petición de 1 byte basta para conocer el tamaño

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.size}[whence]
        self._pos = base + offset
        return self._pos

    def readinto(self, buffer) -> int:
        if self._pos >= self.size:
            return 0
        end = min(self._pos + len(buffer), self.size) - 1
        data = self._fetch(self._pos, end)
        buffer[: len(data)] = data
        self._pos += len(data)
        return len(data)

    def _fetch(self, start: int, end: int) -> bytes:
        """Pide los bytes [start, end]; si se corta, continúa donde se quedó."""
        data = bytearray()
        wanted = end - start + 1
        for attempt in range(1, MAX_ATTEMPTS + 1):
            retry_after = None
            try:
                headers = {"Range": f"bytes={start + len(data)}-{end}", "Accept-Encoding": "identity"}
                with self._client.stream("GET", self._url, headers=headers) as resp:
                    resp.raise_for_status()
                    if resp.status_code != 206:
                        raise ExtractError(f"El servidor no admite descargas por trozos: {self._url}")
                    self.size = int(resp.headers["content-range"].rsplit("/", 1)[1])
                    for chunk in resp.iter_bytes():
                        data += chunk
                if len(data) == wanted:
                    return bytes(data)
                error = f"respuesta incompleta ({len(data)} de {wanted} bytes)"
                if len(data) > wanted:
                    data.clear()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status not in RETRYABLE_STATUS:
                    raise ExtractError(f"HTTP {status} al descargar {self._url}") from exc
                error = f"HTTP {status}"
                retry_after = exc.response.headers.get("retry-after")
            except httpx.TransportError as exc:
                error = f"{type(exc).__name__}: {exc}"
            if attempt < MAX_ATTEMPTS:
                wait = min(BACKOFF_BASE * 2 ** (attempt - 1), BACKOFF_MAX)
                if retry_after and retry_after.isdigit():
                    wait = min(float(retry_after), BACKOFF_MAX)
                log.warning("%s; reintento %d/%d en %.0f s", error, attempt, MAX_ATTEMPTS - 1, wait)
                time.sleep(wait)
        raise ExtractError(f"Agotados los {MAX_ATTEMPTS} intentos con {self._url}: {error}")


def open_remote(client: httpx.Client, url: str) -> io.BufferedReader:
    return io.BufferedReader(RemoteFile(client, url), BUFFER_SIZE)
