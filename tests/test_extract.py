"""Tests de Extract y Bronze, sin conexión: un servidor falso responde a las peticiones."""

import hashlib
import io
import json

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from etl_extract import parquet_source, remote, run
from etl_extract.bronze import Snapshot, find_snapshot
from etl_extract.remote import ExtractError, RemoteFile


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    waits = []
    monkeypatch.setattr(remote.time, "sleep", waits.append)
    return waits


def serve(content: bytes, problems=()):
    """Cliente cuyo servidor da primero los fallos de `problems` y luego `content` por trozos."""
    pending = list(problems)

    def handler(request):
        start, end = map(int, request.headers["range"].removeprefix("bytes=").split("-"))
        part = content[start : end + 1]
        headers = {"content-range": f"bytes {start}-{end}/{len(content)}"}
        if pending:
            problem = pending.pop(0)
            if isinstance(problem, httpx.Response):
                return problem
            if isinstance(problem, Exception):
                raise problem
            part = part[:problem]  # int: se corta tras tantos bytes
        return httpx.Response(206, content=part, headers=headers)

    return httpx.Client(transport=httpx.MockTransport(handler))


# --- descarga con reintentos ---

def test_reads_any_position():
    f = RemoteFile(serve(b"0123456789"), "http://x")
    f.seek(-3, io.SEEK_END)
    assert f.read(10) == b"789"
    assert f.read(10) == b""


@pytest.mark.parametrize("problem", [
    httpx.Response(503), httpx.Response(429), httpx.ReadTimeout("lento"), httpx.ConnectError("sin red"),
])
def test_retries_temporary_errors(problem, waits):
    f = RemoteFile(serve(b"0123456789", [problem]), "http://x")
    assert f.read() == b"0123456789"
    assert len(waits) == 1


def test_resumes_after_cut_connection():
    f = RemoteFile(serve(b"0123456789"), "http://x")
    f._client = serve(b"0123456789", [4])
    assert f._fetch(0, 9) == b"0123456789"


def test_waits_what_the_server_asks(waits):
    RemoteFile(serve(b"x", [httpx.Response(429, headers={"retry-after": "17"})]), "http://x")
    assert waits == [17]


def test_does_not_retry_permanent_errors(waits):
    with pytest.raises(ExtractError, match="404"):
        RemoteFile(serve(b"x", [httpx.Response(404)]), "http://x")
    assert waits == []


def test_gives_up_after_max_attempts(waits):
    with pytest.raises(ExtractError, match="Agotados"):
        RemoteFile(serve(b"x", [httpx.Response(503)] * 5), "http://x")
    assert len(waits) == 4


# --- Bronze ---

def test_snapshot_keeps_original_bytes_and_dates_files(tmp_path):
    s = Snapshot(tmp_path, "fuente", {"a": 1})
    s.add("grupo", "foto.jpg", b"bytes", {"origen": "x"})
    path = s.finish()
    assert (path / "images/grupo/foto.jpg").read_bytes() == b"bytes"
    record = json.loads((path / f"metadata_{path.name}.jsonl").read_text())
    assert record["origen"] == "x"
    assert record["bronze_sha256"] == hashlib.sha256(b"bytes").hexdigest()
    assert json.loads((path / f"manifest_{path.name}.json").read_text())["records"] == 1


def test_unfinished_snapshot_does_not_count(tmp_path):
    Snapshot(tmp_path, "fuente", {"a": 1}).add("g", "f.jpg", b"x", {})
    assert find_snapshot(tmp_path, "fuente", {"a": 1}) is None


def test_snapshot_is_found_only_with_same_config(tmp_path):
    path = Snapshot(tmp_path, "fuente", {"a": 1}).finish()
    assert find_snapshot(tmp_path, "fuente", {"a": 1}) == path
    assert find_snapshot(tmp_path, "fuente", {"a": 2}) is None


def test_second_snapshot_never_overwrites_the_first(tmp_path):
    first = Snapshot(tmp_path, "fuente", {}).finish()
    second = Snapshot(tmp_path, "fuente", {}).finish()
    assert first != second and first.exists() and second.exists()


def test_malicious_names_stay_inside_bronze(tmp_path):
    s = Snapshot(tmp_path / "bronze", "fuente", {})
    s.add("../../g", "../../../fuera.jpg", b"x", {})
    assert (s.finish() / "images/g/fuera.jpg").exists()


# --- Parquet (OpenFake y Defactify) ---

OPENFAKE = {"repo": "r", "revision": "v", "files": "f{}.parquet", "n_files": 1, "max_blocks": 3, "seed": 1,
            "image_column": "image", "sha256_column": "image_sha256", "id_column": "row_id",
            "quotas": [{"name": "gen", "where": {"model": "gen", "type": "base"}, "n": 2}]}


def make_parquet(rows) -> bytes:
    table = pa.Table.from_pylist([{
        "image": {"bytes": data, "path": "x.jpg"}, "model": model, "type": kind, "row_id": f"id{i}",
        "image_sha256": sha or hashlib.sha256(data).hexdigest(), "label": "fake",
    } for i, (model, kind, data, sha) in enumerate(rows)])
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    return buffer.getvalue()


def test_filters_and_verifies_fingerprint(tmp_path):
    png = b"\x89PNG123"
    rows = [("otro", "base", png, None), ("gen", "video", png, None), ("gen", "base", b"rota", "mal"),
            ("gen", "Base", png, None), ("gen", "base", b"\xff\xd8\xff1", None)]
    s = Snapshot(tmp_path, "openfake", OPENFAKE)
    parquet_source.extract(serve(make_parquet(rows)), OPENFAKE, s)
    assert s.counts == {"gen": 2} and s.failed == 1
    path = s.finish()
    assert {p.name for p in path.glob("images/gen/*")} == {"id3.png", "id4.jpg"}
    assert "image" not in json.loads((path / f"metadata_{path.name}.jsonl").read_text().splitlines()[0])


def test_numeric_labels_without_id_or_fingerprint(tmp_path):
    table = pa.Table.from_pylist([{"Image": {"bytes": b"\xff\xd8\xff" + bytes([i])}, "Label_B": i % 2,
                                   "Caption": f"foto {i}"} for i in range(6)])
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    config = {"repo": "r", "revision": "v", "files": "d{}.parquet", "n_files": 1, "max_blocks": 1, "seed": 1,
              "image_column": "Image", "quotas": [{"name": "coco", "where": {"Label_B": 0}, "n": 3}]}
    s = Snapshot(tmp_path, "defactify", config)
    parquet_source.extract(serve(buffer.getvalue()), config, s)
    path = s.finish()
    records = [json.loads(line) for line in (path / f"metadata_{path.name}.jsonl").read_text().splitlines()]
    assert [r["Caption"] for r in records] == ["foto 0", "foto 2", "foto 4"]
    assert {p.name for p in path.glob("images/coco/*")} == {"d0_b0_0.jpg", "d0_b0_2.jpg", "d0_b0_4.jpg"}


def test_fails_if_there_are_not_enough(tmp_path):
    with pytest.raises(ExtractError, match="gen"):
        parquet_source.extract(serve(make_parquet([("gen", "base", b"x", None)])), OPENFAKE,
                               Snapshot(tmp_path, "openfake", OPENFAKE))


# --- etapa completa ---

def test_running_twice_does_not_download_again(tmp_path, monkeypatch):
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({"openfake": OPENFAKE}))
    data = make_parquet([("gen", "base", b"a", None), ("gen", "base", b"b", None)])
    monkeypatch.setattr(run, "make_client", lambda: serve(data))
    first = run.run(config, tmp_path / "bronze", only="openfake")
    monkeypatch.setattr(run, "make_client", lambda: serve(b"", [httpx.Response(404)]))
    assert run.run(config, tmp_path / "bronze", only="openfake") == first
