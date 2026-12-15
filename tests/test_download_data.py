"""Resumable download in scripts/download_data.py (no network: curl and requests are faked)."""

import shutil
import subprocess

import pytest

from scripts import download_data as dd

PAYLOAD = b"0123456789" * 1000


def _fake_curl(monkeypatch, chunks):
    """Each curl call appends the next chunk to -o; returns 28 (stalled) until the payload is whole."""
    calls = []

    def run(cmd, *args, **kwargs):
        calls.append(cmd)
        out = cmd[cmd.index("-o") + 1]
        with open(out, "ab") as f:
            f.write(chunks[len(calls) - 1])
        with open(out, "rb") as f:
            done = f.read() == PAYLOAD
        return subprocess.CompletedProcess(cmd, 0 if done else 28)

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/curl")
    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_curl_resumes_after_stalls(tmp_path, monkeypatch):
    calls = _fake_curl(monkeypatch, [PAYLOAD[:3000], PAYLOAD[3000:7000], PAYLOAD[7000:]])
    dest = dd.download_file("https://example.invalid/a.zip", tmp_path / "a.zip")
    assert dest.read_bytes() == PAYLOAD
    assert not (tmp_path / "a.zip.part").exists()
    assert len(calls) == 3
    assert all("-C" in c and "--speed-limit" in c and "--speed-time" in c for c in calls)


class _Response:
    def __init__(self, body, status):
        self.body, self.status_code = body, status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield self.body


@pytest.mark.parametrize("status", [206, 200])
def test_requests_fallback_keeps_partial_bytes(tmp_path, monkeypatch, status):
    monkeypatch.setattr(dd, "CURL_ATTEMPTS", 2)
    _fake_curl(monkeypatch, [PAYLOAD[:2000], PAYLOAD[2000:4000]])
    seen = {}

    def get(url, stream, headers, timeout):
        seen["range"], seen["timeout"] = headers.get("Range"), timeout
        return _Response(PAYLOAD[4000:] if status == 206 else PAYLOAD, status)

    monkeypatch.setattr(dd.requests, "get", get)
    dest = dd.download_file("https://example.invalid/a.zip", tmp_path / "a.zip")
    assert seen["range"] == "bytes=4000-"
    assert seen["timeout"][1] == dd.STALL_SECONDS
    assert dest.read_bytes() == PAYLOAD  # 206 appends, 200 (Range ignored) restarts


def test_failed_download_leaves_no_final_file(tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "CURL_ATTEMPTS", 1)
    _fake_curl(monkeypatch, [PAYLOAD[:10]])

    def get(*args, **kwargs):
        raise dd.requests.ConnectionError("down")

    monkeypatch.setattr(dd.requests, "get", get)
    with pytest.raises(dd.requests.ConnectionError):
        dd.download_file("https://example.invalid/a.zip", tmp_path / "a.zip")
    assert not (tmp_path / "a.zip").exists()
    assert (tmp_path / "a.zip.part").read_bytes() == PAYLOAD[:10]


def test_non_retryable_curl_error_is_not_retried(tmp_path, monkeypatch):
    calls = []

    def run(cmd, *args, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 22)  # HTTP error such as 404

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/curl")
    monkeypatch.setattr(subprocess, "run", run)

    def get(*args, **kwargs):
        raise dd.requests.HTTPError("404")

    monkeypatch.setattr(dd.requests, "get", get)
    with pytest.raises(dd.requests.HTTPError):
        dd.download_file("https://example.invalid/a.zip", tmp_path / "a.zip")
    assert len(calls) == 1
    assert not (tmp_path / "a.zip").exists()


def test_inspect_csv_reads_timestamp_column_not_index(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "Unnamed: 0,timestamp,TP2\n"
        "0,2020-02-01 00:00:00,1.0\n"
        "10,2020-09-01 03:59:50,2.0\n\n",
        encoding="utf-8",
    )
    info = dd.inspect_csv(csv_path)
    assert info["data_rows"] == 2
    assert info["first_timestamp"] == "2020-02-01 00:00:00"
    assert info["last_timestamp"] == "2020-09-01 03:59:50"
