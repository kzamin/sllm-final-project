from __future__ import annotations

import time

import pytest

from sllm.storage import Storage, StorageError, call_with_retry


def test_folder_roundtrip(tmp_path):
    local = tmp_path / "local"
    remote = tmp_path / "remote"
    storage = Storage(local, remote)
    storage.write_text_remote("runs/job/shard_0000.jsonl", "{\"id\": \"a\"}\n")
    assert storage.exists("runs/job/shard_0000.jsonl")
    assert storage.list("runs/job") == ["shard_0000.jsonl"]
    other = tmp_path / "other"
    pulled = Storage(other, remote)
    assert not pulled.local_path("runs/job/shard_0000.jsonl").exists()
    pulled.pull("runs/job/shard_0000.jsonl")
    assert pulled.local_path("runs/job/shard_0000.jsonl").read_text(encoding="utf-8") == "{\"id\": \"a\"}\n"
    storage.delete("runs/job/shard_0000.jsonl")
    assert not storage.exists("runs/job/shard_0000.jsonl")
    assert storage.list("runs/missing") == []


def test_atomic_write_replaces_and_leaves_no_tmp(tmp_path):
    path = tmp_path / "dir" / "shard_0000.jsonl"
    Storage.atomic_write(path, "one")
    Storage.atomic_write(path, "two")
    assert path.read_text(encoding="utf-8") == "two"
    assert not path.with_name(path.name + ".tmp").exists()


def test_directory_push_and_pull(tmp_path):
    local = tmp_path / "local"
    remote = tmp_path / "remote"
    storage = Storage(local, remote)
    folder = storage.local_path("runs/train/checkpoints/checkpoint-5")
    folder.mkdir(parents=True)
    (folder / "weights.bin").write_text("abc", encoding="utf-8")
    storage.push("runs/train/checkpoints/checkpoint-5")
    dest_root = tmp_path / "fresh"
    Storage(dest_root, remote).pull("runs/train/checkpoints/checkpoint-5")
    assert (dest_root / "runs/train/checkpoints/checkpoint-5/weights.bin").read_text(encoding="utf-8") == "abc"


def test_missing_remote_raises(tmp_path):
    storage = Storage(tmp_path / "local", tmp_path / "remote")
    with pytest.raises(StorageError):
        storage.pull("no/such.txt")


def test_retry_then_raise(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    calls = {"n": 0}

    def boom():
        calls["n"] += 1
        raise StorageError("nope")

    with pytest.raises(StorageError):
        call_with_retry(boom, attempts=3, base_delay=0)
    assert calls["n"] == 3


def test_retry_succeeds_on_second_try(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise StorageError("transient")
        return "ok"

    assert call_with_retry(flaky, attempts=3, base_delay=0) == "ok"
