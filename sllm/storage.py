"""Push, pull, and list files on a gs:// bucket or a plain folder.

A remote file that exists is complete. Writers put bytes into a sibling
``.tmp`` file and ``os.replace`` it before uploading.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path


class StorageError(RuntimeError):
    pass


def run_cmd(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True)


def call_with_retry(fn, attempts: int = 3, base_delay: float = 1.0):
    """Call ``fn`` up to ``attempts`` times. The last failure is raised."""
    delay = base_delay
    last: BaseException | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last = exc
            if attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise last  # pragma: no cover


def _not_found(text: str) -> bool:
    low = text.lower()
    return (
        "matched no objects" in low
        or "no urls matched" in low
        or "not found" in low
        or "does not exist" in low
    )


class Storage:
    def __init__(self, local: str | Path, remote: str):
        self.local = Path(local).expanduser()
        self.remote = str(remote).rstrip("/")
        self.is_gcs = self.remote.startswith("gs://")

    def local_path(self, rel_path: str) -> Path:
        rel = rel_path.strip("/")
        return self.local if not rel else self.local / rel

    def remote_path(self, rel_path: str) -> Path:
        if self.is_gcs:
            raise StorageError("remote_path is only valid for a folder remote")
        rel = rel_path.strip("/")
        return Path(self.remote) if not rel else Path(self.remote) / rel

    def remote_uri(self, rel_path: str) -> str:
        rel = rel_path.strip("/")
        return self.remote if not rel else f"{self.remote}/{rel}"

    @staticmethod
    def atomic_write(local_path: str | Path, text: str) -> None:
        path = Path(local_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    def push(self, rel_path: str) -> None:
        src = self.local_path(rel_path)
        if not src.exists():
            raise FileNotFoundError(src)
        if self.is_gcs:
            dest = self.remote_uri(rel_path)
            args = ["rsync", "-r", str(src), dest] if src.is_dir() else ["cp", str(src), dest]
            self._gcloud(args, allow_missing=False)
        else:
            self._folder_copy(src, self.remote_path(rel_path))

    def pull(self, rel_path: str) -> None:
        dest = self.local_path(rel_path)
        if self.is_gcs:
            self._gcs_pull(rel_path, dest)
        else:
            src = self.remote_path(rel_path)
            if not src.exists():
                raise StorageError(f"remote path not found: {src}")
            self._folder_copy(src, dest)

    def exists(self, rel_path: str) -> bool:
        if not self.is_gcs:
            return self.remote_path(rel_path).exists()
        proc = self._gcloud(["ls", self.remote_uri(rel_path)], allow_missing=True)
        return proc.returncode == 0 and bool(proc.stdout.strip())

    def list(self, rel_dir: str) -> list[str]:
        if not self.is_gcs:
            path = self.remote_path(rel_dir)
            if not path.exists():
                return []
            if not path.is_dir():
                return [path.name]
            return sorted(child.name for child in path.iterdir())
        uri = self.remote_uri(rel_dir).rstrip("/") + "/"
        proc = self._gcloud(["ls", uri], allow_missing=True)
        if proc.returncode != 0:
            return []
        names: list[str] = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line or line.endswith(":"):
                continue
            name = line.rstrip("/").split("/")[-1]
            if name:
                names.append(name)
        return sorted(set(names))

    def delete(self, rel_path: str) -> None:
        if not self.is_gcs:
            path = self.remote_path(rel_path)
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
            return
        proc = self._gcloud(["rm", "-r", self.remote_uri(rel_path)], allow_missing=True)
        if proc.returncode != 0:
            message = (proc.stderr or "") + (proc.stdout or "")
            if _not_found(message):
                return
            raise StorageError(message.strip() or f"failed to delete {rel_path}")

    def write_text_remote(self, rel_path: str, text: str) -> None:
        self.atomic_write(self.local_path(rel_path), text)
        self.push(rel_path)

    def ensure_local(self, rel_path: str) -> Path:
        path = self.local_path(rel_path)
        if not path.exists():
            self.pull(rel_path)
        return path

    def _folder_copy(self, src: Path, dest: Path) -> None:
        def go() -> None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dest)

        call_with_retry(go)

    def _gcloud(self, args: list[str], allow_missing: bool) -> subprocess.CompletedProcess[str]:
        def go() -> subprocess.CompletedProcess[str]:
            proc = run_cmd(["gcloud", "storage", *args])
            if proc.returncode == 0:
                return proc
            message = (proc.stderr or "") + (proc.stdout or "")
            if allow_missing and _not_found(message):
                return proc
            raise StorageError(message.strip() or f"gcloud storage {' '.join(args)} failed")

        return call_with_retry(go)

    def _gcs_pull(self, rel_path: str, dest: Path) -> None:
        uri = self.remote_uri(rel_path)
        listing = self._gcloud(["ls", uri], allow_missing=True)
        if listing.returncode != 0 or not listing.stdout.strip():
            raise StorageError(f"remote path not found: {uri}")
        lines = [line.strip() for line in listing.stdout.splitlines() if line.strip()]
        exact_file = any(line.rstrip("/") == uri and not line.endswith("/") for line in lines)
        if exact_file:
            dest.parent.mkdir(parents=True, exist_ok=True)
            proc = self._gcloud(["cp", uri, str(dest)], allow_missing=False)
        else:
            dest.mkdir(parents=True, exist_ok=True)
            proc = self._gcloud(["rsync", "-r", uri, str(dest)], allow_missing=False)
        if proc.returncode != 0:
            message = (proc.stderr or "") + (proc.stdout or "")
            raise StorageError(message.strip() or f"failed to pull {rel_path}")
