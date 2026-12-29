"""Remote Hugging Face Hub access and bounded LRU caching for VCapAV archives.

VCapAV hosts large `.zip` archives on Hugging Face Hub (`WailyWang/VCapAV`).
Because Hugging Face Hub supports HTTP byte-range requests, `HfFileSystem`
allows Python's `zipfile.ZipFile` to read only the ZIP Central Directory and
stream individual archive members on demand without downloading entire 4-19 GB
archives. When range streaming is disabled or encounters repeated errors, an
explicit per-archive `selective_download` fallback is supported.
"""

from __future__ import annotations

import json
import os
import re
import struct
import threading
import time
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
from huggingface_hub.utils import HfHubHTTPError

from deepshield.config import RemoteVCapAVConfig
from deepshield.utils.logger import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


@dataclass(frozen=True)
class RemoteZipMember:
    """Metadata entry parsed from a remote VCapAV ZIP central directory."""

    filename: str
    stem: str
    file_size: int
    compress_size: int
    header_offset: int | None = None
    compress_type: int | None = None


def _slugify(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip("/"))


def resolve_hf_token(token_env_var: str = "HF_TOKEN") -> str | None:
    """Resolve optional Hugging Face token from environment variables."""
    for var in (token_env_var, "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    return None


class BoundedLocalCache:
    """Disk cache for extracted VCapAV archive members with LRU size/count eviction."""

    def __init__(
        self,
        cache_dir: Path | str,
        max_cache_gb: float = 5.0,
        max_cached_files: int | None = None,
    ) -> None:
        self.root = Path(cache_dir).expanduser().resolve()
        self.indexes_dir = self.root / "indexes"
        self.members_dir = self.root / "members"
        self.indexes_dir.mkdir(parents=True, exist_ok=True)
        self.members_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_cache_gb * (1024 ** 3))
        self.max_files = max_cached_files
        self._lock = threading.RLock()

    def index_path(self, archive_path: str) -> Path:
        return self.indexes_dir / f"{_slugify(archive_path)}.json"

    def member_path(self, archive_path: str, member_name: str) -> Path:
        safe_member = Path(member_name).name
        return self.members_dir / _slugify(archive_path) / safe_member

    def get_if_cached(self, archive_path: str, member_name: str) -> Path | None:
        with self._lock:
            target = self.member_path(archive_path, member_name)
            if target.is_file() and target.stat().st_size > 0:
                os.utime(target, None)
                return target
            return None

    def _list_member_files(self) -> list[tuple[Path, int, float]]:
        entries: list[tuple[Path, int, float]] = []
        for p in self.members_dir.rglob("*"):
            if p.is_file() and not p.name.endswith(".tmp"):
                st = p.stat()
                entries.append((p, st.st_size, st.st_mtime))
        return entries

    def stats(self) -> dict[str, Any]:
        with self._lock:
            files = self._list_member_files()
            total_bytes = sum(sz for _, sz, _ in files)
            return {
                "cache_dir": str(self.root),
                "cached_files": len(files),
                "total_bytes": total_bytes,
                "max_bytes": self.max_bytes,
                "max_files": self.max_files,
            }

    def enforce_bounds(self, incoming_bytes: int = 0) -> int:
        """Evict oldest cached member files until within `max_bytes` and `max_files`."""
        with self._lock:
            entries = self._list_member_files()
            total_bytes = sum(sz for _, sz, _ in entries) + incoming_bytes
            count = len(entries) + (1 if incoming_bytes > 0 else 0)

            over_bytes = total_bytes > self.max_bytes
            over_files = self.max_files is not None and count > self.max_files
            if not over_bytes and not over_files:
                return 0

            entries.sort(key=lambda item: item[2])  # Oldest mtime first (LRU)
            evicted = 0
            for path, size, _ in entries:
                if not (
                    total_bytes > self.max_bytes
                    or (self.max_files is not None and count > self.max_files)
                ):
                    break
                try:
                    path.unlink(missing_ok=True)
                    total_bytes -= size
                    count -= 1
                    evicted += 1
                except OSError as exc:
                    logger.warning("Failed to evict cached file %s: %s", path, exc)
            return evicted

    def write_bytes_atomic(
        self,
        archive_path: str,
        member_name: str,
        data_reader: Callable[[Any], None],
        expected_size: int = 0,
    ) -> Path:
        target = self.member_path(archive_path, member_name)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with tmp.open("wb") as handle:
                data_reader(handle)
            with self._lock:
                self.enforce_bounds(incoming_bytes=expected_size)
                os.replace(tmp, target)
                self.enforce_bounds(incoming_bytes=0)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        return target


class VCapAVRemoteClient:
    """Progressive Hugging Face Hub reader for VCapAV remote `.zip` archives."""

    def __init__(
        self,
        config: RemoteVCapAVConfig | None = None,
        api: Any | None = None,
        fs: Any | None = None,
    ) -> None:
        self.cfg = config or RemoteVCapAVConfig()
        self.token = resolve_hf_token(self.cfg.token_env_var)
        self.cache = BoundedLocalCache(
            cache_dir=self.cfg.cache_dir,
            max_cache_gb=self.cfg.max_cache_gb,
            max_cached_files=self.cfg.max_cached_files,
        )
        self._api = api
        self._fs = fs
        self._member_locks_guard = threading.Lock()
        self._member_locks: dict[tuple[str, str], threading.Lock] = {}
        self._index_cache_lock = threading.Lock()
        self._member_index_cache: dict[str, dict[str, RemoteZipMember]] = {}

    @property
    def api(self) -> Any:
        if self._api is None:
            self._api = HfApi(token=self.token)
        return self._api

    @property
    def fs(self) -> Any:
        if self._fs is None:
            self._fs = HfFileSystem(token=self.token)
        return self._fs

    def _with_retry(self, fn: Callable[[], T], context: str) -> T:
        last_exc: Exception | None = None
        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                return fn()
            except HfHubHTTPError as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in (401, 403):
                    raise PermissionError(
                        f"Hugging Face authentication/authorization error ({status}) for "
                        f"{context}. Set {self.cfg.token_env_var} or run `huggingface-cli login`."
                    ) from exc
                if status == 404:
                    raise FileNotFoundError(
                        f"Remote VCapAV resource not found ({context})."
                    ) from exc
                last_exc = exc
            except FileNotFoundError:
                raise
            except (OSError, TimeoutError, zipfile.BadZipFile, zlib.error, EOFError, ValueError) as exc:
                last_exc = exc

            if attempt < self.cfg.max_retries:
                sleep_s = self.cfg.retry_backoff_sec * (2 ** (attempt - 1))
                logger.warning(
                    "Attempt %d/%d failed for %s (%s); retrying in %.1fs...",
                    attempt,
                    self.cfg.max_retries,
                    context,
                    last_exc,
                    sleep_s,
                )
                time.sleep(sleep_s)

        raise RuntimeError(
            f"Remote access failed after {self.cfg.max_retries} attempts for {context}: {last_exc}"
        ) from last_exc

    def list_repo_files(self) -> dict[str, int | None]:
        """Return `{rfilename: size_bytes}` from the Hugging Face dataset repository."""
        info = self._with_retry(
            lambda: self.api.dataset_info(
                self.cfg.repo_id,
                revision=self.cfg.revision,
                files_metadata=True,
            ),
            context=f"dataset_info({self.cfg.repo_id})",
        )
        return {
            sib.rfilename: sib.size
            for sib in (info.siblings or [])
        }

    def _hf_archive_uri(self, archive_path: str) -> str:
        clean = archive_path.lstrip("/")
        return f"datasets/{self.cfg.repo_id}@{self.cfg.revision}/{clean}"

    def list_archive_members(
        self,
        archive_path: str,
        refresh: bool = False,
    ) -> list[RemoteZipMember]:
        """Read and locally cache the central directory of a remote ZIP archive."""
        idx_file = self.cache.index_path(archive_path)
        if not refresh and idx_file.is_file():
            raw = json.loads(idx_file.read_text(encoding="utf-8"))
            members = [RemoteZipMember(**row) for row in raw]
            with self._index_cache_lock:
                self._member_index_cache[archive_path] = {m.filename: m for m in members}
            return members

        uri = self._hf_archive_uri(archive_path)

        def _read_cd() -> list[RemoteZipMember]:
            with self.fs.open(uri, "rb") as remote_f:
                with zipfile.ZipFile(remote_f, "r") as zf:
                    members: list[RemoteZipMember] = []
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        members.append(
                            RemoteZipMember(
                                filename=info.filename,
                                stem=Path(info.filename).stem,
                                file_size=int(info.file_size),
                                compress_size=int(info.compress_size),
                                header_offset=int(info.header_offset),
                                compress_type=int(info.compress_type),
                            )
                        )
                    return members

        members = self._with_retry(_read_cd, context=f"central_directory({archive_path})")
        idx_file.parent.mkdir(parents=True, exist_ok=True)
        idx_file.write_text(
            json.dumps(
                [
                    {
                        "filename": m.filename,
                        "stem": m.stem,
                        "file_size": m.file_size,
                        "compress_size": m.compress_size,
                        "header_offset": m.header_offset,
                        "compress_type": m.compress_type,
                    }
                    for m in members
                ]
            ),
            encoding="utf-8",
        )
        with self._index_cache_lock:
            self._member_index_cache[archive_path] = {m.filename: m for m in members}
        return members

    def _lookup_cached_member_meta(
        self, archive_path: str, member_name: str
    ) -> RemoteZipMember | None:
        with self._index_cache_lock:
            arc_map = self._member_index_cache.get(archive_path)
        if arc_map is not None:
            return arc_map.get(member_name)
        idx_file = self.cache.index_path(archive_path)
        if idx_file.is_file():
            raw = json.loads(idx_file.read_text(encoding="utf-8"))
            members = [RemoteZipMember(**row) for row in raw]
            arc_map = {m.filename: m for m in members}
            with self._index_cache_lock:
                self._member_index_cache[archive_path] = arc_map
            return arc_map.get(member_name)
        return None

    def _stream_member_direct_range(
        self,
        uri: str,
        archive_path: str,
        member_name: str,
        meta: RemoteZipMember,
    ) -> Path | None:
        """Fetch a single compressed member using its cached ZIP local-header byte offset."""
        if (
            meta.header_offset is None
            or meta.compress_type not in (0, 8)
            or not callable(getattr(self.fs, "cat_file", None))
        ):
            return None

        est_header = 30 + len(member_name.encode("utf-8")) + 512
        start = int(meta.header_offset)
        end = start + est_header + int(meta.compress_size)
        raw = self.fs.cat_file(uri, start=start, end=end)
        if len(raw) < 30 or raw[:4] != b"PK\x03\x04":
            return None

        fname_len, extra_len = struct.unpack("<HH", raw[26:30])
        pstart = 30 + int(fname_len) + int(extra_len)
        pend = pstart + int(meta.compress_size)
        if len(raw) < pend:
            return None

        payload = raw[pstart:pend]
        data = payload if meta.compress_type == 0 else zlib.decompress(payload, -zlib.MAX_WBITS)
        if len(data) != int(meta.file_size):
            return None

        return self.cache.write_bytes_atomic(
            archive_path,
            member_name,
            lambda dst: dst.write(data),
            expected_size=int(meta.file_size),
        )

    def _stream_member_remote(self, archive_path: str, member_name: str) -> Path:
        uri = self._hf_archive_uri(archive_path)
        meta = self._lookup_cached_member_meta(archive_path, member_name)

        def _stream() -> Path:
            if meta is not None and meta.header_offset is not None:
                fast_path = self._stream_member_direct_range(uri, archive_path, member_name, meta)
                if fast_path is not None:
                    return fast_path

            with self.fs.open(uri, "rb") as remote_f:
                with zipfile.ZipFile(remote_f, "r") as zf:
                    try:
                        info = zf.getinfo(member_name)
                    except KeyError as exc:
                        raise FileNotFoundError(
                            f"Member {member_name!r} not found in archive {archive_path!r}."
                        ) from exc

                    def _copy(dst: Any) -> None:
                        with zf.open(info, "r") as src:
                            while True:
                                chunk = src.read(1024 * 1024)
                                if not chunk:
                                    break
                                dst.write(chunk)

                    return self.cache.write_bytes_atomic(
                        archive_path,
                        member_name,
                        _copy,
                        expected_size=int(info.file_size),
                    )

        return self._with_retry(_stream, context=f"stream_member({archive_path}::{member_name})")

    def _selective_download_member(self, archive_path: str, member_name: str) -> Path:
        """Download only the single requested archive via `hf_hub_download` and extract member."""
        def _dl_and_extract() -> Path:
            local_zip = hf_hub_download(
                repo_id=self.cfg.repo_id,
                filename=archive_path,
                repo_type="dataset",
                revision=self.cfg.revision,
                token=self.token,
            )
            with zipfile.ZipFile(local_zip, "r") as zf:
                try:
                    info = zf.getinfo(member_name)
                except KeyError as exc:
                    raise FileNotFoundError(
                        f"Member {member_name!r} not found in archive {archive_path!r}."
                    ) from exc

                def _copy(dst: Any) -> None:
                    with zf.open(info, "r") as src:
                        while True:
                            chunk = src.read(1024 * 1024)
                            if not chunk:
                                break
                            dst.write(chunk)

                return self.cache.write_bytes_atomic(
                    archive_path,
                    member_name,
                    _copy,
                    expected_size=int(info.file_size),
                )

        return self._with_retry(
            _dl_and_extract,
            context=f"selective_download({archive_path}::{member_name})",
        )

    def _get_member_lock(self, archive_path: str, member_name: str) -> threading.Lock:
        key = (archive_path, member_name)
        with self._member_locks_guard:
            lock = self._member_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._member_locks[key] = lock
            return lock

    def fetch_member(self, archive_path: str, member_name: str) -> Path:
        """Retrieve a single archive member into the bounded local cache."""
        cached = self.cache.get_if_cached(archive_path, member_name)
        if cached is not None:
            return cached

        with self._get_member_lock(archive_path, member_name):
            cached = self.cache.get_if_cached(archive_path, member_name)
            if cached is not None:
                return cached

            mode = self.cfg.access_mode.strip().lower()
            if mode == "remote_stream":
                return self._stream_member_remote(archive_path, member_name)
            if mode == "selective_download":
                return self._selective_download_member(archive_path, member_name)
            if mode == "auto":
                try:
                    return self._stream_member_remote(archive_path, member_name)
                except PermissionError:
                    raise
                except FileNotFoundError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "Remote range streaming failed for %s::%s (%s); falling back to selective download.",
                        archive_path,
                        member_name,
                        exc,
                    )
                    return self._selective_download_member(archive_path, member_name)
            raise ValueError(f"Unsupported remote access_mode: {self.cfg.access_mode!r}")
