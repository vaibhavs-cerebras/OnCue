"""Install the pinned Windows Vulkan runtime and model into the project cache."""

from __future__ import annotations

from contextlib import contextmanager
import errno
import hashlib
from pathlib import Path, PureWindowsPath
import shutil
import stat
from tempfile import TemporaryDirectory
import time
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


RUNTIME_TAG = "b12774"
RUNTIME_ARCHIVE = f"llama-{RUNTIME_TAG}-bin-win-vulkan-x64.zip"
RUNTIME_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{RUNTIME_TAG}/{RUNTIME_ARCHIVE}"
RUNTIME_SHA256 = "d29a16265d26ef7598209caaf1a544cbfa6abe2858c24b0ce4ae6bff87a76f22"
MODEL_REVISION = "b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf"
MODEL_FILENAME = "LFM3-1.7B-QAD-Q4_0.gguf"
MODEL_URL = f"https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/{MODEL_REVISION}/{MODEL_FILENAME}"
MODEL_SHA256 = "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452"

_CHUNK_BYTES = 1024 * 1024
_RUNTIME_RECEIPT = ".archive-sha256"


def default_assets(root: Path) -> tuple[Path, Path]:
    """Return absolute paths for the runtime executable and GGUF model."""
    cache = root.resolve() / ".oncue"
    return cache / "runtime" / RUNTIME_TAG / "llama-server.exe", cache / "models" / MODEL_FILENAME


@contextmanager
def _setup_lock(cache: Path):
    try:
        import msvcrt
    except ImportError as error:
        raise RuntimeError("The bundled asset setup requires Windows x64.") from error

    with (cache / ".prepare.lock").open("a+b") as lock_file:
        deadline = time.monotonic() + 1800
        while True:
            lock_file.seek(0)
            try:
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if time.monotonic() >= deadline:
                    raise RuntimeError("Timed out waiting for another OnCue asset setup to finish.") from error
                time.sleep(0.25)
            else:
                break

        try:
            yield
        finally:
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model(model: Path) -> None:
    """Check the model before measuring it, outside all timed workloads."""
    if not model.is_file():
        raise RuntimeError("The pinned LFM3 model is missing. Run oncue.py prepare.")
    if _file_sha256(model) != MODEL_SHA256:
        raise RuntimeError("The LFM3 model checksum does not match. Run oncue.py prepare to repair it.")


def _download(url: str, destination: Path, expected_digest: str, max_bytes: int) -> None:
    request = Request(url, headers={"User-Agent": "OnCue asset setup"})
    digest = hashlib.sha256()
    downloaded = 0
    try:
        with urlopen(request, timeout=60) as response, destination.open("xb") as output:
            if not response.geturl().startswith("https://"):
                raise RuntimeError(f"The download for {destination.name} redirected away from HTTPS.")
            while chunk := response.read(_CHUNK_BYTES):
                downloaded += len(chunk)
                if downloaded > max_bytes:
                    raise RuntimeError(f"The download for {destination.name} exceeded its expected size range.")
                output.write(chunk)
                digest.update(chunk)
    except OSError as error:
        raise RuntimeError(f"Could not download {destination.name} from {url}: {error}") from error

    actual_digest = digest.hexdigest()
    if actual_digest != expected_digest:
        raise RuntimeError(
            f"SHA-256 mismatch for {destination.name}. Expected {expected_digest}, got {actual_digest}."
        )


def _extract_runtime(archive: Path, directory: Path) -> Path:
    server_directory = None
    seen_paths: set[tuple[str, ...]] = set()
    try:
        with ZipFile(archive) as bundle:
            for member in bundle.infolist():
                parts = member.filename.removesuffix("/").split("/")
                if any(
                    not part
                    or part in (".", "..")
                    or part.endswith((".", " "))
                    or any(char in part for char in '\\:<>"|?*')
                    or PureWindowsPath(part).is_reserved()
                    for part in parts
                ):
                    raise RuntimeError(f"Unsafe path in runtime archive: {member.filename!r}")

                key = tuple(part.casefold() for part in parts)
                if key in seen_paths:
                    raise RuntimeError(f"Duplicate path in runtime archive: {member.filename!r}")
                seen_paths.add(key)

                file_type = stat.S_IFMT(member.external_attr >> 16)
                if file_type not in (0, stat.S_IFDIR, stat.S_IFREG):
                    raise RuntimeError(f"Unsupported entry in runtime archive: {member.filename!r}")
                target = directory.joinpath(*parts)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue

                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, _CHUNK_BYTES)
                if target.name == "llama-server.exe":
                    if server_directory is not None:
                        raise RuntimeError("The runtime archive contains multiple llama-server.exe files.")
                    server_directory = target.parent
    except (BadZipFile, OSError) as error:
        raise RuntimeError(f"Could not extract {archive.name}: {error}") from error

    if server_directory is None:
        raise RuntimeError("The runtime archive is missing llama-server.exe.")
    return server_directory


def _prepare_runtime(server: Path) -> None:
    runtime = server.parent
    receipt = runtime / _RUNTIME_RECEIPT
    if runtime.exists():
        if server.is_file() and receipt.is_file() and receipt.read_text(encoding="ascii").strip() == RUNTIME_SHA256:
            return
        raise RuntimeError(f"The runtime cache at {runtime} is incomplete. Move it aside and rerun setup.")

    with TemporaryDirectory(prefix=f".{RUNTIME_TAG}-", dir=runtime.parent) as temporary:
        work = Path(temporary)
        archive = work / RUNTIME_ARCHIVE
        _download(RUNTIME_URL, archive, RUNTIME_SHA256, 128 * _CHUNK_BYTES)
        extracted = _extract_runtime(archive, work / "extracted")
        (extracted / _RUNTIME_RECEIPT).write_text(RUNTIME_SHA256 + "\n", encoding="ascii")
        extracted.rename(runtime)


def _prepare_model(model: Path) -> None:
    if model.is_file() and _file_sha256(model) == MODEL_SHA256:
        return

    with TemporaryDirectory(prefix=".model-", dir=model.parent) as temporary:
        staged_model = Path(temporary) / MODEL_FILENAME
        _download(MODEL_URL, staged_model, MODEL_SHA256, 2048 * _CHUNK_BYTES)
        staged_model.replace(model)


def prepare_assets(root: Path) -> tuple[Path, Path]:
    """Install and verify the pinned assets, sharing the cache across setup processes."""
    root = root.resolve()
    cache = root / ".oncue"
    server, model = default_assets(root)

    for path in (cache, server, model, cache / ".prepare.lock"):
        if not path.resolve().is_relative_to(root):
            raise RuntimeError(f"The OnCue asset path resolves outside the project directory: {path}")

    cache.mkdir(parents=True, exist_ok=True)
    with _setup_lock(cache):
        server.parent.parent.mkdir(parents=True, exist_ok=True)
        model.parent.mkdir(parents=True, exist_ok=True)
        _prepare_runtime(server)
        _prepare_model(model)
    return server, model
