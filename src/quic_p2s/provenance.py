"""Record where a result came from: code version, environment and input files.

``collect()`` returns a JSON-serialisable dict meant to be stored next to a result
(``result["provenance"]``), so a number can be traced back to the exact commit, the
library and CUDA versions, and the bytes of the inputs it was computed from.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("torch", "numpy", "scikit-learn", "cesnet-datazoo", "cesnet-models")
# Files larger than this get size and mtime only; hashing multi-GB datasets on every run is not worth it.
HASH_LIMIT_BYTES = 512 * 1024 * 1024


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shown_path(path: str | Path) -> str:
    """Path as stored: relative to the repository, else with the home directory as ``~``.

    Results are committed, so absolute paths (which carry the user name) are not stored.
    """
    p = Path(path).expanduser()
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except (ValueError, OSError):
        pass
    home = str(Path.home())
    text = str(p)
    return "~" + text[len(home):] if text == home or text.startswith(home + os.sep) else text


def _one_file(p: Path) -> dict[str, Any]:
    st = p.stat()
    return {"bytes": st.st_size,
            "mtime": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(st.st_mtime)),
            "sha256": sha256(p) if st.st_size <= HASH_LIMIT_BYTES else None}


def describe_file(path: str | Path) -> dict[str, Any]:
    """Size, time and SHA-256 of a file; for a directory, the same for every file in it.

    Files above ``HASH_LIMIT_BYTES`` get ``sha256: None`` (size and time only).
    """
    p = Path(path).expanduser()
    if not p.exists():
        return {"path": shown_path(p), "exists": False}
    if p.is_dir():
        files = [f for f in sorted(p.rglob("*")) if f.is_file()]
        return {"path": shown_path(p), "exists": True, "directory": True,
                "files": {str(f.relative_to(p)): _one_file(f) for f in files}}
    return {"path": shown_path(p), "exists": True, **_one_file(p)}


def _git() -> dict[str, Any]:
    status = _run(["git", "status", "--porcelain"])
    return {"commit": _run(["git", "rev-parse", "HEAD"]),
            "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
            "dirty_files": None if status is None else len([l for l in status.splitlines() if l.strip()])}


def _environment() -> dict[str, Any]:
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    env: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(), "packages": packages}
    try:
        import torch

        env["torch_cuda"] = torch.version.cuda
        env["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        env["gpus"] = ([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                       if torch.cuda.is_available() else [])
    except ImportError:
        pass
    driver = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    env["nvidia_driver"] = driver.splitlines()[0] if driver else None
    lock = REPO_ROOT / "uv.lock"
    env["uv_lock_sha256"] = sha256(lock) if lock.exists() else None
    return env


def collect(files: dict[str, str | Path | None] | None = None) -> dict[str, Any]:
    """Code version, environment, command line and a description of each named input file."""
    return {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "argv": [shown_path(a) if os.sep in a and Path(a).expanduser().exists() else a for a in sys.argv],
        "git": _git(),
        "environment": _environment(),
        "files": {name: describe_file(path) for name, path in (files or {}).items() if path is not None},
    }
