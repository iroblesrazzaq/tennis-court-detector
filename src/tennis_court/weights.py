"""Download and cache the ONNX model from Hugging Face (plain HTTPS, no extra dependencies)."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

HF_REPO = "isi2005/tennis-court-detector"
MODEL_FILE = "court_lines_v1.onnx"
MODEL_SHA256 = "a18e0ea5f9845a14aa49fe7ae9a37d06dbb193f8616c7d762ea868479c29344e"
REVISION = "v1.0"  # pinned HF tag; MODEL_SHA256 is checked for this revision


def cache_dir() -> Path:
    root = os.environ.get("TENNIS_COURT_CACHE")
    return Path(root) if root else Path.home() / ".cache" / "tennis-court-detector"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_model_path(revision: str = REVISION) -> Path:
    """Path to the cached model, downloading it on first use."""
    path = cache_dir() / revision / MODEL_FILE
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{HF_REPO}/resolve/{revision}/{MODEL_FILE}"
    print(f"tennis-court-detector: downloading {url}")
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    os.close(fd)
    try:
        urllib.request.urlretrieve(url, tmp)
        if revision == REVISION and _sha256(Path(tmp)) != MODEL_SHA256:
            raise RuntimeError(f"checksum mismatch for {url}; delete {path.parent} and retry")
        os.chmod(tmp, 0o644)  # mkstemp creates 0600
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path
