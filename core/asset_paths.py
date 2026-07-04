"""Resolve bundled/relative asset paths to absolute paths (dev + frozen).

The bundled example pipelines reference their committed images/templates with
paths relative to the repository root (e.g. ``assets/examples/noisy.png``) so the
demos resolve on any machine, not just the author's. This module turns such a
relative path into an absolute one, anchored at the repo root in a dev checkout
or the PyInstaller bundle root (``sys._MEIPASS``) in a frozen build. Absolute
paths (a user's own images) are returned unchanged.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# core/asset_paths.py -> parent is core/, parent.parent is the repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _base_dirs() -> list[Path]:
    bases: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)  # PyInstaller unpack dir when frozen
    if meipass:
        bases.append(Path(meipass))
    bases.append(_REPO_ROOT)
    return bases


def resolve_asset_path(path: str | os.PathLike[str] | None) -> str:
    """Resolve a stored asset path to an absolute path.

    Absolute paths (and empty strings) are returned unchanged. A relative path is
    anchored at the first base dir (bundle root when frozen, else the repo root)
    where it exists; if it exists nowhere, it is anchored at the repo root so the
    caller's own existence check fails cleanly and the asset reports as missing.
    """
    if not path:
        return ""
    raw = os.fspath(path)
    if os.path.isabs(raw):
        return raw
    for base in _base_dirs():
        candidate = base / raw
        if candidate.exists():
            return str(candidate)
    return str(_REPO_ROOT / raw)
