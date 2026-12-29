"""Small helpers shared by the CLIs."""

from __future__ import annotations

import os
from pathlib import Path

from vtoolkit.errors import ToolError


def as_positive_float(value: object, label: str) -> float:
    """Parse a JSON number that must be > 0. Booleans are rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError(f"{label} must be a number, got {value!r}.")
    number = float(value)
    if number <= 0:
        raise ToolError(f"{label} must be positive, got {number}.")
    return number


def require_file(path: Path, label: str) -> Path:
    if not path.exists():
        raise ToolError(f"{label} not found: {path}")
    if not path.is_file():
        raise ToolError(f"{label} is not a file: {path}")
    return path


def require_dir(path: Path, label: str) -> Path:
    if not path.exists():
        raise ToolError(f"{label} not found: {path}")
    if not path.is_dir():
        raise ToolError(f"{label} is not a directory: {path}")
    return path


def read_text(path: Path) -> str:
    require_file(path, "File")
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ToolError(f"{path} is not valid UTF-8.") from exc
    except OSError as exc:
        raise ToolError(f"Could not read {path}: {exc}") from exc


def executable(path: str) -> bool:
    candidate = Path(path)
    return candidate.is_file() and os.access(candidate, os.X_OK)
