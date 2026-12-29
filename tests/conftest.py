"""Shared paths for CLI tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_script(
    name: str, args: list[str], *, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(ROOT / name), *args]
    return subprocess.run(command, capture_output=True, text=True, env=env, check=False)


def env_without_ffmpeg() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = "/nonexistent"
    env.pop("FFMPEG", None)
    env.pop("FFPROBE", None)
    return env


@pytest.fixture
def root() -> Path:
    return ROOT
