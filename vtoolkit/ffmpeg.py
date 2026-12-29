"""ffmpeg and ffprobe subprocess wrappers.

Filter detectors (loudnorm JSON, blackdetect, silencedetect) log at info
level, so measurement commands must not lower the log level below info.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from vtoolkit.errors import ToolError
from vtoolkit.util import executable

_STDERR_TAIL = 40


@dataclass(frozen=True)
class Binaries:
    ffmpeg: str
    ffprobe: str


def resolve_tool(env_var: str, name: str) -> str | None:
    """Return an executable path, honoring an env override, or None if absent."""
    override = os.environ.get(env_var)
    if override:
        if executable(override):
            return str(Path(override))
        found = shutil.which(override)
        if found:
            return found
        raise ToolError(f"{env_var}={override} is not an executable {name} binary.")
    return shutil.which(name)


def require_binaries() -> Binaries:
    ffmpeg = resolve_tool("FFMPEG", "ffmpeg")
    ffprobe = resolve_tool("FFPROBE", "ffprobe")
    missing: list[str] = []
    if not ffmpeg:
        missing.append("ffmpeg")
    if not ffprobe:
        missing.append("ffprobe")
    if ffmpeg is None or ffprobe is None:
        names = ", ".join(missing)
        raise ToolError(
            f"Could not find {names} on PATH. Install FFmpeg "
            "(https://ffmpeg.org/download.html) or set the FFMPEG and FFPROBE "
            "environment variables to the binaries. Both tools are required."
        )
    return Binaries(ffmpeg=ffmpeg, ffprobe=ffprobe)


def run_command(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a command. On a non-zero status, raise ToolError with the stderr tail."""
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise ToolError(f"Could not execute {cmd[0]}: {exc}") from exc
    except OSError as exc:
        raise ToolError(f"Could not execute {cmd[0]}: {exc}") from exc
    if completed.returncode != 0:
        raise ToolError(_failure_message(cmd, completed))
    return completed


def _failure_message(cmd: list[str], completed: subprocess.CompletedProcess[str]) -> str:
    tail = _tail(completed.stderr or completed.stdout or "")
    # The binary name is enough context; the full argv is included because
    # filter-graph failures are otherwise guesswork.
    rendered = _join(cmd)
    detail = f"\n{tail}" if tail else ""
    return f"ffmpeg command failed (exit {completed.returncode}): {rendered}{detail}"


def _tail(text: str, lines: int = _STDERR_TAIL) -> str:
    kept = [line for line in text.splitlines() if line.strip()]
    if len(kept) <= lines:
        return "\n".join(kept)
    return "\n".join(kept[-lines:])


def _join(cmd: list[str]) -> str:
    # shlex.join is 3.8+.
    import shlex

    return shlex.join(cmd)


def probe(binaries: Binaries, path: Path) -> dict:
    """Return ffprobe JSON for format and streams."""
    cmd = [
        binaries.ffprobe,
        "-hide_banner",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    completed = run_command(cmd)
    raw = completed.stdout.strip()
    if not raw:
        raise ToolError(f"ffprobe returned no data for {path}.")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ToolError(f"ffprobe returned invalid JSON for {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ToolError(f"ffprobe returned unexpected JSON for {path}.")
    return data


def stream_of(info: dict, codec_type: str) -> dict | None:
    for stream in info.get("streams") or []:
        if isinstance(stream, dict) and stream.get("codec_type") == codec_type:
            return stream
    return None


def _float_field(container: dict, key: str) -> float | None:
    raw = container.get(key)
    if raw is None or raw == "N/A":
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value


def parse_rate(rate: object) -> float | None:
    """Parse an ffprobe frame rate such as '30/1' or '30000/1001'."""
    if not isinstance(rate, str) or not rate or rate == "0/0":
        return None
    if "/" in rate:
        num_text, den_text = rate.split("/", 1)
        try:
            num = float(num_text)
            den = float(den_text)
        except ValueError:
            return None
        if den == 0:
            return None
        value = num / den
    else:
        try:
            value = float(rate)
        except ValueError:
            return None
    if value <= 0:
        return None
    return value


def format_duration(info: dict) -> float | None:
    fmt = info.get("format")
    if isinstance(fmt, dict):
        return _float_field(fmt, "duration")
    return None


def stream_duration(stream: dict | None, fallback: float | None = None) -> float | None:
    if stream is not None:
        direct = _float_field(stream, "duration")
        if direct is not None and direct > 0:
            return direct
        frames_raw = stream.get("nb_frames")
        fps = parse_rate(stream.get("avg_frame_rate"))
        if frames_raw not in (None, "N/A") and fps:
            try:
                frames = int(frames_raw)
            except (TypeError, ValueError):
                frames = 0
            if frames > 0:
                return frames / fps
    return fallback


def video_duration(info: dict) -> float | None:
    stream = stream_of(info, "video")
    return stream_duration(stream, format_duration(info))


def audio_duration(info: dict) -> float | None:
    stream = stream_of(info, "audio")
    return stream_duration(stream, format_duration(info))


def video_geometry(info: dict) -> tuple[int, int, float, str] | None:
    """Return width, height, fps, and an fps expression ffmpeg can reuse."""
    stream = stream_of(info, "video")
    if stream is None:
        return None
    try:
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
    except (TypeError, ValueError):
        return None
    rate_text = stream.get("avg_frame_rate")
    fps = parse_rate(rate_text)
    if fps is None:
        rate_text = stream.get("r_frame_rate")
        fps = parse_rate(rate_text)
    if width <= 0 or height <= 0 or fps is None:
        return None
    if isinstance(rate_text, str) and "/" in rate_text and parse_rate(rate_text) == fps:
        expr = rate_text
    elif abs(fps - round(fps)) < 1e-3:
        expr = str(round(fps))
    else:
        expr = f"{fps:.6f}"
    return width, height, fps, expr


def extract_last_json_object(text: str) -> dict:
    """Pull the last JSON object out of an ffmpeg stderr log."""
    end = text.rfind("}")
    if end < 0:
        raise ToolError(
            "ffmpeg did not return loudness JSON. The file may have no decodable audio."
        )
    depth = 0
    start: int | None = None
    for index in range(end, -1, -1):
        char = text[index]
        if char == "}":
            depth += 1
        elif char == "{":
            depth -= 1
            if depth == 0:
                start = index
                break
    if start is None:
        raise ToolError("ffmpeg loudness output was truncated and could not be parsed.")
    blob = text[start : end + 1]
    try:
        data = json.loads(blob)
    except json.JSONDecodeError as exc:
        raise ToolError(f"Could not parse loudness JSON from ffmpeg: {exc}") from exc
    if not isinstance(data, dict):
        raise ToolError("ffmpeg loudness JSON was not an object.")
    return data


def concat_quote(path: Path) -> str:
    """Quote a path for the concat demuxer file list."""
    text = str(path).replace("'", "'\\''")
    return f"'{text}'"
