"""End-to-end assembly and QC using synthetic ffmpeg media.

Skipped when ffmpeg and ffprobe are not on PATH (or FFMPEG / FFPROBE).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tests.conftest import run_script
from vtoolkit.errors import ToolError
from vtoolkit.ffmpeg import probe, require_binaries, stream_of


def _binaries_ready() -> bool:
    try:
        require_binaries()
        return True
    except ToolError:
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _binaries_ready(), reason="ffmpeg and ffprobe are not on PATH"),
]


def _ffmpeg() -> str:
    return require_binaries().ffmpeg


def _run(cmd: list[str]) -> None:
    completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        tail = "\n".join((completed.stderr or "").splitlines()[-40:])
        raise AssertionError(f"command failed: {' '.join(cmd[:6])}\n{tail}")


def _clip(path: Path, *, color: str, size: str, seconds: float) -> None:
    _run(
        [
            _ffmpeg(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={size}:r=30:d={seconds}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=1000:sample_rate=48000:duration={seconds}",
            "-shortest",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(path),
        ]
    )


def _tone(path: Path, *, frequency: float, seconds: float) -> None:
    _run(
        [
            _ffmpeg(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={frequency}:sample_rate=48000:duration={seconds}",
            "-c:a",
            "pcm_s16le",
            str(path),
        ]
    )


def test_assemble_trim_pad_duck_and_normalize(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    clips.mkdir()
    # 3.0s source trimmed to 2.0s, 2.0s source padded to 3.0s, 2.5s kept.
    # The padded clip is a different aspect so scale+pad runs as well.
    _clip(clips / "01.mp4", color="0xcc3333", size="320x240", seconds=3.0)
    _clip(clips / "02.mp4", color="0x3366cc", size="320x120", seconds=2.0)
    _clip(clips / "03.mp4", color="0x339966", size="320x240", seconds=2.5)
    narration = tmp_path / "narration.wav"
    bgm = tmp_path / "bgm.wav"
    _tone(narration, frequency=440, seconds=7.5)
    _tone(bgm, frequency=110, seconds=2.0)  # shorter than the picture, so it loops
    scenes = tmp_path / "scenes.json"
    scenes.write_text(
        json.dumps({"scenes": [{"duration": 2.0}, {"duration": 3.0}, {"duration": 2.5}]}),
        encoding="utf-8",
    )
    output = tmp_path / "final.mp4"
    result = run_script(
        "assemble.py",
        [
            "--clips",
            str(clips),
            "--scenes",
            str(scenes),
            "--narration",
            str(narration),
            "--bgm",
            str(bgm),
            "--output",
            str(output),
            "--width",
            "320",
            "--height",
            "240",
            "--fps",
            "30",
            "--preset",
            "ultrafast",
            "--crf",
            "28",
        ],
    )
    assert result.returncode == 0, result.stderr
    assert output.is_file()
    assert "bgm" in result.stderr.lower()
    info = probe(require_binaries(), output)
    video = stream_of(info, "video")
    audio = stream_of(info, "audio")
    assert video is not None and video.get("codec_name") == "h264"
    assert audio is not None and audio.get("codec_name") == "aac"
    assert video.get("width") == 320
    assert video.get("height") == 240

    qc = run_script(
        "qc.py",
        [
            str(output),
            "--expected-duration",
            "7.5",
            "--duration-tolerance",
            "0.3",
            "--width",
            "320",
            "--height",
            "240",
            "--fps",
            "30",
            "--lufs-tolerance",
            "2",
            "--max-true-peak",
            "-0.5",
            "--json",
        ],
    )
    assert qc.returncode == 0, qc.stdout + "\n" + qc.stderr
    payload = json.loads(qc.stdout)
    assert payload["passed"] is True
    assert {check["name"] for check in payload["checks"]} >= {
        "duration",
        "loudness",
        "true_peak",
        "black_frames",
        "silence",
        "resolution",
        "fps",
    }


def test_qc_fails_black_and_long_silence(tmp_path: Path) -> None:
    video = tmp_path / "silent_black.mp4"
    _run(
        [
            _ffmpeg(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:r=30:d=5",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-t",
            "5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(video),
        ]
    )
    result = run_script(
        "qc.py",
        [
            str(video),
            "--expected-duration",
            "5",
            "--width",
            "320",
            "--height",
            "240",
            "--fps",
            "30",
            "--json",
        ],
    )
    assert result.returncode == 1, result.stdout + "\n" + result.stderr
    payload = json.loads(result.stdout)
    assert payload["passed"] is False
    checks = {check["name"]: check["passed"] for check in payload["checks"]}
    assert checks["black_frames"] is False
    assert checks["silence"] is False
