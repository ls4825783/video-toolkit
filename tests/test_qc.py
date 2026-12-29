"""QC decisions from measured values, plus log parsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import env_without_ffmpeg, run_script
from vtoolkit.qc import (
    Criteria,
    Loudness,
    Measurements,
    Segment,
    evaluate,
    parse_analysis_log,
    parse_black_segments,
    parse_silence_segments,
    render_json,
    render_text,
)


def _clean() -> Measurements:
    return Measurements(
        path=Path("final.mp4"),
        duration=10.0,
        width=1920,
        height=1080,
        fps=30.0,
        loudness=Loudness(integrated=-14.0, true_peak=-1.5),
        has_audio=True,
    )


def _criteria(**overrides: object) -> Criteria:
    base = Criteria(expected_duration=10.0, width=1920, height=1080, fps=30.0)
    data = base.__dict__.copy()
    data.update(overrides)
    return Criteria(**data)


def _by_name(report, name: str):
    return next(check for check in report.checks if check.name == name)


def test_help() -> None:
    result = run_script("qc.py", ["--help"])
    assert result.returncode == 0
    assert "LUFS" in result.stdout
    assert "silence" in result.stdout.lower()
    assert "--json" in result.stdout


def test_missing_args_exit_2() -> None:
    result = run_script("qc.py", [])
    assert result.returncode == 2


def test_width_without_height_is_a_usage_error(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"")
    result = run_script("qc.py", [str(video), "--width", "1920"])
    assert result.returncode == 2
    assert "error:" in result.stderr
    assert "--height" in result.stderr


def test_clean_measurement_passes() -> None:
    report = evaluate(_clean(), _criteria())
    assert report.passed
    text = render_text(report)
    last = text.strip().splitlines()[-1]
    assert last.startswith("OVERALL")
    assert last.endswith("PASS")
    payload = render_json(report)
    assert '"passed": true' in payload


def test_each_failure_is_named() -> None:
    measured = _clean()
    measured.duration = 12.0
    measured.loudness = Loudness(integrated=-20.0, true_peak=-0.2)
    measured.black_segments = [Segment(1.0, 2.5, 1.5)]
    measured.silence_segments = [Segment(3.0, 6.5, 3.5)]
    measured.width = 1280
    measured.height = 720
    measured.fps = 24.0
    report = evaluate(measured, _criteria())
    assert not report.passed
    failed = {check.name for check in report.checks if not check.passed}
    assert failed == {
        "duration",
        "loudness",
        "true_peak",
        "black_frames",
        "silence",
        "resolution",
        "fps",
    }
    assert "OVERALL" in render_text(report)
    assert render_text(report).strip().splitlines()[-1].endswith("FAIL")


def test_missing_audio_fails_loudness_and_silence_only() -> None:
    measured = _clean()
    measured.has_audio = False
    measured.loudness = None
    report = evaluate(measured, _criteria())
    assert not _by_name(report, "loudness").passed
    assert not _by_name(report, "true_peak").passed
    assert not _by_name(report, "silence").passed
    assert _by_name(report, "black_frames").passed
    assert _by_name(report, "resolution").passed


def test_unmeasurable_loudness_fails() -> None:
    measured = _clean()
    measured.loudness = Loudness(integrated=None, true_peak=None)
    report = evaluate(measured, _criteria())
    assert not _by_name(report, "loudness").passed
    assert "not reported" in _by_name(report, "loudness").message


def test_short_black_and_silence_are_ignored() -> None:
    measured = _clean()
    measured.black_segments = [Segment(0.0, 0.05, 0.05)]
    measured.silence_segments = [Segment(1.0, 2.0, 1.0)]
    report = evaluate(measured, _criteria())
    assert _by_name(report, "black_frames").passed
    assert _by_name(report, "silence").passed


def test_parse_detector_log_including_open_ended_silence() -> None:
    log = """\
[blackdetect @ 0x1] black_start:0 black_end:1.25 black_duration:1.25
[silencedetect @ 0x2] silence_start: 4.0
[silencedetect @ 0x2] silence_end: 6.5 | silence_duration: 2.5
[silencedetect @ 0x2] silence_start: 8.0
{ "input_i" : "-14.10", "input_tp" : "-1.40" }
"""
    black, silence, loudness = parse_analysis_log(log, file_duration=10.0)
    assert len(black) == 1
    assert black[0].duration == pytest.approx(1.25)
    assert len(silence) == 2
    assert silence[0].duration == pytest.approx(2.5)
    assert silence[1].start == pytest.approx(8.0)
    assert silence[1].end == pytest.approx(10.0)
    assert silence[1].duration == pytest.approx(2.0)
    assert loudness is not None
    assert loudness.integrated == pytest.approx(-14.10)
    assert loudness.true_peak == pytest.approx(-1.40)


def test_infinite_loudness_is_not_a_number() -> None:
    _black, _silence, loudness = parse_analysis_log(
        '{ "input_i" : "-inf", "input_tp" : "nan" }',
        file_duration=4.0,
    )
    assert loudness is not None
    assert loudness.integrated is None
    assert loudness.true_peak is None


def test_orphan_silence_end_does_not_crash() -> None:
    segments = parse_silence_segments("silence_end: 3.0 | silence_duration: 3.0", file_duration=5)
    assert len(segments) == 1
    assert segments[0].duration == pytest.approx(3.0)
    assert parse_black_segments("nothing") == []


def test_missing_ffmpeg_on_a_real_file_is_exit_3(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not a video")
    result = run_script("qc.py", [str(video)], env=env_without_ffmpeg())
    assert result.returncode == 3
    assert "ffmpeg" in result.stderr.lower()


def test_bad_silence_noise_is_usage() -> None:
    result = run_script("qc.py", ["video.mp4", "--silence-noise", "loud"])
    assert result.returncode == 2
