"""Pass/fail QC for a finished video."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from vtoolkit.cli import add_version, any_float, invoke, positive_float
from vtoolkit.errors import ToolError
from vtoolkit.ffmpeg import (
    Binaries,
    extract_last_json_object,
    format_duration,
    probe,
    require_binaries,
    stream_duration,
    stream_of,
    video_geometry,
)
from vtoolkit.util import require_file

# The assembler targets -14 LUFS and -1.5 dBTP. QC allows a little slack so
# AAC encoding does not fail a file that was normalized correctly.
DEFAULT_LUFS = -14.0
DEFAULT_LUFS_TOLERANCE = 1.0
DEFAULT_MAX_TRUE_PEAK = -1.0
DEFAULT_SILENCE_SECONDS = 2.0
DEFAULT_SILENCE_NOISE = "-40dB"
DEFAULT_BLACK_MIN = 0.1
DEFAULT_DURATION_TOLERANCE = 0.25
DEFAULT_FPS_TOLERANCE = 0.05

_BLACK_RE = re.compile(
    r"black_start:\s*([0-9.]+)\s+black_end:\s*([0-9.]+)\s+black_duration:\s*([0-9.]+)"
)
_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)")


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    duration: float


@dataclass(frozen=True)
class Loudness:
    integrated: float | None
    true_peak: float | None


@dataclass
class Measurements:
    path: Path
    duration: float | None
    width: int | None
    height: int | None
    fps: float | None
    loudness: Loudness | None
    black_segments: list[Segment] = field(default_factory=list)
    silence_segments: list[Segment] = field(default_factory=list)
    has_audio: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Criteria:
    expected_duration: float | None = None
    duration_tolerance: float = DEFAULT_DURATION_TOLERANCE
    target_lufs: float = DEFAULT_LUFS
    lufs_tolerance: float = DEFAULT_LUFS_TOLERANCE
    max_true_peak: float = DEFAULT_MAX_TRUE_PEAK
    max_silence: float = DEFAULT_SILENCE_SECONDS
    silence_noise: str = DEFAULT_SILENCE_NOISE
    black_min: float = DEFAULT_BLACK_MIN
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    fps_tolerance: float = DEFAULT_FPS_TOLERANCE


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    message: str


@dataclass
class Report:
    path: Path
    checks: list[Check]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)


def _finite(value: float | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def parse_loudness_payload(payload: dict) -> Loudness:
    def field(name: str) -> float | None:
        if name not in payload:
            return None
        raw = payload[name]
        try:
            return _finite(float(raw))
        except (TypeError, ValueError):
            return None

    return Loudness(integrated=field("input_i"), true_peak=field("input_tp"))


def parse_black_segments(log: str) -> list[Segment]:
    segments: list[Segment] = []
    for match in _BLACK_RE.finditer(log):
        start = float(match.group(1))
        end = float(match.group(2))
        duration = float(match.group(3))
        segments.append(Segment(start=start, end=end, duration=duration))
    return segments


def parse_silence_segments(log: str, file_duration: float | None) -> list[Segment]:
    """Pair silencedetect start/end lines. A start with no end runs to EOF."""
    events: list[tuple[int, str, re.Match[str]]] = []
    for match in _SILENCE_START_RE.finditer(log):
        events.append((match.start(), "start", match))
    for match in _SILENCE_END_RE.finditer(log):
        events.append((match.start(), "end", match))
    events.sort(key=lambda item: item[0])

    segments: list[Segment] = []
    open_start: float | None = None
    for _, kind, match in events:
        if kind == "start":
            open_start = float(match.group(1))
            continue
        end = float(match.group(1))
        duration = float(match.group(2))
        start = open_start if open_start is not None else max(0.0, end - duration)
        segments.append(Segment(start=start, end=end, duration=duration))
        open_start = None
    if open_start is not None and file_duration is not None:
        duration = max(0.0, file_duration - open_start)
        segments.append(Segment(start=open_start, end=file_duration, duration=duration))
    return segments


def parse_analysis_log(
    log: str, file_duration: float | None
) -> tuple[list[Segment], list[Segment], Loudness | None]:
    black = parse_black_segments(log)
    silence = parse_silence_segments(log, file_duration)
    loudness: Loudness | None
    try:
        loudness = parse_loudness_payload(extract_last_json_object(log))
    except ToolError:
        loudness = None
    return black, silence, loudness


def collect_measurements(
    path: Path,
    criteria: Criteria,
    binaries: Binaries | None = None,
) -> Measurements:
    require_file(path, "Video")
    binaries = binaries or require_binaries()
    try:
        info = probe(binaries, path)
    except ToolError as exc:
        raise ToolError(f"Could not read {path}: {exc}") from exc

    video = stream_of(info, "video")
    if video is None:
        raise ToolError(f"{path} has no video stream. QC expects a finished video file.")
    audio = stream_of(info, "audio")
    duration = format_duration(info)
    if duration is None:
        duration = stream_duration(video)
    geometry = video_geometry(info)
    width = height = None
    fps = None
    if geometry is not None:
        width, height, fps, _expr = geometry

    measurements = Measurements(
        path=path,
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        loudness=None,
        has_audio=audio is not None,
    )

    command = [binaries.ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-i", str(path)]
    black_min = max(criteria.black_min, 0.0)
    # blackdetect's d=0 logs nothing useful on some builds; keep a tiny floor.
    detect_d = black_min if black_min > 0 else 0.001
    command.extend(
        [
            "-vf",
            f"blackdetect=d={detect_d:.6f}:pic_th=0.98:pix_th=0.10",
        ]
    )
    if audio is not None:
        noise = criteria.silence_noise
        silence_d = max(criteria.max_silence, 0.0)
        command.extend(
            [
                "-af",
                (
                    f"silencedetect=n={noise}:d={silence_d:.6f},"
                    "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json"
                ),
            ]
        )
    else:
        measurements.notes.append("no audio stream")
    command.extend(["-f", "null", "-"])
    log = _analysis_log(command, path)
    black, silence, loudness = parse_analysis_log(log, duration)
    measurements.black_segments = black
    measurements.silence_segments = silence
    measurements.loudness = loudness
    return measurements


def _analysis_log(command: list[str], path: Path) -> str:
    """Run the QC filters. A non-zero status is still usable if ffmpeg reported stats.

    loudnorm exits non-zero on digital silence on some builds. The black-frame and
    silence lines are still in the log, and the report should fail those checks
    instead of aborting.
    """
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except (FileNotFoundError, OSError) as exc:
        raise ToolError(f"Could not execute {command[0]}: {exc}") from exc
    log = completed.stderr or ""
    useful = ("black_start:" in log) or ("silence_start:" in log) or ("{" in log)
    if completed.returncode != 0 and not useful:
        kept = [line for line in log.splitlines() if line.strip()]
        tail = "\n".join(kept[-40:])
        detail = f"\n{tail}" if tail else ""
        raise ToolError(f"ffmpeg could not analyze {path} (exit {completed.returncode}).{detail}")
    return log


def _fmt_seconds(value: float) -> str:
    return f"{value:.3f}s"


def evaluate(measurements: Measurements, criteria: Criteria) -> Report:
    checks = [
        _check_duration(measurements, criteria),
        _check_loudness(measurements, criteria),
        _check_true_peak(measurements, criteria),
        _check_black(measurements, criteria),
        _check_silence(measurements, criteria),
        _check_resolution(measurements, criteria),
        _check_fps(measurements, criteria),
    ]
    return Report(path=measurements.path, checks=checks)


def _check_duration(measurements: Measurements, criteria: Criteria) -> Check:
    duration = _finite(measurements.duration)
    if duration is None or duration <= 0:
        return Check("duration", False, "duration is missing or not positive")
    if criteria.expected_duration is None:
        return Check("duration", True, _fmt_seconds(duration))
    delta = abs(duration - criteria.expected_duration)
    message = (
        f"{_fmt_seconds(duration)} (expected {_fmt_seconds(criteria.expected_duration)} "
        f"± {criteria.duration_tolerance:.3f}s)"
    )
    return Check("duration", delta <= criteria.duration_tolerance + 1e-6, message)


def _check_loudness(measurements: Measurements, criteria: Criteria) -> Check:
    if not measurements.has_audio:
        return Check("loudness", False, "no audio stream")
    if measurements.loudness is None or measurements.loudness.integrated is None:
        return Check("loudness", False, "integrated loudness was not reported")
    value = measurements.loudness.integrated
    ok = abs(value - criteria.target_lufs) <= criteria.lufs_tolerance + 1e-6
    message = (
        f"{value:.2f} LUFS (target {criteria.target_lufs:.1f} ± {criteria.lufs_tolerance:.1f})"
    )
    return Check("loudness", ok, message)


def _check_true_peak(measurements: Measurements, criteria: Criteria) -> Check:
    if not measurements.has_audio:
        return Check("true_peak", False, "no audio stream")
    if measurements.loudness is None or measurements.loudness.true_peak is None:
        return Check("true_peak", False, "true peak was not reported")
    value = measurements.loudness.true_peak
    ok = value <= criteria.max_true_peak + 1e-6
    message = f"{value:.2f} dBTP (limit {criteria.max_true_peak:.1f})"
    return Check("true_peak", ok, message)


def _check_black(measurements: Measurements, criteria: Criteria) -> Check:
    offenders = [
        segment
        for segment in measurements.black_segments
        if segment.duration + 1e-6 >= criteria.black_min
    ]
    if not offenders:
        floor = f"{criteria.black_min:.2f}s" if criteria.black_min > 0 else "any"
        return Check("black_frames", True, f"none at or above {floor}")
    longest = max(offenders, key=lambda segment: segment.duration)
    message = (
        f"{len(offenders)} segment(s), longest {_fmt_seconds(longest.duration)} "
        f"at {longest.start:.3f}-{longest.end:.3f}"
    )
    return Check("black_frames", False, message)


def _check_silence(measurements: Measurements, criteria: Criteria) -> Check:
    if not measurements.has_audio:
        return Check("silence", False, "no audio stream")
    offenders = [
        segment
        for segment in measurements.silence_segments
        if segment.duration + 1e-3 >= criteria.max_silence
    ]
    if not offenders:
        return Check("silence", True, f"no gaps over {criteria.max_silence:.1f}s")
    longest = max(offenders, key=lambda segment: segment.duration)
    message = (
        f"{len(offenders)} gap(s) over {criteria.max_silence:.1f}s, longest "
        f"{_fmt_seconds(longest.duration)} at {longest.start:.3f}-{longest.end:.3f}"
    )
    return Check("silence", False, message)


def _check_resolution(measurements: Measurements, criteria: Criteria) -> Check:
    if not measurements.width or not measurements.height:
        return Check("resolution", False, "width or height is missing")
    actual = f"{measurements.width}x{measurements.height}"
    if criteria.width is None and criteria.height is None:
        return Check("resolution", True, actual)
    expected = f"{criteria.width}x{criteria.height}"
    ok = measurements.width == criteria.width and measurements.height == criteria.height
    if ok:
        return Check("resolution", True, actual)
    return Check("resolution", False, f"{actual} (expected {expected})")


def _check_fps(measurements: Measurements, criteria: Criteria) -> Check:
    fps = _finite(measurements.fps)
    if fps is None:
        return Check("fps", False, "frame rate is missing")
    if criteria.fps is None:
        return Check("fps", True, f"{fps:.3f} fps")
    ok = abs(fps - criteria.fps) <= criteria.fps_tolerance + 1e-6
    message = f"{fps:.3f} fps (expected {criteria.fps:.3f} ± {criteria.fps_tolerance:.3f})"
    return Check("fps", ok, message)


def render_text(report: Report) -> str:
    lines = [f"QC report: {report.path}"]
    for check in report.checks:
        status = "PASS" if check.passed else "FAIL"
        lines.append(f"{check.name:<13} {status:<4}  {check.message}")
    lines.append("-" * 40)
    lines.append(f"{'OVERALL':<13} {'PASS' if report.passed else 'FAIL'}")
    return "\n".join(lines) + "\n"


def render_json(report: Report) -> str:
    payload = {
        "file": str(report.path),
        "passed": report.passed,
        "checks": [
            {"name": check.name, "passed": check.passed, "message": check.message}
            for check in report.checks
        ],
    }
    return json.dumps(payload, indent=2) + "\n"


def _noise_level(text: str) -> str:
    if not re.fullmatch(r"-?\d+(\.\d+)?dB", text):
        raise argparse.ArgumentTypeError("silence noise must look like -40dB")
    return text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qc.py",
        description=(
            "Check a finished video: duration, integrated loudness (LUFS) and true peak, "
            "black frames, silence gaps, resolution, and frame rate. "
            "Print a pass/fail report. Exit 0 if every check passes, 1 if any fail, "
            "2 on bad arguments, 3 if the file cannot be analyzed."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "examples:\n"
            "  python qc.py final.mp4\n"
            "  python qc.py final.mp4 --expected-duration 15 --width 1920 --height 1080 --fps 30 --json\n"
        ),
    )
    add_version(parser)
    parser.add_argument("video", type=Path, help="Finished .mp4 (or any file ffprobe can read).")
    parser.add_argument(
        "--expected-duration",
        type=positive_float,
        default=None,
        help="Expected duration in seconds.",
    )
    parser.add_argument(
        "--duration-tolerance",
        type=positive_float,
        default=DEFAULT_DURATION_TOLERANCE,
        help="Allowed absolute duration error in seconds.",
    )
    parser.add_argument(
        "--target-lufs", type=any_float, default=DEFAULT_LUFS, help="Integrated loudness target."
    )
    parser.add_argument(
        "--lufs-tolerance",
        type=positive_float,
        default=DEFAULT_LUFS_TOLERANCE,
        help="Allowed absolute error around the loudness target.",
    )
    parser.add_argument(
        "--max-true-peak",
        type=any_float,
        default=DEFAULT_MAX_TRUE_PEAK,
        help="Maximum true peak in dBTP. Louder than this fails.",
    )
    parser.add_argument(
        "--max-silence",
        type=positive_float,
        default=DEFAULT_SILENCE_SECONDS,
        help="Silence at or above this many seconds fails.",
    )
    parser.add_argument(
        "--silence-noise",
        type=_noise_level,
        default=DEFAULT_SILENCE_NOISE,
        help="silencedetect noise floor.",
    )
    parser.add_argument(
        "--black-min",
        type=any_float,
        default=DEFAULT_BLACK_MIN,
        help="Black segments at or above this many seconds fail. Use 0 to flag any detected black.",
    )
    parser.add_argument("--width", type=int, default=None, help="Expected width in pixels.")
    parser.add_argument("--height", type=int, default=None, help="Expected height in pixels.")
    parser.add_argument("--fps", type=positive_float, default=None, help="Expected frame rate.")
    parser.add_argument(
        "--fps-tolerance",
        type=positive_float,
        default=DEFAULT_FPS_TOLERANCE,
        help="Allowed absolute frame-rate error.",
    )
    parser.add_argument("--json", action="store_true", help="Print the report as JSON.")
    return parser


def criteria_from_args(args: argparse.Namespace) -> Criteria:
    if (args.width is None) ^ (args.height is None):
        raise ToolError("Pass both --width and --height, or neither.")
    if args.width is not None and (args.width <= 0 or args.height <= 0):
        raise ToolError("Width and height must be positive.")
    if args.black_min < 0:
        raise ToolError("--black-min cannot be negative.")
    if args.target_lufs >= 0:
        raise ToolError("--target-lufs must be negative (loudness below full scale).")
    return Criteria(
        expected_duration=args.expected_duration,
        duration_tolerance=args.duration_tolerance,
        target_lufs=args.target_lufs,
        lufs_tolerance=args.lufs_tolerance,
        max_true_peak=args.max_true_peak,
        max_silence=args.max_silence,
        silence_noise=args.silence_noise,
        black_min=args.black_min,
        width=args.width,
        height=args.height,
        fps=args.fps,
        fps_tolerance=args.fps_tolerance,
    )


def run(args: argparse.Namespace) -> int:
    try:
        criteria = criteria_from_args(args)
    except ToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        measurements = collect_measurements(args.video, criteria)
    except ToolError as exc:
        # Unreadable input is not a failed QC check.
        print(f"error: {exc}", file=sys.stderr)
        return 3
    report = evaluate(measurements, criteria)
    sys.stdout.write(render_json(report) if args.json else render_text(report))
    return 0 if report.passed else 1


def main(argv: list[str] | None = None) -> int:
    return invoke(build_parser(), run, argv)


__all__ = ["evaluate", "main", "parse_analysis_log"]


if __name__ == "__main__":
    sys.exit(main())
