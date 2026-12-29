"""Build a non-overlapping SRT whose cue lengths follow the script."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from vtoolkit.cli import add_version, invoke, positive_float
from vtoolkit.errors import ToolError
from vtoolkit.util import read_text, require_file

MAX_LINES = 2
DEFAULT_MAX_CHARS = 42


@dataclass(frozen=True)
class Cue:
    index: int
    start_ms: int
    end_ms: int
    lines: tuple[str, ...]

    @property
    def start(self) -> float:
        return self.start_ms / 1000.0

    @property
    def end(self) -> float:
        return self.end_ms / 1000.0


def wrap_line(text: str, max_chars: int) -> list[str]:
    """Word-wrap one physical line. Words longer than max_chars are split."""
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = ""
    for word in words:
        pieces = [word[i : i + max_chars] for i in range(0, len(word), max_chars)]
        for piece in pieces:
            if not current:
                current = piece
            elif len(current) + 1 + len(piece) <= max_chars:
                current = f"{current} {piece}"
            else:
                lines.append(current)
                current = piece
    if current:
        lines.append(current)
    return lines


def script_to_line_groups(text: str, max_chars: int, max_lines: int) -> list[list[str]]:
    """Turn script text into cues of at most `max_lines` wrapped lines.

    Blank lines are paragraph breaks and do not become empty cues. Existing
    line breaks are kept, then any line longer than `max_chars` is wrapped.
    """
    if max_chars < 8:
        raise ToolError("Max characters per line must be at least 8.")
    if max_lines < 1 or max_lines > MAX_LINES:
        raise ToolError(f"Max lines per cue must be 1 or {MAX_LINES}.")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise ToolError("Script is empty.")
    lines: list[str] = []
    for raw in normalized.split("\n"):
        stripped = raw.strip()
        if not stripped:
            continue
        lines.extend(wrap_line(stripped, max_chars))
    if not lines:
        raise ToolError("Script is empty.")
    return [lines[i : i + max_lines] for i in range(0, len(lines), max_lines)]


def allocate_durations(weights: list[int], total_ms: int) -> list[int]:
    """Split total_ms across weights with the largest-remainder method.

    Every cue gets at least 1 ms, and the durations sum to total_ms.
    """
    count = len(weights)
    if count == 0:
        raise ToolError("No caption cues to time.")
    if total_ms <= 0:
        raise ToolError("Narration duration must be positive.")
    if total_ms < count:
        raise ToolError(
            f"Narration is {total_ms} ms, too short to give each of {count} cues its own time. "
            "Use a longer narration or a shorter script."
        )
    safe = [max(1, weight) for weight in weights]
    remaining = total_ms - count
    weight_sum = sum(safe)
    raw = [(remaining * weight) / weight_sum for weight in safe]
    extra = [math.floor(value) for value in raw]
    leftover = remaining - sum(extra)
    order = sorted(
        range(count),
        key=lambda index: (raw[index] - extra[index], safe[index]),
        reverse=True,
    )
    for index in range(leftover):
        extra[order[index % count]] += 1
    durations = [1 + amount for amount in extra]
    if sum(durations) != total_ms:
        raise ToolError("Internal error: caption timings do not cover the narration.")
    return durations


def build_cues(
    text: str, duration: float, max_chars: int = DEFAULT_MAX_CHARS, max_lines: int = MAX_LINES
) -> list[Cue]:
    if duration <= 0:
        raise ToolError("Narration duration must be positive.")
    groups = script_to_line_groups(text, max_chars, max_lines)
    total_ms = round(duration * 1000)
    weights = [sum(len(line) for line in group) for group in groups]
    spans = allocate_durations(weights, total_ms)
    cues: list[Cue] = []
    cursor = 0
    for index, (group, span) in enumerate(zip(groups, spans), start=1):
        start_ms = cursor
        end_ms = cursor + span
        # Leave 1 ms between cues when there is room, so players that treat
        # cue times as inclusive do not report an overlap. The last cue ends
        # exactly at the narration duration.
        shown_end = end_ms
        if index != len(groups) and end_ms - start_ms > 1:
            shown_end = end_ms - 1
        cues.append(Cue(index=index, start_ms=start_ms, end_ms=shown_end, lines=tuple(group)))
        cursor = end_ms
    return cues


def format_ms(total_ms: int) -> str:
    total_ms = max(total_ms, 0)
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def format_srt(cues: list[Cue]) -> str:
    blocks = []
    for cue in cues:
        body = "\n".join(cue.lines)
        blocks.append(f"{cue.index}\n{format_ms(cue.start_ms)} --> {format_ms(cue.end_ms)}\n{body}")
    return "\n\n".join(blocks) + "\n"


def duration_from_audio(path: Path) -> float:
    from vtoolkit.ffmpeg import audio_duration, probe, require_binaries, stream_of

    require_file(path, "Narration audio")
    binaries = require_binaries()
    info = probe(binaries, path)
    if stream_of(info, "audio") is None:
        raise ToolError(f"{path} has no audio stream, so it cannot time the captions.")
    duration = audio_duration(info)
    if duration is None or duration <= 0:
        raise ToolError(f"Could not read a duration from {path}.")
    return duration


def write_srt(
    script: Path, output: Path, duration: float, max_chars: int, max_lines: int
) -> list[Cue]:
    text = read_text(script)
    cues = build_cues(text, duration, max_chars=max_chars, max_lines=max_lines)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(format_srt(cues), encoding="utf-8")
    except OSError as exc:
        raise ToolError(f"Could not write {output}: {exc}") from exc
    return cues


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="captions.py",
        description=(
            "Write an SRT file from a narration script. Cue length follows the "
            "number of characters in the cue, cues do not overlap, and each cue "
            "has at most two lines."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "examples:\n"
            "  python captions.py --script examples/script.txt --duration 15.5 --output captions.srt\n"
            "  python captions.py --script examples/script.txt --audio narration.wav --output captions.srt\n"
        ),
    )
    add_version(parser)
    parser.add_argument(
        "--script", required=True, type=Path, help="UTF-8 script. Blank lines separate paragraphs."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--duration", type=positive_float, help="Narration length in seconds.")
    source.add_argument(
        "--audio", type=Path, help="Narration audio file. Duration is read with ffprobe."
    )
    parser.add_argument("--output", required=True, type=Path, help="Destination .srt path.")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help="Maximum characters per caption line.",
    )
    parser.add_argument(
        "--max-lines", type=int, default=MAX_LINES, help="Maximum lines per cue (1 or 2)."
    )
    return parser


def run(args: argparse.Namespace) -> int:
    if args.output.suffix.lower() != ".srt":
        raise ToolError(f"Output must be an .srt file, got {args.output}.")
    if args.audio is not None:
        duration = duration_from_audio(args.audio)
        print(f"narration duration {duration:.3f}s from {args.audio}", file=sys.stderr)
    else:
        duration = float(args.duration)
    cues = write_srt(args.script, args.output, duration, args.max_chars, args.max_lines)
    print(f"wrote {args.output} ({len(cues)} cues, {duration:.3f}s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    return invoke(build_parser(), run, argv)


if __name__ == "__main__":
    sys.exit(main())
