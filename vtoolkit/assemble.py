"""Fit numbered scene clips to a timeline and mix narration over ducked music."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from vtoolkit.cli import add_version, invoke, positive_float
from vtoolkit.errors import ToolError
from vtoolkit.ffmpeg import (
    Binaries,
    audio_duration,
    concat_quote,
    extract_last_json_object,
    probe,
    require_binaries,
    run_command,
    stream_of,
    video_duration,
    video_geometry,
)
from vtoolkit.util import as_positive_float, read_text, require_dir, require_file

DEFAULT_LUFS = -14.0
DEFAULT_TRUE_PEAK = -1.5
DEFAULT_BGM_VOLUME = 0.25
DEFAULT_PRESET = "medium"
DEFAULT_CRF = 20
DEFAULT_AUDIO_BITRATE = "192k"

_PRESETS = (
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
)
_NUMBER_RE = re.compile(r"(\d+)")


@dataclass(frozen=True)
class Scene:
    duration: float
    file: str | None
    index: int


@dataclass(frozen=True)
class Fit:
    """How one clip is trimmed or padded onto the frame grid."""

    requested: float
    frames: int
    duration: float
    pad: float
    trims: bool


@dataclass(frozen=True)
class ClipPlan:
    scene: Scene
    source: Path
    source_duration: float
    fit: Fit


@dataclass(frozen=True)
class Geometry:
    width: int
    height: int
    fps: float
    fps_expr: str


@dataclass(frozen=True)
class LoudnessMeasured:
    integrated: float
    true_peak: float
    lra: float
    threshold: float
    offset: float


def plan_fit(source_duration: float, requested: float, fps: float) -> Fit:
    """Snap the requested duration to a whole number of frames and decide pad/trim.

    Padding clones the last frame (via tpad) rather than inserting black, so a
    short clip does not trip a black-frame QC check. Two extra frames of pad
    are requested so frame rounding cannot leave the clip short; the encoder
    is then stopped at exactly `frames` frames.
    """
    if requested <= 0:
        raise ToolError("Scene duration must be positive.")
    if fps <= 0:
        raise ToolError("Frame rate must be positive.")
    if source_duration < 0:
        raise ToolError("Clip duration cannot be negative.")
    frames = max(1, round(requested * fps))
    duration = frames / fps
    trims = source_duration > duration + 1e-4
    if source_duration + 1e-4 < duration:
        pad = (duration - source_duration) + (2.0 / fps)
    else:
        pad = 0.0
    return Fit(requested=requested, frames=frames, duration=duration, pad=pad, trims=trims)


def video_filter(geometry: Geometry, fit: Fit) -> str:
    parts = [
        f"fps={geometry.fps_expr}",
        f"scale={geometry.width}:{geometry.height}:force_original_aspect_ratio=decrease",
        f"pad={geometry.width}:{geometry.height}:(ow-iw)/2:(oh-ih)/2:color=black",
        "setsar=1",
        "format=yuv420p",
    ]
    if fit.pad > 0:
        parts.append(f"tpad=stop_mode=clone:stop_duration={fit.pad:.6f}")
    # Fine timebase before resetting PTS so the cloned tail starts at zero.
    parts.append("settb=AVTB")
    parts.append("setpts=PTS-STARTPTS")
    return ",".join(parts)


def _prep_audio(src: str, dst: str, duration: float, extra: str = "") -> str:
    end = f"{duration:.6f}"
    suffix = f",{extra}" if extra else ""
    return (
        f"[{src}]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"atrim=start=0:end={end},apad=whole_dur={end},asetpts=PTS-STARTPTS{suffix}[{dst}]"
    )


def mix_filtergraph(duration: float, bgm_volume: float, *, with_bgm: bool) -> str:
    """Narration on input 0, optional looping BGM on input 1.

    Sidechain: the BGM is the main input and the narration is the key, so the
    music is compressed while someone is speaking. amix keeps its default
    normalization (the sum is divided by the number of inputs). That leaves
    headroom in the intermediate WAV; loudnorm later sets integrated loudness.
    Both signals are scaled together after the compressor, so the ducking
    ratio is unchanged.
    """
    if not with_bgm:
        return _prep_audio("0:a", "mix", duration)
    narration = _prep_audio("0:a", "nar_src", duration)
    # The narration has to feed both the sidechain key and the mix. A label
    # can only be consumed once, so split it.
    split = "[nar_src]asplit=2[nar][nar_mix]"
    music = _prep_audio("1:a", "bgm", duration, extra=f"volume={bgm_volume:.6f}")
    duck = (
        "[bgm][nar]sidechaincompress="
        "threshold=0.02:ratio=8:attack=20:release=300:makeup=1:level_sc=1:mix=1[ducked]"
    )
    mix = "[ducked][nar_mix]amix=inputs=2:duration=longest:dropout_transition=0[mix]"
    return f"{narration};{split};{music};{duck};{mix}"


def loudnorm_filter(
    lufs: float,
    true_peak: float,
    measured: LoudnessMeasured | None,
    duration: float,
) -> str:
    """Two-pass linear loudnorm when measurement succeeded, else one dynamic pass.

    Input 1 is the pre-mixed WAV. It is padded or trimmed to the picture
    before loudnorm so the measurement and the encode describe the same audio.
    """
    base = f"loudnorm=I={lufs:.2f}:TP={true_peak:.2f}:LRA=11"
    if measured is None:
        body = base
    else:
        body = (
            f"{base}:measured_I={measured.integrated:.2f}"
            f":measured_LRA={measured.lra:.2f}"
            f":measured_TP={measured.true_peak:.2f}"
            f":measured_thresh={measured.threshold:.2f}"
            f":offset={measured.offset:.2f}:linear=true"
        )
    end = f"{duration:.6f}"
    return (
        f"[1:a]aresample=48000,apad=whole_dur={end},atrim=start=0:end={end},"
        f"asetpts=PTS-STARTPTS,{body}[aout]"
    )


def parse_measured(payload: dict) -> LoudnessMeasured | None:
    """Build second-pass loudnorm values. None means the measurement is unusable."""

    def num(key: str) -> float | None:
        if key not in payload:
            return None
        try:
            value = float(payload[key])
        except (TypeError, ValueError):
            return None
        if math.isnan(value) or math.isinf(value):
            return None
        return value

    integrated = num("input_i")
    true_peak = num("input_tp")
    lra = num("input_lra")
    threshold = num("input_thresh")
    offset = num("target_offset")
    if None in (integrated, true_peak, lra, threshold, offset):
        return None
    assert integrated is not None
    assert true_peak is not None
    assert lra is not None
    assert threshold is not None
    assert offset is not None
    return LoudnessMeasured(
        integrated=integrated,
        true_peak=true_peak,
        lra=lra,
        threshold=threshold,
        offset=offset,
    )


def load_scenes(path: Path) -> list[Scene]:
    require_file(path, "scenes.json")
    raw_text = read_text(path)
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ToolError(f"Could not parse {path}: {exc}") from exc
    if not isinstance(data, dict) or "scenes" not in data:
        raise ToolError(f"{path} must be a JSON object with a 'scenes' array.")
    scenes = data["scenes"]
    if not isinstance(scenes, list) or not scenes:
        raise ToolError(f"{path} 'scenes' must be a non-empty array.")
    parsed: list[Scene] = []
    explicit: list[bool] = []
    for index, item in enumerate(scenes, start=1):
        if not isinstance(item, dict):
            raise ToolError(f"Scene {index} in {path} must be an object with a duration.")
        if "duration" not in item:
            raise ToolError(f"Scene {index} in {path} is missing 'duration'.")
        duration = as_positive_float(item["duration"], f"Scene {index} duration")
        file_name: str | None = None
        if "file" in item and item["file"] is not None:
            file_name = _safe_clip_name(item["file"], index)
            explicit.append(True)
        else:
            explicit.append(False)
        parsed.append(Scene(duration=duration, file=file_name, index=index))
    if any(explicit) and not all(explicit):
        raise ToolError(
            f"{path} mixes scenes that name a file with scenes that do not. "
            "Either give every scene a 'file', or omit 'file' and pair scenes in order "
            "with the numbered clips in the folder."
        )
    return parsed


def _safe_clip_name(value: object, index: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"Scene {index} 'file' must be a file name, got {value!r}.")
    candidate = Path(value)
    if candidate.is_absolute() or len(candidate.parts) != 1 or candidate.name in {".", ".."}:
        raise ToolError(
            f"Scene {index} file {value!r} must be a file name in the clips folder, not a path."
        )
    if candidate.suffix.lower() != ".mp4":
        raise ToolError(f"Scene {index} file {value!r} must be an .mp4 clip.")
    return candidate.name


def numbered_clips(folder: Path) -> list[Path]:
    """Return mp4 clips sorted by the first integer in the filename."""
    require_dir(folder, "Clips folder")
    files = [path for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".mp4"]
    if not files:
        raise ToolError(f"No .mp4 clips found in {folder}.")
    numbered: list[tuple[int, str, Path]] = []
    unnumbered: list[str] = []
    for path in files:
        match = _NUMBER_RE.search(path.stem)
        if match is None:
            unnumbered.append(path.name)
            continue
        numbered.append((int(match.group(1)), path.name, path))
    if unnumbered:
        names = ", ".join(sorted(unnumbered))
        raise ToolError(
            "Every .mp4 in the clips folder needs a number in its name so the order is unambiguous "
            f"(for example 01.mp4, 02.mp4). These do not: {names}."
        )
    numbered.sort()
    seen: dict[int, str] = {}
    ordered: list[Path] = []
    for number, name, path in numbered:
        if number in seen:
            raise ToolError(
                f"Clips {seen[number]} and {name} share the number {number}. "
                "Each clip needs a unique number."
            )
        seen[number] = name
        ordered.append(path)
    return ordered


def resolve_clips(folder: Path, scenes: list[Scene]) -> list[Path]:
    require_dir(folder, "Clips folder")
    if scenes[0].file is not None:
        resolved: list[Path] = []
        for scene in scenes:
            assert scene.file is not None
            path = folder / scene.file
            if not path.is_file():
                raise ToolError(
                    f"Scene {scene.index} names {scene.file}, which is not in {folder}."
                )
            resolved.append(path)
        return resolved
    clips = numbered_clips(folder)
    if len(clips) != len(scenes):
        names = ", ".join(path.name for path in clips)
        raise ToolError(
            f"scenes.json has {len(scenes)} scene(s) but {folder} has {len(clips)} numbered "
            f"mp4 file(s) ({names}). Add the missing clip or remove the extra scene."
        )
    return clips


def _even(value: int, label: str) -> int:
    if value <= 0:
        raise ToolError(f"{label} must be positive, got {value}.")
    if value % 2:
        raise ToolError(f"{label} must be even for yuv420p H.264, got {value}.")
    return value


def _make_even_up(value: int) -> int:
    return value if value % 2 == 0 else value + 1


def resolve_geometry(
    info: dict, width: int | None, height: int | None, fps: float | None
) -> Geometry:
    detected = video_geometry(info)
    if width is None and height is None:
        if detected is None:
            raise ToolError(
                "Could not read width, height, and frame rate from the first clip. Pass --width, --height, and --fps."
            )
        src_w, src_h, src_fps, expr = detected
        use_w = _make_even_up(src_w)
        use_h = _make_even_up(src_h)
        use_fps = src_fps if fps is None else fps
        if fps is not None:
            expr = _fps_expr(fps)
        elif abs(use_fps - src_fps) > 1e-6:
            expr = _fps_expr(use_fps)
        return Geometry(width=use_w, height=use_h, fps=use_fps, fps_expr=expr)
    if width is None or height is None:
        raise ToolError("Pass both --width and --height, or neither to use the first clip.")
    use_w = _even(width, "Width")
    use_h = _even(height, "Height")
    if fps is not None:
        if fps <= 0:
            raise ToolError("Frame rate must be positive.")
        return Geometry(width=use_w, height=use_h, fps=fps, fps_expr=_fps_expr(fps))
    if detected is None:
        raise ToolError("Could not read a frame rate from the first clip. Pass --fps.")
    _w, _h, src_fps, expr = detected
    return Geometry(width=use_w, height=use_h, fps=src_fps, fps_expr=expr)


def _fps_expr(fps: float) -> str:
    if abs(fps - round(fps)) < 1e-3:
        return str(round(fps))
    return f"{fps:.6f}"


def _log(message: str) -> None:
    print(message, file=sys.stderr)


def _require_video(info: dict, path: Path) -> float:
    if stream_of(info, "video") is None:
        raise ToolError(f"{path} has no video stream.")
    duration = video_duration(info)
    if duration is None or duration <= 0:
        raise ToolError(f"{path} has no positive video duration. Is it a video clip?")
    return duration


def _require_audio(info: dict, path: Path, label: str) -> float:
    if stream_of(info, "audio") is None:
        raise ToolError(f"{label} has no audio stream: {path}")
    duration = audio_duration(info)
    if duration is None or duration <= 0:
        raise ToolError(f"Could not read a duration from {label.lower()}: {path}")
    return duration


def fit_clip(
    binaries: Binaries,
    plan: ClipPlan,
    geometry: Geometry,
    output: Path,
    preset: str,
    crf: int,
) -> None:
    action = "trim" if plan.fit.trims else ("pad" if plan.fit.pad > 0 else "keep")
    extra = f" {plan.fit.pad:.3f}s" if plan.fit.pad > 0 else ""
    _log(
        f"scene {plan.scene.index}: {plan.source.name} "
        f"{plan.source_duration:.3f}s -> {plan.fit.duration:.3f}s ({action}{extra})"
    )
    if abs(plan.fit.duration - plan.fit.requested) > 0.0005:
        _log(
            f"warning: scene {plan.scene.index} duration {plan.fit.requested:.3f}s "
            f"snapped to {plan.fit.duration:.3f}s ({plan.fit.frames} frames at {geometry.fps:.3f} fps)"
        )
    cmd = [
        binaries.ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-fflags",
        "+genpts",
        "-i",
        str(plan.source),
        "-vf",
        video_filter(geometry, plan.fit),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-vsync",
        "cfr",
        "-video_track_timescale",
        "90000",
        "-frames:v",
        str(plan.fit.frames),
        str(output),
    ]
    run_command(cmd)
    info = probe(binaries, output)
    actual = video_duration(info)
    if actual is None:
        raise ToolError(f"Fitted clip for scene {plan.scene.index} has no duration.")
    slack = max(0.08, 2.0 / geometry.fps)
    if abs(actual - plan.fit.duration) > slack:
        raise ToolError(
            f"Fitted clip {plan.source.name} is {actual:.3f}s but scene {plan.scene.index} "
            f"should be {plan.fit.duration:.3f}s. ffmpeg did not trim or pad it to the frame grid."
        )


def concat_videos(
    binaries: Binaries,
    clips: list[Path],
    output: Path,
    expected: float,
    fps: float,
    preset: str,
    crf: int,
    work: Path,
) -> float:
    if len(clips) == 1:
        shutil.copyfile(clips[0], output)
    else:
        _log(f"concatenating {len(clips)} clips")
        try:
            _concat_copy(binaries, clips, output, work)
            info = probe(binaries, output)
            actual = video_duration(info) or 0.0
            if abs(actual - expected) > max(0.25, len(clips) / fps):
                raise ToolError(
                    f"concat copy produced {actual:.3f}s, expected about {expected:.3f}s"
                )
        except ToolError as exc:
            summary = str(exc).splitlines()[0]
            _log(f"warning: stream copy concat failed ({summary}). Re-encoding the join.")
            _concat_reencode(binaries, clips, output, preset, crf)
    info = probe(binaries, output)
    actual = video_duration(info)
    if actual is None or actual <= 0:
        raise ToolError("Concatenated picture has no duration.")
    slack = max(0.25, len(clips) / fps)
    if abs(actual - expected) > slack:
        raise ToolError(
            f"Joined picture is {actual:.3f}s but the scenes add up to {expected:.3f}s."
        )
    return actual


def _concat_copy(binaries: Binaries, clips: list[Path], output: Path, work: Path) -> None:
    listing = work / "concat.txt"
    lines = [f"file {concat_quote(path.resolve())}" for path in clips]
    listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_command(
        [
            binaries.ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-c",
            "copy",
            str(output),
        ]
    )


def _concat_reencode(
    binaries: Binaries, clips: list[Path], output: Path, preset: str, crf: int
) -> None:
    cmd = [binaries.ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    labels = []
    for index, clip in enumerate(clips):
        cmd.extend(["-i", str(clip)])
        labels.append(f"[{index}:v]")
    graph = "".join(labels) + f"concat=n={len(clips)}:v=1:a=0[v]"
    cmd.extend(
        [
            "-filter_complex",
            graph,
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-vsync",
            "cfr",
            str(output),
        ]
    )
    run_command(cmd)


def render_mix(
    binaries: Binaries,
    narration: Path,
    bgm: Path | None,
    duration: float,
    bgm_volume: float,
    output: Path,
) -> None:
    if bgm is None:
        _log("mixing narration")
    else:
        _log("mixing narration over ducked BGM")
    cmd = [
        binaries.ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(narration),
    ]
    if bgm is not None:
        # -stream_loop is an input option and must sit immediately before -i.
        cmd.extend(["-stream_loop", "-1", "-i", str(bgm)])
    cmd.extend(
        [
            "-filter_complex",
            mix_filtergraph(duration, bgm_volume, with_bgm=bgm is not None),
            "-map",
            "[mix]",
            "-t",
            f"{duration:.6f}",
            "-c:a",
            "pcm_f32le",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(output),
        ]
    )
    run_command(cmd)


def measure_loudness(
    binaries: Binaries, wav_path: Path, lufs: float, true_peak: float
) -> LoudnessMeasured | None:
    _log(f"measuring loudness (target {lufs:.1f} LUFS)")
    cmd = [
        binaries.ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-i",
        str(wav_path),
        "-af",
        f"loudnorm=I={lufs:.2f}:TP={true_peak:.2f}:LRA=11:print_format=json",
        "-f",
        "null",
        "-",
    ]
    completed = run_command(cmd)
    try:
        payload = extract_last_json_object(completed.stderr or "")
    except ToolError as exc:
        _log(f"warning: {exc} Falling back to a single loudnorm pass.")
        return None
    measured = parse_measured(payload)
    if measured is None:
        _log(
            "warning: loudness measurement was not usable (silence or non-finite levels). Using a single loudnorm pass."
        )
    return measured


def mux(
    binaries: Binaries,
    video: Path,
    mix_wav: Path,
    output: Path,
    duration: float,
    lufs: float,
    true_peak: float,
    measured: LoudnessMeasured | None,
    audio_bitrate: str,
) -> None:
    mode = "two-pass" if measured is not None else "single-pass"
    _log(f"normalizing loudness to {lufs:.1f} LUFS ({mode}) and writing {output}")
    # The mix WAV is already exactly `duration`. Pad/trim again so encoder
    # priming cannot leave the audio short of the picture.
    graph = loudnorm_filter(lufs, true_peak, measured, duration)
    cmd = [
        binaries.ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-i",
        str(mix_wav),
        "-filter_complex",
        graph,
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        audio_bitrate,
        "-ar",
        "48000",
        "-ac",
        "2",
        "-t",
        f"{duration:.6f}",
        "-movflags",
        "+faststart",
        str(output),
    ]
    run_command(cmd)


def _bitrate(text: str) -> str:
    import re

    if not re.fullmatch(r"\d+[kK]", text):
        raise argparse.ArgumentTypeError("audio bitrate must look like 192k")
    return text.lower()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="assemble.py",
        description=(
            "Concatenate numbered scene clips in order, trim or pad each clip to the "
            "duration in scenes.json, and mix narration over optional background music. "
            "Music is ducked with a sidechain compressor keyed by the narration. "
            "The mix is loudness-normalized to -14 LUFS and written as H.264 + AAC MP4. "
            "Audio attached to the scene clips is not used."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "examples:\n"
            "  python assemble.py --clips clips/ --scenes examples/scenes.json \\\n"
            "      --narration narration.wav --bgm music.mp3 --output final.mp4\n"
            "  python assemble.py --clips clips/ --scenes examples/scenes.json \\\n"
            "      --narration narration.wav --output final.mp4 --width 1920 --height 1080 --fps 30\n"
        ),
    )
    add_version(parser)
    parser.add_argument(
        "--clips", required=True, type=Path, help="Folder of numbered .mp4 scene clips."
    )
    parser.add_argument(
        "--scenes", required=True, type=Path, help="JSON file with per-scene durations."
    )
    parser.add_argument(
        "--narration", required=True, type=Path, help="Narration audio (wav, mp3, m4a, ...)."
    )
    parser.add_argument(
        "--bgm",
        type=Path,
        default=None,
        help="Optional background music. Looped or trimmed to the picture.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination .mp4 path. Overwritten if it exists.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Output width. Default: first clip, rounded up to even.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Output height. Default: first clip, rounded up to even.",
    )
    parser.add_argument(
        "--fps", type=positive_float, default=None, help="Output frame rate. Default: first clip."
    )
    parser.add_argument(
        "--bgm-volume",
        type=positive_float,
        default=DEFAULT_BGM_VOLUME,
        help="Linear gain applied to BGM before sidechain ducking.",
    )
    parser.add_argument(
        "--lufs", type=float, default=DEFAULT_LUFS, help="Integrated loudness target."
    )
    parser.add_argument(
        "--true-peak", type=float, default=DEFAULT_TRUE_PEAK, help="True-peak ceiling in dBTP."
    )
    parser.add_argument(
        "--preset", choices=_PRESETS, default=DEFAULT_PRESET, help="libx264 preset."
    )
    parser.add_argument(
        "--crf", type=int, default=DEFAULT_CRF, help="libx264 CRF (0-51, lower is higher quality)."
    )
    parser.add_argument(
        "--audio-bitrate", type=_bitrate, default=DEFAULT_AUDIO_BITRATE, help="AAC bitrate."
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep fitted clips and the mix WAV instead of deleting them.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Directory for intermediate files. Implies they are kept.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.output.suffix.lower() != ".mp4":
        raise ToolError(f"Output must be an .mp4 file, got {args.output}.")
    if args.crf < 0 or args.crf > 51:
        raise ToolError(f"--crf must be between 0 and 51, got {args.crf}.")
    if args.lufs >= 0:
        raise ToolError(f"--lufs must be negative, got {args.lufs}.")
    if args.true_peak > 0:
        raise ToolError(f"--true-peak must be 0 or negative dBTP, got {args.true_peak}.")
    if args.bgm_volume > 4:
        raise ToolError(f"--bgm-volume must be between 0 and 4, got {args.bgm_volume}.")
    if (args.width is None) ^ (args.height is None):
        raise ToolError("Pass both --width and --height, or neither.")


@contextmanager
def _workspace(args: argparse.Namespace) -> Iterator[Path]:
    if args.keep_temp or args.work_dir is not None:
        work = args.work_dir if args.work_dir is not None else Path.cwd() / "assemble-work"
        work.mkdir(parents=True, exist_ok=True)
        _log(f"keeping intermediate files in {work}")
        yield work
        return
    with tempfile.TemporaryDirectory(prefix="assemble-") as name:
        yield Path(name)


def _guard_output(output: Path, inputs: list[Path]) -> None:
    try:
        resolved = output.resolve()
    except OSError as exc:
        raise ToolError(f"Could not resolve output path {output}: {exc}") from exc
    for source in inputs:
        try:
            if source.exists() and source.resolve() == resolved:
                raise ToolError(f"Refusing to write {output} because it is also an input.")
        except OSError:
            continue
    if output.exists() and output.is_dir():
        raise ToolError(f"Output path is a directory: {output}")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ToolError(f"Could not create output directory {output.parent}: {exc}") from exc


def assemble(args: argparse.Namespace) -> float:
    _validate_args(args)
    scenes = load_scenes(args.scenes)
    clips = resolve_clips(args.clips, scenes)
    narration = require_file(args.narration, "Narration")
    bgm = require_file(args.bgm, "BGM") if args.bgm is not None else None
    output = args.output
    inputs = [args.scenes.resolve(), narration, *clips]
    if bgm is not None:
        inputs.append(bgm)
    _guard_output(output, inputs)

    binaries = require_binaries()
    narration_info = probe(binaries, narration)
    narration_seconds = _require_audio(narration_info, narration, "Narration")
    bgm_seconds: float | None = None
    if bgm is not None:
        bgm_info = probe(binaries, bgm)
        bgm_seconds = _require_audio(bgm_info, bgm, "BGM")

    probed: list[tuple[Scene, Path, dict, float]] = []
    for scene, clip in zip(scenes, clips):
        info = probe(binaries, clip)
        source_duration = _require_video(info, clip)
        probed.append((scene, clip, info, source_duration))

    first_info = probed[0][2]
    geometry = resolve_geometry(first_info, args.width, args.height, args.fps)
    detected = video_geometry(first_info)
    if detected is not None and (detected[0] != geometry.width or detected[1] != geometry.height):
        _log(
            f"warning: output size is {geometry.width}x{geometry.height}; "
            f"the first clip is {detected[0]}x{detected[1]} and will be scaled or padded"
        )

    fitted_plans: list[ClipPlan] = []
    for scene, clip, _info, source_duration in probed:
        fit = plan_fit(source_duration, scene.duration, geometry.fps)
        fitted_plans.append(
            ClipPlan(scene=scene, source=clip, source_duration=source_duration, fit=fit)
        )
    expected = sum(plan.fit.duration for plan in fitted_plans)
    _log(f"picture {expected:.3f}s at {geometry.width}x{geometry.height}, {geometry.fps:.3f} fps")
    if narration_seconds + 0.05 < expected:
        _log(
            f"warning: narration is {narration_seconds:.2f}s but the picture is {expected:.2f}s; "
            "padding narration with silence"
        )
    elif narration_seconds > expected + 0.05:
        _log(
            f"warning: narration is {narration_seconds:.2f}s but the picture is {expected:.2f}s; "
            "trimming narration to the picture"
        )
    if bgm_seconds is not None and bgm_seconds + 0.05 < expected:
        _log(f"warning: BGM is {bgm_seconds:.2f}s and will be looped to {expected:.2f}s")

    with _workspace(args) as work:
        fitted_paths: list[Path] = []
        for index, plan in enumerate(fitted_plans):
            destination = work / f"clip_{index:03d}.mp4"
            fit_clip(binaries, plan, geometry, destination, args.preset, args.crf)
            fitted_paths.append(destination)
        picture = work / "picture.mp4"
        actual = concat_videos(
            binaries,
            fitted_paths,
            picture,
            expected,
            geometry.fps,
            args.preset,
            args.crf,
            work,
        )
        mix_path = work / "mix.wav"
        render_mix(binaries, narration, bgm, actual, args.bgm_volume, mix_path)
        measured = measure_loudness(binaries, mix_path, args.lufs, args.true_peak)
        mux(
            binaries,
            picture,
            mix_path,
            output,
            actual,
            args.lufs,
            args.true_peak,
            measured,
            args.audio_bitrate,
        )
    return actual


def run(args: argparse.Namespace) -> int:
    duration = assemble(args)
    print(f"wrote {args.output} ({duration:.3f}s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    return invoke(build_parser(), run, argv)


if __name__ == "__main__":
    sys.exit(main())
