"""Scene matching, fit math, and the ducking filter graph."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.conftest import env_without_ffmpeg, run_script
from vtoolkit.assemble import (
    Geometry,
    LoudnessMeasured,
    concat_quote,
    load_scenes,
    loudnorm_filter,
    mix_filtergraph,
    parse_measured,
    plan_fit,
    resolve_clips,
    resolve_geometry,
    video_filter,
)
from vtoolkit.errors import ToolError
from vtoolkit.ffmpeg import extract_last_json_object, require_binaries


def _write(folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(b"")


def _scenes(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_help() -> None:
    result = run_script("assemble.py", ["--help"])
    assert result.returncode == 0
    assert "scenes.json" in result.stdout
    assert "sidechain" in result.stdout.lower() or "ducked" in result.stdout.lower()
    assert "--bgm" in result.stdout
    assert "-14" in result.stdout


def test_missing_args_exit_2() -> None:
    result = run_script("assemble.py", [])
    assert result.returncode == 2


def test_numbered_order_is_numeric_not_lexical(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    for name in ("10.mp4", "2.mp4", "01.mp4"):
        _write(clips, name)
    scenes = load_scenes(
        _scenes(
            tmp_path / "scenes.json",
            {"scenes": [{"duration": 1}, {"duration": 1}, {"duration": 1}]},
        )
    )
    resolved = resolve_clips(clips, scenes)
    assert [path.name for path in resolved] == ["01.mp4", "2.mp4", "10.mp4"]


def test_explicit_file_order_follows_the_json(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    _write(clips, "10.mp4")
    _write(clips, "02.mp4")
    scenes = load_scenes(
        _scenes(
            tmp_path / "scenes.json",
            {"scenes": [{"file": "10.mp4", "duration": 1}, {"file": "02.mp4", "duration": 2}]},
        )
    )
    resolved = resolve_clips(clips, scenes)
    assert [path.name for path in resolved] == ["10.mp4", "02.mp4"]


def test_count_mismatch_names_both_sides(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    _write(clips, "01.mp4")
    scenes = load_scenes(
        _scenes(tmp_path / "scenes.json", {"scenes": [{"duration": 1}, {"duration": 2}]})
    )
    with pytest.raises(ToolError, match=r"2 scene\(s\).+1 numbered"):
        resolve_clips(clips, scenes)


def test_duplicate_and_unnumbered_clips(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    _write(clips, "01.mp4")
    _write(clips, "scene_1.mp4")
    scenes = load_scenes(
        _scenes(tmp_path / "scenes.json", {"scenes": [{"duration": 1}, {"duration": 1}]})
    )
    with pytest.raises(ToolError, match="share the number 1"):
        resolve_clips(clips, scenes)

    other = tmp_path / "other"
    _write(other, "intro.mp4")
    with pytest.raises(ToolError, match="intro.mp4"):
        resolve_clips(other, scenes[:1])


def test_scene_json_errors(tmp_path: Path) -> None:
    broken = tmp_path / "bad.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ToolError, match="parse"):
        load_scenes(broken)

    mixed = _scenes(
        tmp_path / "mixed.json",
        {"scenes": [{"duration": 1, "file": "01.mp4"}, {"duration": 1}]},
    )
    with pytest.raises(ToolError, match="mixes scenes"):
        load_scenes(mixed)

    boolean = _scenes(tmp_path / "bool.json", {"scenes": [{"duration": True}]})
    with pytest.raises(ToolError, match="number"):
        load_scenes(boolean)

    with pytest.raises(ToolError, match="not a path"):
        load_scenes(
            _scenes(
                tmp_path / "escape.json", {"scenes": [{"file": "../secret.mp4", "duration": 1}]}
            )
        )


def test_cli_bad_json_does_not_need_ffmpeg(tmp_path: Path) -> None:
    scenes = tmp_path / "scenes.json"
    scenes.write_text("{", encoding="utf-8")
    result = run_script(
        "assemble.py",
        [
            "--clips",
            str(tmp_path),
            "--scenes",
            str(scenes),
            "--narration",
            str(tmp_path / "narration.wav"),
            "--output",
            str(tmp_path / "out.mp4"),
        ],
    )
    assert result.returncode == 1
    assert result.stderr.startswith("error:")
    assert "parse" in result.stderr


def test_cli_missing_ffmpeg_is_explicit(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    _write(clips, "01.mp4")
    scenes = _scenes(tmp_path / "scenes.json", {"scenes": [{"duration": 1.0}]})
    narration = tmp_path / "narration.wav"
    narration.write_bytes(b"")
    result = run_script(
        "assemble.py",
        [
            "--clips",
            str(clips),
            "--scenes",
            str(scenes),
            "--narration",
            str(narration),
            "--output",
            str(tmp_path / "out.mp4"),
        ],
        env=env_without_ffmpeg(),
    )
    assert result.returncode == 1
    assert "ffmpeg" in result.stderr.lower()
    assert "ffprobe" in result.stderr.lower()


def test_plan_fit_trim_pad_and_snap() -> None:
    trim = plan_fit(3.0, 2.0, 30)
    assert trim.frames == 60
    assert trim.duration == pytest.approx(2.0)
    assert trim.trims
    assert trim.pad == 0

    pad = plan_fit(2.0, 3.0, 30)
    assert pad.frames == 90
    assert pad.duration == pytest.approx(3.0)
    assert not pad.trims
    assert pad.pad == pytest.approx(1.0 + 2.0 / 30)

    keep = plan_fit(2.0, 2.0, 30)
    assert keep.pad == 0
    assert not keep.trims

    snapped = plan_fit(1.0, 1.01, 30)
    assert snapped.frames == 30
    assert snapped.duration == pytest.approx(1.0)


def test_video_filter_pads_only_when_needed() -> None:
    geometry = Geometry(width=320, height=240, fps=30, fps_expr="30")
    pad = plan_fit(1.0, 2.0, 30)
    trim = plan_fit(2.0, 1.0, 30)
    padded = video_filter(geometry, pad)
    trimmed = video_filter(geometry, trim)
    assert "tpad=stop_mode=clone" in padded
    assert "tpad" not in trimmed
    assert "scale=320:240" in trimmed
    assert "fps=30" in trimmed


def test_mix_graph_ducks_bgm_with_narration_as_sidechain() -> None:
    graph = mix_filtergraph(7.5, 0.25, with_bgm=True)
    assert "[bgm][nar]sidechaincompress=" in graph
    assert "asplit=2[nar][nar_mix]" in graph
    assert "[ducked][nar_mix]amix=" in graph
    assert "volume=0.250000" in graph
    assert graph.endswith("[mix]")
    assert "amix=" in graph
    solo = mix_filtergraph(7.5, 0.25, with_bgm=False)
    assert "sidechaincompress" not in solo
    assert solo.endswith("[mix]")


def test_loudnorm_two_pass_uses_measured_values() -> None:
    measured = LoudnessMeasured(
        integrated=-20.0, true_peak=-3.0, lra=5.0, threshold=-30.0, offset=1.2
    )
    graph = loudnorm_filter(-14, -1.5, measured, 7.5)
    assert graph.startswith("[1:a]")
    assert "measured_I=-20.00" in graph
    assert "linear=true" in graph
    assert "atrim=start=0:end=7.500000" in graph
    dynamic = loudnorm_filter(-14, -1.5, None, 7.5)
    assert "measured_I" not in dynamic
    assert "loudnorm=I=-14.00:TP=-1.50" in dynamic


def test_unusable_loudness_measurement_falls_back() -> None:
    assert (
        parse_measured(
            {
                "input_i": "-inf",
                "input_tp": "-1",
                "input_lra": "1",
                "input_thresh": "-2",
                "target_offset": "0",
            }
        )
        is None
    )
    parsed = parse_measured(
        {
            "input_i": "-18.5",
            "input_tp": "-2.5",
            "input_lra": "4.0",
            "input_thresh": "-28.0",
            "target_offset": "0.47",
        }
    )
    assert parsed is not None
    assert parsed.integrated == pytest.approx(-18.5)
    assert parsed.offset == pytest.approx(0.47)


def test_extract_json_from_noisy_log() -> None:
    log = 'frame=1\n{\n  "input_i" : "-14.20",\n  "input_tp" : "-1.50"\n}\n'
    payload = extract_last_json_object(log)
    assert payload["input_i"] == "-14.20"
    with pytest.raises(ToolError, match="loudness JSON"):
        extract_last_json_object("no json here")


def test_concat_quote_escapes_quotes() -> None:
    quoted = concat_quote(Path("/tmp/it's a clip.mp4"))
    assert quoted.startswith("'")
    assert "\\'" in quoted


def test_geometry_rounds_odd_sources_and_rejects_odd_requests() -> None:
    info = {
        "streams": [
            {"codec_type": "video", "width": 1919, "height": 1080, "avg_frame_rate": "30000/1001"}
        ]
    }
    geometry = resolve_geometry(info, None, None, None)
    assert geometry.width == 1920
    assert geometry.height == 1080
    assert geometry.fps_expr == "30000/1001"
    with pytest.raises(ToolError, match="even"):
        resolve_geometry(info, 1919, 1080, 30)


def test_missing_binaries_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FFMPEG", raising=False)
    monkeypatch.delenv("FFPROBE", raising=False)
    monkeypatch.setattr("vtoolkit.ffmpeg.shutil.which", lambda _name: None)
    with pytest.raises(ToolError, match="ffmpeg"):
        require_binaries()
