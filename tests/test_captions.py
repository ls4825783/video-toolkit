"""Caption timing: proportional cues, no overlap, at most two lines."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest

from tests.conftest import run_script
from vtoolkit.captions import (
    build_cues,
    format_ms,
    format_srt,
    script_to_line_groups,
    wrap_line,
)
from vtoolkit.errors import ToolError


def test_help() -> None:
    result = run_script("captions.py", ["--help"])
    assert result.returncode == 0
    assert "SRT" in result.stdout
    assert "--duration" in result.stdout
    assert "--audio" in result.stdout


def test_missing_args_exit_2() -> None:
    result = run_script("captions.py", [])
    assert result.returncode == 2


def test_wraps_and_packs_two_lines() -> None:
    text = "one two three four five six seven eight nine ten"
    groups = script_to_line_groups(text, max_chars=16, max_lines=2)
    assert groups
    for group in groups:
        assert 1 <= len(group) <= 2
        for line in group:
            assert len(line) <= 16


def test_long_word_is_split() -> None:
    lines = wrap_line("supercalifragilistic", max_chars=8)
    assert lines == ["supercal", "ifragili", "stic"]


def test_blank_lines_do_not_create_empty_cues() -> None:
    groups = script_to_line_groups("Hello.\n\n\nWorld.", max_chars=42, max_lines=2)
    assert groups == [["Hello.", "World."]]


def test_empty_script_errors() -> None:
    with pytest.raises(ToolError, match="empty"):
        build_cues("   \n\n", duration=5)


def test_duration_too_short_for_cue_count() -> None:
    text = "\n".join(["aa"] * 10)  # 10 lines -> 5 cues
    with pytest.raises(ToolError, match="too short"):
        build_cues(text, duration=0.004)


def test_timings_are_proportional_and_do_not_overlap() -> None:
    script = "aa\naa\nbbbbbb\nbbbbbb\n"
    cues = build_cues(script, duration=16.0, max_chars=42, max_lines=2)
    assert len(cues) == 2
    assert all(len(cue.lines) <= 2 for cue in cues)
    assert cues[0].start_ms == 0
    assert cues[-1].end_ms == 16000
    for current, nxt in pairwise(cues):
        assert current.end_ms < nxt.start_ms
        assert current.end_ms > current.start_ms
    # Underlying spans are 4s and 12s (weights 4 and 12). The displayed end of
    # a non-final cue is 1 ms early so inclusive players do not see an overlap.
    first_span = cues[1].start_ms - cues[0].start_ms
    second_span = 16000 - cues[1].start_ms
    assert first_span == 4000
    assert second_span == 12000


def test_single_cue_covers_the_whole_narration() -> None:
    cues = build_cues("Hello there.", duration=3.25)
    assert len(cues) == 1
    assert cues[0].start_ms == 0
    assert cues[0].end_ms == 3250
    assert cues[0].lines == ("Hello there.",)


def test_srt_timestamps() -> None:
    assert format_ms(0) == "00:00:00,000"
    assert format_ms(3_661_500) == "01:01:01,500"
    cues = build_cues("Hello.\nAgain.\nThird.\nFourth.", duration=2)
    text = format_srt(cues)
    assert text.startswith("1\n00:00:00,000 --> ")
    assert "\n\n2\n" in text
    assert text.endswith("\n")
    assert "-->" in text


def test_cli_writes_srt(tmp_path: Path) -> None:
    script = tmp_path / "script.txt"
    script.write_text("First line of the story.\nSecond line of the story.\n", encoding="utf-8")
    output = tmp_path / "captions.srt"
    result = run_script(
        "captions.py",
        ["--script", str(script), "--duration", "4", "--output", str(output)],
    )
    assert result.returncode == 0, result.stderr
    body = output.read_text(encoding="utf-8")
    assert "First line of the story." in body
    assert "Second line of the story." in body
    assert body.strip().splitlines()[0] == "1"


def test_cli_rejects_non_srt_output(tmp_path: Path) -> None:
    script = tmp_path / "script.txt"
    script.write_text("Hello.\n", encoding="utf-8")
    result = run_script(
        "captions.py",
        ["--script", str(script), "--duration", "2", "--output", str(tmp_path / "out.txt")],
    )
    assert result.returncode == 1
    assert "error:" in result.stderr
    assert ".srt" in result.stderr


def test_max_lines_above_two_rejected() -> None:
    with pytest.raises(ToolError, match="2"):
        script_to_line_groups("Hello.", max_chars=42, max_lines=3)
