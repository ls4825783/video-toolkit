# Video assembly toolkit

Three Python scripts that build a narrated video from numbered scene clips, write captions, and check the result. They shell out to `ffmpeg` and `ffprobe`. There are no third-party Python runtime dependencies.

| Script | What it does |
| --- | --- |
| `assemble.py` | Fits each clip to a duration from `scenes.json`, concatenates them, mixes narration over ducked background music, loudness-normalizes to -14 LUFS, writes H.264 + AAC MP4. |
| `captions.py` | Writes an SRT from a script. Cue length follows the text, cues do not overlap, and each cue is at most two lines. |
| `qc.py` | Prints a pass/fail report: duration, LUFS, true peak, black frames, silence gaps over 2 seconds, resolution, and frame rate. |

## Requirements

- Python 3.10 or newer
- FFmpeg 4.4 or newer on `PATH`, including `ffprobe`, with libx264 and the native AAC encoder. The audio chain uses `sidechaincompress`, `loudnorm`, `blackdetect`, and `silencedetect`.

```bash
ffmpeg -version
ffprobe -version
```

If the binaries live somewhere else:

```bash
export FFMPEG=/path/to/ffmpeg
export FFPROBE=/path/to/ffprobe
```

Install the test runner if you want it:

```bash
pip install -r requirements.txt
```

## scenes.json

```json
{
  "scenes": [
    {"file": "01.mp4", "duration": 4.5},
    {"file": "02.mp4", "duration": 6.0},
    {"file": "03.mp4", "duration": 5.0}
  ]
}
```

`duration` is seconds and must be a positive number. See `examples/scenes.json`.

Two ways to point at clips:

- Give every scene a `file` name. The name is a file inside `--clips`, not a path. Order is the order of the array.
- Omit `file` on every scene. The script takes every `.mp4` in the folder, sorts by the first number in the filename (`2.mp4` before `10.mp4`, not lexical order), and pairs them with the scenes in that order. Counts must match. A clip with no number, or two clips that share a number, is an error.

Durations are snapped to a whole number of frames at the output frame rate. A 1.01 second scene at 30 fps becomes 1.00 second (30 frames). The warning goes to stderr.

## Assemble

Scene-clip audio is dropped. The soundtrack is the narration, plus optional background music.

Short clips are padded by holding the last frame, not by inserting black, so a hold does not look like a black frame to `qc.py`. Long clips are trimmed. Every clip is scaled to the output size (default: the first clip, rounded up to even width and height) with the aspect ratio preserved.

Background music is looped or trimmed to the picture, attenuated (`--bgm-volume`, default 0.25), then ducked with `sidechaincompress` keyed by the narration. The mix is measured and run through a second, linear `loudnorm` pass at -14 LUFS with a true-peak ceiling of -1.5 dBTP. If the measurement is unusable (digital silence, for example), the script falls back to one dynamic `loudnorm` pass and says so.

```bash
python assemble.py \
  --clips clips/ \
  --scenes examples/scenes.json \
  --narration narration.wav \
  --bgm music.mp3 \
  --output final.mp4
```

Leave out `--bgm` when there is no music. `--preset` and `--crf` are passed to libx264. The default preset is `medium` and the default CRF is 20. `--keep-temp` leaves the fitted clips and the mix WAV in `./assemble-work` (or in `--work-dir`).

A narration shorter than the picture is padded with silence. A longer narration is trimmed. Either case prints a warning. The picture length is the sum of the snapped scene durations.

### Demo clips

`examples/scenes.json` expects `01.mp4`, `02.mp4`, and `03.mp4` at 4.5s, 6.0s, and 5.0s. These sources are a different length on purpose, so one clip is trimmed and one is padded:

```bash
mkdir -p demo/clips
ffmpeg -y -f lavfi -i "color=c=0x1f4e79:s=1280x720:r=30:d=5" -f lavfi -i "sine=frequency=440:duration=5" \
  -shortest -c:v libx264 -pix_fmt yuv420p -c:a aac demo/clips/01.mp4
ffmpeg -y -f lavfi -i "color=c=0x8c3a2f:s=1280x720:r=30:d=4" -f lavfi -i "sine=frequency=440:duration=4" \
  -shortest -c:v libx264 -pix_fmt yuv420p -c:a aac demo/clips/02.mp4
ffmpeg -y -f lavfi -i "color=c=0x2f6f4e:s=1280x720:r=30:d=6" -f lavfi -i "sine=frequency=440:duration=6" \
  -shortest -c:v libx264 -pix_fmt yuv420p -c:a aac demo/clips/03.mp4
ffmpeg -y -f lavfi -i "sine=frequency=220:sample_rate=48000:duration=20" -c:a pcm_s16le demo/narration.wav
ffmpeg -y -f lavfi -i "sine=frequency=110:sample_rate=48000:duration=8" -c:a pcm_s16le demo/music.wav

python assemble.py --clips demo/clips --scenes examples/scenes.json \
  --narration demo/narration.wav --bgm demo/music.wav --output demo/final.mp4
```

The joined picture is 15.5 seconds at 30 fps.

## Captions

Line breaks in the script are kept. A line longer than `--max-chars` (default 42) is word-wrapped, and a single overlong word is split. Blank lines separate paragraphs and do not become cues. Lines are then packed at most two to a cue.

Time is split in proportion to the number of characters in each cue. Cues meet end to start, with 1 ms trimmed off every cue except the last so a player that treats cue times as inclusive does not report an overlap. The last cue ends at the narration duration.

```bash
python captions.py --script examples/script.txt --duration 15.5 --output demo/captions.srt
python captions.py --script examples/script.txt --audio demo/narration.wav --output demo/captions.srt
```

`--audio` reads the duration with `ffprobe`. `--duration` does not need FFmpeg.

## QC

```bash
python qc.py demo/final.mp4 --expected-duration 15.5 --width 1280 --height 1080 --fps 30
python qc.py demo/final.mp4 --json
```

Default thresholds:

| Check | Passes when |
| --- | --- |
| duration | Duration is readable and positive. With `--expected-duration`, within 0.25 s. |
| loudness | Integrated loudness is -14 LUFS ± 1.0. |
| true peak | At or below -1.0 dBTP. The assembler targets -1.5, which leaves AAC a little room. |
| black frames | No black segment at or above 0.10 s (`--black-min`). Letterboxing under that threshold is ignored. |
| silence | No silence at or above 2.0 s, measured at -40 dB. |
| resolution | A video stream has width and height. With `--width` and `--height`, they match. |
| fps | Frame rate is readable. With `--fps`, within 0.05. |

Exit codes: `0` all checks passed, `1` at least one check failed, `2` bad arguments, `3` the file could not be analyzed (missing `ffmpeg`, unreadable input).

`assemble.py` and `captions.py` use `0` for success, `1` for a reported error, and `2` for bad arguments. Errors go to stderr and start with `error:`.

## Tests

```bash
python -m pytest
```

Unit tests cover timing, clip ordering, filter graphs, and QC decisions without media. `tests/test_integration.py` builds short synthetic clips with `ffmpeg` (solid-color video and sine tones), assembles them, and runs QC. That file is skipped when `ffmpeg` is not installed.

## What the assembler will not do

- It will not keep audio that is already on the scene clips.
- It will not write over an input. If `--output` is the narration, the music, a clip, or `scenes.json`, it stops.
- `file` entries cannot be absolute paths or contain a directory.
