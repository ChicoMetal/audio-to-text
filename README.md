# audio-to-text

Record a meeting on macOS, turn it into a reliable transcript, and keep it in a format that is ready for AI summaries or topic Q&A later.

```
record ──► transcribe (Whisper, local) ──► refine (Ollama, local) ──► transcript.md / transcript.json
 system audio                raw transcript          fixes terms, punctuation,
 (+ optional mic)            with timestamps         filler words — never adds content
```

Everything runs locally. Nothing leaves your machine.

## Setup

The virtualenv is already created in `.venv` with all dependencies. To recreate it:

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
source .venv/bin/activate        # gives you the `a2t` command
```

Then, once:

1. **Screen & System Audio Recording permission.** macOS gates system-audio capture behind this permission. Run `a2t doctor --capture`; if it fails, enable your terminal app in *System Settings → Privacy & Security → Screen & System Audio Recording*, then **fully quit and reopen the terminal**. (Only audio is recorded, never the screen.)
2. **Microphone permission**, only if you use `--mic`: macOS asks the first time.
3. **Ollama model** for the cleanup step. The default is `qwen3.6:35b-a3b` (`ollama pull qwen3.6:35b-a3b`, ~23 GB). Any other model works via `--ollama-model` / `A2T_OLLAMA_MODEL`; a smaller one such as `qwen2.5:7b` is fine on less RAM.
   - Reasoning models can "think" before answering (`--think`). It is **off by default**: measured on real Whisper output it was ~20x slower (a 55 s clip: 46 s vs 2 s, so roughly an hour for a one-hour meeting) and it paraphrased what people said, while the fast mode fixed the real recognition errors and left the rest alone.
   - Models/runners without JSON-schema support (e.g. Ollama's MLX runner) are handled automatically.
4. The Whisper model (`large-v3-turbo`, ~1.6 GB) downloads automatically on first transcription.

Check everything with `a2t doctor`.

## Web interface

Prefer clicking to typing? Start the browser UI:

```bash
a2t web              # opens http://127.0.0.1:8765
```

- **Record** system audio and/or your microphone with live level meters, a timer and warnings if a source is silent. Recording runs in the background: closing the tab doesn't stop it, and a red "Recording" pill follows you around the app.
- **Process** with a dialog for language, number of speakers, meeting context, names/terms, and models. Optional **auto-transcribe when you stop**. Progress is shown per stage (Whisper → speaker identification → Ollama clean-up), with a Cancel button. Processing keeps running if you close the tab.
- **Read** the transcript with speakers in colour, **search** with next/previous, **filter by speaker**, and flip between **Cleaned** and **Original** (what Whisper heard) to check the AI's edits. Sentences the AI's edit was rejected for are underlined.
- **Listen along**: click any sentence or timestamp to jump the audio there; the current sentence is highlighted and followed.
- **Rename speakers** in place (rename onto an existing name to **merge** two speakers that were split).
- **Copy** the transcript (paste it into your AI tool) or **download** `.md` / `.json`, cleaned or original.
- **Import** an audio/video file by button or by dropping it on the page. **Delete** moves a recording to the Trash (recoverable).
- Light/dark follows macOS; the button in the header overrides it.

Everything stays on your Mac. The server listens on `127.0.0.1` only (there is no option to expose it, since there is no login). It also rejects requests whose `Host` header isn't `localhost`/`127.0.0.1` and requires a custom header on every state-changing request, so a web page you happen to visit can't start recordings or read transcripts through your browser.

Same `--out-dir` / `A2T_RECORDINGS_DIR` as the CLI: `a2t web --out-dir ~/Meetings`. Options: `--port`, `--no-open`.

### Developing the UI

The page is plain HTML + [Alpine.js](https://alpinejs.dev) (vendored, so it works offline) styled with [Tailwind CSS](https://tailwindcss.com). The compiled stylesheet `web/static/app.css` is committed, so **using** the app needs no Node. After changing classes in `index.html` / `app.js`, rebuild it:

```bash
scripts/build-css.sh          # add --watch while developing
```

That downloads the official standalone Tailwind CLI (no `npm install`) into `.tools/` and verifies its pinned SHA-256 before running it. Apple Silicon only, as written.

## Usage

```bash
a2t record                       # system audio only (Zoom, Teams, Meet... whatever the Mac plays)
a2t record --mic                 # system audio + your microphone, as separate tracks
a2t record --mic -n weekly-sync  # name the session
                                 # Ctrl+C to stop

a2t process                      # transcribe + identify speakers + clean up the latest recording
a2t process recordings/2026-11-21_100000_weekly-sync \
    --context "Weekly sync of the loyalty platform team" \
    --glossary terms.txt         # names/acronyms, one per line
```

Individual steps: `a2t transcribe`, `a2t refine`. Other commands: `a2t rename`, `a2t list`, `a2t devices`, `a2t doctor`.
You can also process any existing audio/video file: `a2t process ~/Downloads/call.m4a`.

Language is auto-detected; force it with `--language es` (recommended for mixed-language meetings when the first minutes are quiet).

### Output (in `recordings/<date>_<name>/`)

| File | What |
|---|---|
| `system.wav`, `mic.wav`, `mixed.wav` | The tracks (16 kHz mono) and a mix for playback |
| `transcript.raw.md/.json` | Whisper output, exactly as recognised |
| `transcript.md` | **Final readable transcript**: `**[00:12:03] Me:** ...` |
| `transcript.json` | Same, structured: per segment `start`, `end`, `speaker`, `text`, `raw_text`, `status` — best input for later AI summaries |

### Speakers

Transcripts keep who said what, and a segment is split exactly where the speaker changes:

```
**[00:00:00] Speaker 1:** Good morning everyone. Let's start with the migration.
**[00:00:06] Me:** Thanks. The staging cluster is ready.
**[00:00:12] Speaker 2:** Great, any blockers before Tuesday?
```

- **You** are always **Me** when you record with `--mic` (separate track, so this is exact). `--me Carlos` renames it.
- **Everyone else** is told apart with local speaker diarization (pyannote segmentation + NVIDIA TitaNet embeddings via sherpa-onnx; ~47 MB, downloaded on first use, no account or token). They appear as `Speaker 1`, `Speaker 2`... in order of first appearance. Recordings without a mic track (system-only, or an imported file) are diarized the same way.
- **Give them names** afterwards, with no reprocessing: `a2t rename "Speaker 1=Maria" "Speaker 2=Juan"`.
- **If it merges or over-splits people, tell it how many there are**: `a2t process --speakers 3` (people other than you). This is far more reliable than auto-detection.
- `--no-diarize` turns it off (then it's just "Me" / "Remote" when a mic track exists).

How reliable is it? The embedding model and clustering threshold were chosen by testing on real multi-speaker recordings with known speaker counts (4, 2, 2, 2 speakers): the chosen settings got all four right, and held across a range of thresholds rather than a single lucky value. That is a small test set, so treat auto-detection as good-not-perfect, especially with very similar voices, heavy crosstalk or poor audio. Overlapping speech is assigned to one speaker. The embedding model is English-trained but handled the Chinese test recording; it is untested on Spanish meetings.

## How the transcript stays reliable

- **Whisper settings** that avoid hallucinations on meeting audio: voice-activity filtering, no cross-segment context carry-over, temperature fallback, repetition-loop removal.
- **Glossary + context** bias Whisper's spelling *and* tell the LLM how to resolve misheard names and acronyms.
- **The LLM never touches timestamps or speakers.** It only gets `{id, text}` lines and returns `{id, text}` lines under a JSON schema, at temperature 0.
- **Every edit is verified.** A line that was summarised, shortened, expanded or translated is rejected and the original Whisper text is kept (`status: "fallback"`); the header of `transcript.md` reports how many. Both the raw and the cleaned text are stored in `transcript.json`.
- **Echo removal:** if you record with speakers instead of headphones, the mic re-captures the remote voices; those duplicates are detected and dropped. Headphones are still better.

## Tips and troubleshooting

- **System track silent?** Run `a2t doctor --capture`. Usually it is the permission above, or the output device is muted. Bluetooth headsets that switch to call mode may change audio routing; test before an important meeting.
- **Slow transcription?** Use a smaller model (`-m small`, `-m medium`) or try `--device mps` (CTranslate2's experimental Apple-GPU backend; works in tests but is not the default).
- **Recording sessions are never deleted** by this tool. `recordings/` is git-ignored; move it with `--out-dir` or `A2T_RECORDINGS_DIR`.
- Ollama on another host: `--ollama-host http://host:11434`.
- Pinned `av<17`: faster-whisper 1.2 crashes with newer PyAV releases.

## Project layout

```
src/audio_to_text/
  swift/sys_audio_recorder.swift   ScreenCaptureKit helper (compiled automatically to ~/.cache/audio-to-text)
  recorder.py    system + microphone recorders      pipeline.py   transcribe / diarize / refine a session
  transcribe.py  faster-whisper wrapper             refine.py     Ollama cleanup + faithfulness checks
  diarize.py     who-spoke-when + word assignment   transcript.py  data model, merge, rendering
  recording.py   start/finish a recording (CLI + web)  web/   FastAPI server, Alpine.js + Tailwind UI
  cli.py         `a2t` commands
tests/           pytest suite (`pytest -q`)
```
