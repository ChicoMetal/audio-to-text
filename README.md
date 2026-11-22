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
   - Reasoning models "think" before answering. That is on by default because it gives clearly better punctuation and term fixes (10 lines: ~20 s vs ~2.6 s). Use `--no-think` for a fast, lighter pass.
   - Models/runners without JSON-schema support (e.g. Ollama's MLX runner) are handled automatically.
4. The Whisper model (`large-v3-turbo`, ~1.6 GB) downloads automatically on first transcription.

Check everything with `a2t doctor`.

## Usage

```bash
a2t record                       # system audio only (Zoom, Teams, Meet... whatever the Mac plays)
a2t record --mic                 # system audio + your microphone, as separate tracks
a2t record --mic -n weekly-sync  # name the session
                                 # Ctrl+C to stop

a2t process                      # transcribe + clean up the latest recording
a2t process recordings/2026-11-21_100000_weekly-sync \
    --context "Weekly sync of the loyalty platform team" \
    --glossary terms.txt         # names/acronyms, one per line
```

Individual steps: `a2t transcribe`, `a2t refine`. Other commands: `a2t list`, `a2t devices`, `a2t doctor`.
You can also process any existing audio/video file: `a2t process ~/Downloads/call.m4a`.

Language is auto-detected; force it with `--language es` (recommended for mixed-language meetings when the first minutes are quiet).

### Output (in `recordings/<date>_<name>/`)

| File | What |
|---|---|
| `system.wav`, `mic.wav`, `mixed.wav` | The tracks (16 kHz mono) and a mix for playback |
| `transcript.raw.md/.json` | Whisper output, exactly as recognised |
| `transcript.md` | **Final readable transcript**: `**[00:12:03] Me:** ...` |
| `transcript.json` | Same, structured: per segment `start`, `end`, `speaker`, `text`, `raw_text`, `status` — best input for later AI summaries |

With `--mic`, the mic track is labelled **Me** and system audio **Remote** (`--me Carlos --remote Team` to rename). This gives you speaker attribution without diarization models.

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
  recorder.py    system + microphone recorders      pipeline.py   transcribe / refine a session
  transcribe.py  faster-whisper wrapper             refine.py     Ollama cleanup + faithfulness checks
  transcript.py  data model, merge, rendering       cli.py        `a2t` commands
tests/           pytest suite (`pytest -q`)
```
