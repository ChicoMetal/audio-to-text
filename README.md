# audio-to-text

Record a meeting on macOS, turn it into a reliable transcript, and keep it in a format that is ready for AI summaries or topic Q&A later.

```
record ──► transcribe (Whisper, local) ──► refine (Ollama, local) ──► transcript.md / transcript.json
 system audio                raw transcript          fixes terms, punctuation,
 (+ optional mic)            with timestamps         filler words — never adds content
```

Everything runs locally by default: nothing leaves your machine. The one exception is the optional [ElevenLabs engine](#elevenlabs-optional-cloud-engine), which is **off** unless you turn on its switch in the web app.

## Requirements

- **macOS 13 or newer** (system-audio capture uses ScreenCaptureKit). Developed and tested on Apple Silicon, macOS 27.
- **Xcode command line tools** (`xcode-select --install`): a tiny Swift helper is compiled automatically on first use.
- **Python 3.10+**.
- **[Ollama](https://ollama.com)** running with a model pulled, for the clean-up step (optional: `--skip-refine` transcribes without it).
- **Disk:** Whisper `large-v3-turbo` ~1.6 GB, speaker models ~47 MB, plus whatever Ollama model you choose. Recordings are ~115 MB per hour per track.

## Quick start

```bash
cd audio-to-text
source .venv/bin/activate        # gives you the `a2t` command (or call .venv/bin/a2t directly)
a2t doctor --capture             # one-time check: permissions, helper, Ollama
a2t web                          # record, process and read transcripts in the browser
```

Prefer the terminal? `a2t record --mic` → Ctrl+C → `a2t process`. Details below.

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

## Dictionary: teach it your project's words

Speech recognition keeps mishearing project names ("calc" instead of "KalC"). Put them in your personal dictionary and every transcript is corrected automatically:

```
# ~/.config/audio-to-text/dictionary.txt   (find it with: a2t dictionary path)
calc: KalC                  # whenever "calc" is heard, write "KalC"
calc, kalk, cow sea: KalC   # several mishearings of one term
Kobie                       # no colon: just remember this spelling
```

```bash
a2t dictionary add calc KalC          # or edit the file by hand / use the web UI
a2t dictionary add "calc, kalk" KalC
a2t dictionary list
a2t dictionary test "the Calc is slow"   # → the KalC is slow
a2t dictionary apply --all               # fix recordings you already processed
a2t dictionary remove kalk
```

- **Whole words, any capitalisation:** "calc" also catches "Calc" and "calc's" but never "calculate". The result is always written exactly as in the dictionary. Longer phrases win over shorter ones, and later lines override earlier ones.
- **Deterministic and final:** replacements are plain text substitution, not AI. They run after Whisper and **again after the Ollama clean-up**, so the model can't undo them. They also fix the "Original" view and the Markdown/JSON files.
- **Helps recognition too:** the correct spellings are given to Whisper as a prompt and to the language model as a glossary, which prevents some mistakes instead of just fixing them.
- **Not retroactive by itself:** a new entry only affects new transcripts until you run `a2t dictionary apply` (or "Save & fix existing recordings" in the web UI). There's no undo button: to reverse an entry, add the opposite one (`KalC: calc`) and apply it. Use `a2t dictionary test` first for risky words, since a very common word (say `can`) will be replaced everywhere.
- **In the web UI:** the **Dictionary** button opens an editor with a live "Try it" box and line-by-line validation. Better still: **select a word in any transcript** and click **Add to dictionary**, then choose whether to fix this recording or all of them.
- The path can be changed with `A2T_DICTIONARY=/path/to/dictionary.txt` (for example to keep it in a git repo).

## Web interface

Prefer clicking to typing? Start the browser UI:

```bash
a2t web              # opens http://127.0.0.1:8765
```

- **Record** system audio and/or your microphone with live level meters, a timer and warnings if a source is silent. Recording runs in the background: closing the tab doesn't stop it, and a red "Recording" pill follows you around the app.
- **Process** with a dialog for language, number of speakers, meeting context, names/terms, and models, plus the optional **ElevenLabs** cloud engine: a master **switch in the top bar**, off by default. Optional **auto-transcribe when you stop**. Progress is shown per stage (Whisper → speaker identification → Ollama clean-up), with a Cancel button. Processing keeps running if you close the tab.
- **Read** the transcript with speakers in colour, **search** with next/previous, **filter by speaker**, and flip between **Cleaned** and **Original** (the text before the AI clean-up, with your dictionary already applied) to check the AI's edits. Sentences the AI's edit was rejected for are underlined.
- **Listen along**: click any sentence or timestamp to jump the audio there; the current sentence is highlighted and followed.
- **Dictionary**: manage your project terms, or select a word in a transcript and add it to the dictionary on the spot (see above).
- **Voices:** name a speaker once and click **Remember voice**; later recordings recognise them (see *Known voices*). The **Voices** button lists, renames, merges and forgets people.
- **Rename speakers** in place (rename onto an existing name to **merge** two speakers that were split).
- **Copy** the transcript (paste it into your AI tool) or **download** `.md` / `.json`, cleaned or original.
- **Import** an audio/video file by button or by dropping it on the page. **Delete** moves a recording to the Trash (recoverable).
- Light/dark follows macOS; the button in the header overrides it.

Everything stays on your Mac (unless you turn on the ElevenLabs switch). The server listens on `127.0.0.1` only (there is no option to expose it, since there is no login). It also rejects requests whose `Host` header isn't `localhost`/`127.0.0.1` and requires a custom header on every state-changing request, so a web page you happen to visit can't start recordings or read transcripts through your browser.

Same `--out-dir` / `A2T_RECORDINGS_DIR` as the CLI: `a2t web --out-dir ~/Meetings`. Options: `--port`, `--no-open`.

### Stopping and restarting

`a2t web` runs in the terminal where you started it.

- **Stop:** press **Ctrl+C** there. **Restart:** Ctrl+C, then run `a2t web` again.
- Lost the terminal or started it in the background? `pkill -f "a2t web"` stops it; `lsof -i :8765` shows what is using the port. "Port 8765 is already in use" means an old copy is still running (or use `--port 8766`).
- **Recording in progress?** Stop it from the UI first. A normal stop (Ctrl+C / `pkill`) also saves it properly, but a hard kill (`kill -9`) or closing the terminal window leaves the audio file without its bookkeeping: it shows up as an "Empty" recording and the file may not play.
- **Processing in progress?** Stopping the server cancels that job (the recording is safe; just run it again).
- Closing the **browser tab** stops nothing: recording and processing continue in the background.
- After changing **Python** code, restart the server. After changing the **HTML/JS/CSS**, just refresh the page. Dictionary edits need neither.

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

### Command reference

`TARGET` is a session folder, an audio/video file, or `latest` (the default). Add `--help` to any command.

| Command | What it does | Main options |
|---|---|---|
| `a2t web` | Browser interface | `--port`, `--no-open`, `--out-dir` |
| `a2t record` | Record system audio and/or mic (Ctrl+C to stop) | `--mic/--no-mic`, `--system/--no-system`, `--mic-device`, `-n/--name`, `-d/--duration`, `--out-dir` |
| `a2t process [TARGET]` | Transcribe + identify speakers + clean up | everything below, plus `--skip-refine` and `--engine` |
| `a2t transcribe [TARGET]` | Whisper + speaker identification only | `-m/--model`, `-l/--language`, `-g/--glossary`, `-c/--context`, `--me`, `--speaker-label`, `--diarize/--no-diarize`, `-s/--speakers`, `--device cpu\|mps`, `--engine whisper\|elevenlabs` |
| `a2t refine [TARGET]` | Ollama clean-up of an existing transcript | `-o/--ollama-model`, `--ollama-host`, `-c/--context`, `-g/--glossary`, `--think/--no-think` |
| `a2t rename "Speaker 1=Maria" ...` | Name detected speakers (or merge two) | `--session` |
| `a2t dictionary add\|remove\|list\|test\|apply\|path` | Your personal term dictionary | `apply --all` |
| `a2t speakers list\|remember\|accept\|forget\|rename\|match` | Known voices (see below) | `remember "Speaker 2" --as Maria`, `match` shows the scores |
| `a2t list` | List recordings | |
| `a2t devices` | List microphones | |
| `a2t doctor` | Check the setup | `--capture` plays a sound and verifies capture |

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `A2T_RECORDINGS_DIR` | `./recordings` | Where sessions are stored (same as `--out-dir`) |
| `A2T_WHISPER_MODEL` | `large-v3-turbo` | Whisper model |
| `A2T_OLLAMA_MODEL` | `qwen3.6:35b-a3b` | Model for the clean-up |
| `A2T_OLLAMA_HOST` / `OLLAMA_HOST` | `localhost:11434` | Ollama server |
| `A2T_THINK` | off | Let reasoning models think (slower) |
| `A2T_DEVICE` | `cpu` | `mps` for the experimental Apple-GPU backend |
| `A2T_DICTIONARY` | `~/.config/audio-to-text/dictionary.txt` | Personal dictionary file |
| `A2T_CACHE_DIR` | `~/.cache/audio-to-text` | Compiled audio helper and speaker models |
| `A2T_ENV_FILE` | | Path of the `.env` file to use (see ElevenLabs below) |
| `A2T_SPEAKERS_FILE` | `~/.config/audio-to-text/speakers.json` | The registry of known voices |
| `A2T_SETTINGS_FILE` | `~/.config/audio-to-text/settings.json` | Where the web app saves the ElevenLabs switch |
| `ELEVENLABS_*` | | ElevenLabs settings; normally set in `.env` (table below) |

### Where things are stored

| What | Where |
|---|---|
| Recordings and transcripts | `./recordings/<date>_<name>/` (or `--out-dir`) |
| Personal dictionary | `~/.config/audio-to-text/dictionary.txt` |
| The ElevenLabs switch, voice-recognition thresholds | `~/.config/audio-to-text/settings.json` (absent = ElevenLabs off, default thresholds) |
| Known voices (voiceprints) | `~/.config/audio-to-text/speakers.json` (owner-only, `0600`) |
| ElevenLabs credentials and voices | `.env` (first found: `$A2T_ENV_FILE`, `./.env`, the project folder's `.env`, `~/.config/audio-to-text/.env`); git-ignored |
| System-audio helper, speaker models | `~/.cache/audio-to-text/` |
| Whisper models | `~/.cache/huggingface/hub/` |
| Ollama models | managed by Ollama |
| Web UI preferences (last options, theme) | your browser's local storage |

Deleting a recording in the web UI moves its folder to the macOS Trash; the tool never deletes a finished recording outright. (The only thing it removes is the empty folder of a recording that failed to start.)

### Output (in `recordings/<date>_<name>/`)

| File | What |
|---|---|
| `system.wav`, `mic.wav`, `mixed.wav` | The tracks (16 kHz mono) and a mix for playback |
| `transcript.raw.md/.json` | Whisper's output (your dictionary applied), before the AI clean-up |
| `transcript.md` | **Final readable transcript**: `**[00:12:03] Me:** ...` |
| `transcript.json` | Same, structured: per segment `start`, `end`, `speaker`, `text`, `raw_text`, `status` — best input for later AI summaries |
| `meta.json`, `system.log` | Session bookkeeping (tracks, offsets, levels, duration) and the audio helper's log |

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

## ElevenLabs (optional cloud engine)

Instead of Whisper on your Mac you can have a recording transcribed by [ElevenLabs'](https://elevenlabs.io/docs/api-reference/speech-to-text/convert) speech-to-text (Scribe), which also labels who is speaking.

> **It uploads your audio to ElevenLabs and is billed to your ElevenLabs account.** So it is behind a **master switch that is OFF by default** and is only ever turned on by you, by hand. While it is off the flow is fully disabled: the web app can't use it and the server refuses it. The Ollama clean-up and your dictionary still run on this Mac, on the text.

**Setup:** put your key in `.env` (git-ignored; `.env.example` shows every setting):

```bash
ELEVENLABS_API_KEY=sk_...
ELEVENLABS_VOICE_1=Maria García:speaker_id_here     # Name:id  (one line per voice)
ELEVENLABS_VOICE_2=Juan:speaker_id_here
```

| Setting | Default | |
|---|---|---|
| `ELEVENLABS_API_KEY` | | Required. Without it the option is greyed out |
| `ELEVENLABS_VOICE_<n>=Name:id` / `ELEVENLABS_VOICES=Name:id,Name:id` | none | Names for the speakers ElevenLabs reports |
| `ELEVENLABS_STT_MODEL` | `scribe_v3,scribe_v2` | The Scribe model, as a comma-separated **order of preference**: the first one your account can use is used ("Scribe v3 if available"). Batch models only: `scribe_v3`, `scribe_v2`, `scribe_v2_medical`; realtime ones (`*_live`) can't take a recording |
| `ELEVENLABS_PRICE_PER_HOUR` | `scribe_v3:0.20` | Dollars per hour of audio, used for the cost estimate: `model:price,model:price` or a single number for all models |
| `ELEVENLABS_KEYTERMS` | `false` | Send your dictionary and "names & terms" to ElevenLabs as key terms (they charge extra) |
| `ELEVENLABS_USE_SPEAKER_LIBRARY` | `false` | Match speakers against your ElevenLabs workspace's speaker library |
| `ELEVENLABS_BASE_URL` | `https://api.elevenlabs.io` | For data-residency servers; plain `http://` is refused except for localhost |

`.env` is re-read on every run, so editing it needs no restart.

**The switch (web app):** the **ElevenLabs** switch in the top bar is **off** on a fresh install. Click it to turn ElevenLabs on (a confirmation explains what is uploaded); click it again to turn it off, which needs no confirmation. It is also turned **off automatically whenever you click "New recording"** (unless a recording is already in progress), so each new recording starts local; turn it back on from the top bar if you want it for that one. The state is saved on the server, so it survives restarts and is the same in every tab and browser; the header shows an amber **ON** whenever it is on.

- **Off** (default): everything runs on this Mac. The ElevenLabs option in the Process dialog is greyed out, and the server refuses requests for it even from an old tab or a script.
- **On:** ElevenLabs is the default engine for processing in the web app, **including the automatic transcription right after you stop a recording**. In the Process dialog, "Use ElevenLabs for this run" starts ticked; untick it to use Whisper for that one recording without touching the switch.
- It can't be turned on without an API key in `.env`.

**Which model, and what it cost.** `ELEVENLABS_STT_MODEL` in `.env` picks the model; with the default `scribe_v3,scribe_v2` the newest batch Scribe is used when your account has it and Scribe v2 otherwise (ElevenLabs' own error says which models exist, and the app remembers that, so it doesn't re-upload to find out again). The transcript header and the badge on the recording show the model that was actually used.

After an ElevenLabs transcription a label shows **what it cost**, for example `12 credits · ≈ $0.0024`, on the recording, on the finished-job card, in a notification, in the Markdown header and on the command line:
- **Credits** are exactly what ElevenLabs reports for the request (its `character-cost` response header), summed over the files uploaded. They include optional surcharges such as key terms.
- **Dollars** are the audio duration ElevenLabs billed × the rate for that model in `ELEVENLABS_PRICE_PER_HOUR` (`$0.20`/hour for Scribe v3 by default). If a model has no rate, ElevenLabs' own dollar figure (before overages) is shown instead. In a real test, 34.7 s of audio came to $0.001928 by this formula and ElevenLabs reported $0.0019.
- I don't read your account's usage counter for this: it updates minutes late, so a before/after difference would be wrong.

**Command line:** the switch doesn't apply there. `a2t process --engine elevenlabs` is itself the explicit opt-in for that one command, and the default stays Whisper.

**How it differs from the local path**
- Whisper and the on-device speaker identification are skipped; ElevenLabs labels the speakers. Your microphone track is still exactly **"Me"**; a recording with a mic and a system track is uploaded as two files (two billable uploads).
- **Voices:** a voice is a name plus the **speaker id as ElevenLabs reports it**. Any speaker whose id matches gets that name; everyone else becomes `Speaker 1`, `Speaker 2`…. After an ElevenLabs run, the web app lists the ids it saw under *How ElevenLabs labelled the speakers*, so you can copy them into `.env`.
- **Caveat:** plain ids like `speaker_0` are numbered **per recording** (the first voice detected in that file), so a name tied to one is wrong whenever that person isn't detected first. The app warns about this. Names are only reliable with ids that stay the same across recordings, such as ElevenLabs speaker-library ids.
- Progress is an estimate (the API reports none). **Cancel** stops waiting, but an upload already sent can't be recalled.
- The transcript header and the session badge say it was transcribed with ElevenLabs.

**What has been tested:** against the real API, the model fallback (a nonexistent model first, then Scribe v3), the credits reported in the response headers, and the dollar estimate against ElevenLabs' own figure; and the request/response handling against the documented API and a stand-in server (including errors, cancellation, and the switch: off by default, enforced by the server, shared across tabs, and followed by automatic transcription), and a few short real calls with synthetic speech: diarization into two speakers, the `scribe_v3` model, and the optional key-terms setting (it fixed a misheard product name). **Not verified:** how a speaker-library match shows up in the response (ElevenLabs doesn't document it, and I had no registered speaker to try), and whether it beats Whisper on your meetings. Try both on a real recording before relying on it.

## Known voices: name someone once

Naming "Speaker 2" in every recording gets old. Tell the app who someone is **once** and it recognises them in later recordings.

1. **Remember.** After you name a speaker, click **Remember voice** (the prompt appears right after renaming, or use the small waveform icon on their chip). The app takes a *voiceprint* from their speech in that recording and stores it. From the command line: `a2t speakers remember Maria`, or `a2t speakers remember "Speaker 2" --as Maria`.
2. **Recognise.** After each transcription (Whisper or ElevenLabs alike, because the comparison happens on this Mac from the saved audio), every still-unnamed speaker is compared with the voices you remembered. The result is one of:
   - **Named automatically**, shown with its percentage and a **Not them** button (undo; that pairing isn't repeated for that speaker);
   - **Suggested**: "Speaker 3 sounds like Maria (68%)" with **Yes, it's Maria** / **No**; confirming also teaches the voiceprint;
   - **Left alone**: still "Speaker 3". Nothing is guessed.
3. **It gets better with use.** Each recording you confirm someone in adds another sample of their voice. **Check known voices** re-runs the comparison on an older recording, for example after you remembered someone later.

**Why you can trust the automatic names.** A wrong name on someone's words is worse than no name, so a name is applied automatically only when *all* of these hold: the voice matches clearly (≥ 0.70 similarity), it is clearly closer to that person than to anyone else remembered (by ≥ 0.12), and at least 75% of the speaker's speech matches turn by turn. That last test catches a case I hit in testing: when speaker separation lumps two similar-sounding people into one "speaker", the blend can score well, but its turns don't match individually, so you get a suggestion with a warning instead of one person's name on both people's words. One remembered person is never given to two speakers in the same recording. Anything weaker but plausible (≥ 0.50) is only a suggestion.

**Your own voice:** when a recording has a microphone track, the app offers once to remember it, so you're recognised in recordings that don't have one.

**Managing it:** the **Voices** button (header) lists everyone with how much speech each is based on; rename, merge two entries for the same person, or forget someone (their voiceprint is deleted; transcripts keep the names already written). *Name confident matches automatically* can be switched off there to make everything a suggestion. The thresholds live in `settings.json` (`speaker_auto_threshold`, `speaker_suggest_threshold`, `speaker_margin`, `speaker_min_consistency`). To tune them on your own recordings, `a2t speakers match` prints, for each unnamed speaker, the similarity to everyone remembered and what the app would decide, and changes nothing.

**Privacy.** A voiceprint describes how a real person sounds, so treat it as personal data. It is computed on this Mac, stored in a file only you can read, never uploaded (not to ElevenLabs either) and never shown as numbers anywhere in the app. Depending on where you work, the people you remember may need to know. `a2t speakers forget NAME` or the Voices dialog removes someone.

**What has been tested, and what hasn't.** With the real voice model, real Whisper and real speaker separation, using different macOS voices across *separate* recordings: the same voices in a new recording were named automatically at 96–97%; a similar-sounding stranger scored 0.62 against a remembered voice (below the 0.70 automatic line); complete strangers scored at most 0.40 and were left unnamed; and two look-alikes lumped into one speaker were not named automatically. **Not tested:** real people recorded on different days, microphones and meeting apps. Real voices will usually score lower than the synthetic ones did, so expect more suggestions and fewer automatic names at first. Use `a2t speakers match` on your own recordings and adjust the thresholds if you want it to be more or less eager.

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
- **"Ollama isn't running" / model not installed:** open the Ollama app (or `ollama serve`) and `ollama pull <model>`; or use `--skip-refine` to transcribe without it. `a2t doctor` shows what's missing.
- **First transcription is slow to start:** it is downloading the Whisper model (and ~47 MB of speaker models). Later runs reuse them.
- **Permission prompts come back:** macOS periodically asks you to re-confirm Screen & System Audio Recording. Re-allow it and restart the terminal.
- **ElevenLabs errors** ("rejected the API key", "too many requests"…): check `ELEVENLABS_API_KEY` in your `.env` and your ElevenLabs usage limits. Messages never include the key.
- **A recording shows as "Empty":** the app was killed mid-recording (see *Stopping and restarting*). The `.wav` is still in its folder.
- **Words keep being mis-transcribed:** add them to the [dictionary](#dictionary-teach-it-your-projects-words), and give the meeting a context.
- Ollama on another host: `--ollama-host http://host:11434`.
- Pinned `av<17`: faster-whisper 1.2 crashes with newer PyAV releases.

## Project layout

```
src/audio_to_text/
  swift/sys_audio_recorder.swift   ScreenCaptureKit helper (compiled automatically to ~/.cache/audio-to-text)
  recorder.py    system + microphone recorders      pipeline.py   transcribe / diarize / refine a session
  transcribe.py  faster-whisper wrapper             refine.py     Ollama cleanup + faithfulness checks
  diarize.py     who-spoke-when + word assignment   transcript.py  data model, merge, rendering
  dictionary.py  personal term corrections         elevenlabs.py  optional cloud engine (.env, API client)
  recording.py   start/finish a recording (CLI + web)  web/   FastAPI server, Alpine.js + Tailwind UI
  cli.py         `a2t` commands
tests/           pytest suite (`pytest -q`)
scripts/         build-css.sh (rebuilds the web UI stylesheet)
```

Run the tests with `.venv/bin/python -m pytest -q`. They cover the pipeline, dictionary, speaker assignment, the web API (including its security checks), jobs and recording lifecycle, with the audio hardware and Ollama faked, so they run anywhere.
