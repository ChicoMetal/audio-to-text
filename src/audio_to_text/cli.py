"""`a2t` command line interface."""

from __future__ import annotations

import math
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.live import Live
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

from . import dictionary as dictionary_mod
from . import elevenlabs as eleven_mod
from . import settings as settings_mod
from . import voices as voices_mod
from . import helper, pipeline, recorder, recording, refine
from .session import Session, list_sessions, recordings_root, resolve_target
from .transcribe import DEFAULT_WHISPER_MODEL
from .transcript import format_ts

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
console = Console()

# ---- shared options ---------------------------------------------------------------------------
OutDir = typer.Option(None, "--out-dir", help="Folder holding sessions. Default: ./recordings or $A2T_RECORDINGS_DIR.")
Target = typer.Argument(None, help="Session folder, audio file, or 'latest' (default).")
WhisperModel = typer.Option(DEFAULT_WHISPER_MODEL, "--model", "-m", envvar="A2T_WHISPER_MODEL",
                            help="Whisper model: tiny, base, small, medium, large-v3, large-v3-turbo...")
Device = typer.Option("cpu", "--device", envvar="A2T_DEVICE",
                      help="cpu (default, proven) or mps (experimental Apple GPU backend).")
Diarize = typer.Option(True, "--diarize/--no-diarize", help="Tell speakers apart (Speaker 1, Speaker 2...).")
Speakers = typer.Option(None, "--speakers", "-s", min=1,
                        help="Number of speakers other than you, if known. Much more accurate than auto-detecting.")
SpeakerLabel = typer.Option("Speaker", "--speaker-label", help='Name prefix for detected speakers ("Speaker 1"...).')
Engine = typer.Option("whisper", "--engine",
                      help="whisper (default): runs on this Mac. elevenlabs: UPLOADS the audio to the ElevenLabs API "
                           "(billed to your account; needs ELEVENLABS_API_KEY in .env).")
Language = typer.Option(None, "--language", "-l", help="Spoken language code (en, es...). Default: auto-detect.")
Glossary = typer.Option(None, "--glossary", "-g", exists=True, dir_okay=False,
                        help="Text file, one term per line (names, acronyms, product names).")
OllamaModel = typer.Option(refine.DEFAULT_OLLAMA_MODEL, "--ollama-model", "-o", envvar="A2T_OLLAMA_MODEL",
                           help="Local Ollama model used to clean the transcript.")
Think = typer.Option(False, "--think/--no-think", envvar="A2T_THINK",
                     help="Let reasoning models (qwen3...) think first: ~20x slower and more likely to paraphrase.")
OllamaHost = typer.Option(None, "--ollama-host", envvar="A2T_OLLAMA_HOST", help="Ollama URL if not the default.")
Context = typer.Option("", "--context", "-c",
                       help='One or two sentences about the meeting, e.g. "Weekly sync of the loyalty platform team".')


def _fail(message: str) -> typer.Exit:
    console.print(f"[red]Error:[/red] {message}")
    return typer.Exit(1)


def _bar(level: float, width: int = 24) -> str:
    db = 20 * math.log10(max(level, 1e-5))  # -100 dB .. 0 dB
    filled = round(width * min(max((db + 60) / 60, 0), 1))
    return "█" * filled + "░" * (width - filled)


# ---- record -----------------------------------------------------------------------------------
@app.command()
def record(
    mic: bool = typer.Option(False, "--mic/--no-mic", help="Also record the microphone (as a separate track)."),
    system: bool = typer.Option(True, "--system/--no-system", help="Record system audio (what you hear)."),
    mic_device: str = typer.Option(None, "--mic-device", help="Input device index or name (see `a2t devices`)."),
    name: str = typer.Option(None, "--name", "-n", help="Label for the session folder."),
    duration: float = typer.Option(None, "--duration", "-d", help="Stop automatically after N seconds."),
    out_dir: Path = OutDir,
):
    """Record system audio and/or the microphone. Press Ctrl+C to stop."""
    if not (system or mic):
        raise _fail("Nothing to record: enable --system and/or --mic.")

    session = Session.create(recordings_root(out_dir), name)
    device = int(mic_device) if mic_device and mic_device.isdigit() else mic_device
    try:
        recorders = recording.start_recorders(session, system, mic, device)
    except (recorder.RecorderError, helper.HelperError) as exc:
        raise _fail(str(exc))

    console.print(f"Recording to [bold]{session.dir}[/bold] — press [bold]Ctrl+C[/bold] to stop.")
    began = time.monotonic()

    def view() -> Text:
        text = Text(f"● REC {format_ts(time.monotonic() - began)}\n", style="bold red")
        for rec in recorders:
            text.append(f"{rec.name:>7} {_bar(rec.take_level())}\n")
        return text

    try:
        with Live(view(), console=console, refresh_per_second=8) as live:
            while duration is None or time.monotonic() - began < duration:
                time.sleep(0.12)
                live.update(view())
    except KeyboardInterrupt:
        pass

    console.print("Stopping...")
    for rec in recorders:
        rec.stop()
    try:
        warnings = recording.finalize_session(session, recorders)
    except recorder.RecorderError as exc:
        raise _fail(str(exc))
    for warning in warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")
    console.print(f"[green]Saved.[/green] Next: [bold]a2t process {session.dir}[/bold]")


# ---- devices / list ---------------------------------------------------------------------------
@app.command()
def devices():
    """List microphone input devices."""
    table = Table("index", "name", "channels", "rate", "default")
    for d in recorder.list_input_devices():
        table.add_row(str(d["index"]), d["name"], str(d["channels"]), str(d["rate"]), "✓" if d["default"] else "")
    console.print(table)


@app.command("list")
def list_cmd(out_dir: Path = OutDir):
    """List recorded sessions, newest first."""
    table = Table("session", "tracks", "raw", "cleaned")
    for s in list_sessions(recordings_root(out_dir)):
        table.add_row(s.dir.name, ", ".join(s.tracks), "✓" if s.raw_json.exists() else "",
                      "✓" if s.final_json.exists() else "")
    console.print(table)


# ---- transcribe / refine / process ------------------------------------------------------------
def _run_transcribe(session, model, language, glossary, context, me, speaker_label, device="cpu",
                    diarize=True, num_speakers=None, engine="whisper") -> None:
    if engine not in pipeline.ENGINES:
        raise _fail(f"Unknown engine '{engine}'. Use one of: {', '.join(pipeline.ENGINES)}.")
    terms = pipeline.read_glossary(glossary)
    with Progress(TextColumn("{task.description}"), BarColumn(), TimeElapsedColumn(), console=console) as progress:
        tasks: dict[str, int] = {}

        def on_progress(label: str, pos: float, total: float) -> None:
            if label not in tasks:
                tasks[label] = progress.add_task(label, total=total)
            progress.update(tasks[label], completed=pos, total=total)

        if engine == "elevenlabs":
            cfg = eleven_mod.load_config()
            console.print(f"[yellow]Uploading this recording's audio to ElevenLabs[/yellow] (model {' → '.join(cfg.models)}); "
                          "it is billed to your ElevenLabs account. Whisper is not used.")
            for warning in cfg.warnings:
                console.print(f"[yellow]Note:[/yellow] {warning}")
        else:
            console.print(f"Loading Whisper model [bold]{model}[/bold] (downloaded on first use)...")
        try:
            segments, meta = pipeline.transcribe_session(
                session, model, language, terms, context or None, me, speaker_label, on_progress, device,
                diarize, num_speakers, engine=engine)
        except eleven_mod.ElevenLabsError as exc:
            raise _fail(str(exc))
    for t in meta["skipped_silent_tracks"]:
        console.print(f"[yellow]Skipped silent track:[/yellow] {t}")
    if meta["echo_segments_dropped"]:
        console.print(f"Dropped {meta['echo_segments_dropped']} mic segments that were speaker echo "
                      "(use headphones to avoid this).")
    if meta.get("diarization_error"):
        console.print(f"[yellow]Speaker identification failed, continuing without it:[/yellow] "
                      f"{meta['diarization_error']}")
    console.print(f"[green]Raw transcript:[/green] {session.raw_md}  ({len(segments)} segments, "
                  f"language {meta.get('language')})")
    if meta.get("dictionary_replacements"):
        console.print(f"Dictionary: {meta['dictionary_replacements']} term replacement(s) applied.")
    if meta.get("engine") == "elevenlabs":
        used, asked = meta.get("elevenlabs_model"), meta.get("elevenlabs_model_requested")
        if asked and used and asked != used:
            console.print(f"[yellow]Note:[/yellow] {asked} is not available to your account, so {used} was used.")
        console.print(f"[bold]{eleven_mod.describe_usage(meta.get('elevenlabs_usage'))}[/bold]")
    for name, m in (meta.get("speaker_matches") or {}).items():
        if m.get("status") == "auto":
            console.print(f"[green]Recognised[/green] {name} from the voice registry ({m['score']:.0%}).")
        elif m.get("status") == "suggested":
            console.print(f"[yellow]{name} sounds like {m['name']}[/yellow] ({m['score']:.0%}): confirm with "
                          f"[bold]a2t speakers accept \"{name}\"[/bold]")
    if meta.get("voice_recognition_error"):
        console.print(f"[yellow]Voice recognition was skipped:[/yellow] {meta['voice_recognition_error']}")
    times = pipeline.talk_time(segments)
    if times:
        total = sum(times.values()) or 1
        console.print("Speakers: " + ", ".join(f"[bold]{n}[/bold] {t / total:.0%}" for n, t in times.items()))
        if any(n.startswith("Speaker ") for n in times):
            console.print('Name them with: [bold]a2t rename "Speaker 1=Maria" "Speaker 2=Juan"[/bold]')


def _run_refine(session, ollama_model, host, context, glossary, think=False) -> None:
    terms = pipeline.read_glossary(glossary)
    with Progress(TextColumn("Cleaning with " + ollama_model), BarColumn(), TextColumn("{task.completed}/{task.total}"),
                  TimeElapsedColumn(), console=console) as progress:
        task = progress.add_task("", total=1)

        def on_progress(done: int, total: int) -> None:
            progress.update(task, completed=done, total=total)

        _, meta = pipeline.refine_session(session, ollama_model, host, context, terms, on_progress, think)
    console.print(f"[green]Clean transcript:[/green] {session.final_md}")
    if meta["segments_kept_raw"]:
        console.print(f"{meta['segments_kept_raw']} of {meta['segments_refined'] + meta['segments_kept_raw']} segments "
                      "kept as raw Whisper text because the model's edit was rejected as unfaithful.")


def _session(target: str | None, out_dir: Path | None) -> Session:
    try:
        return resolve_target(target, recordings_root(out_dir))
    except FileNotFoundError as exc:
        raise _fail(str(exc))


@app.command()
def transcribe(
    target: str = Target, model: str = WhisperModel, language: str = Language, glossary: Path = Glossary,
    context: str = Context, me: str = typer.Option("Me", help="Speaker label for the microphone track."),
    speaker_label: str = SpeakerLabel, diarize: bool = Diarize, speakers: int = Speakers,
    device: str = Device, engine: str = Engine, out_dir: Path = OutDir,
):
    """Transcribe a recording and identify who said what (raw transcript)."""
    _run_transcribe(_session(target, out_dir), model, language, glossary, context, me, speaker_label, device,
                    diarize, speakers, engine)


@app.command("refine")
def refine_cmd(
    target: str = Target, ollama_model: str = OllamaModel, ollama_host: str = OllamaHost,
    context: str = Context, glossary: Path = Glossary, think: bool = Think, out_dir: Path = OutDir,
):
    """Clean the raw transcript with a local Ollama model (fixes terms, punctuation, filler words)."""
    try:
        _run_refine(_session(target, out_dir), ollama_model, ollama_host, context, glossary, think)
    except (refine.RefineError, FileNotFoundError) as exc:
        raise _fail(str(exc))



@app.command()
def process(
    target: str = Target, model: str = WhisperModel, language: str = Language, glossary: Path = Glossary,
    context: str = Context, ollama_model: str = OllamaModel, ollama_host: str = OllamaHost,
    me: str = typer.Option("Me", help="Speaker label for the microphone track."),
    speaker_label: str = SpeakerLabel, diarize: bool = Diarize, speakers: int = Speakers,
    skip_refine: bool = typer.Option(False, "--skip-refine", help="Only run Whisper, skip the Ollama cleanup."),
    think: bool = Think, device: str = Device, engine: str = Engine, out_dir: Path = OutDir,
):
    """Transcribe then clean up — the usual post-meeting command."""
    session = _session(target, out_dir)
    if not skip_refine:  # fail fast, before spending minutes on Whisper
        try:
            refine.check_ollama(ollama_model, ollama_host)
        except refine.RefineError as exc:
            raise _fail(f"{exc}\n(or pass --skip-refine)")
    _run_transcribe(session, model, language, glossary, context, me, speaker_label, device, diarize, speakers, engine)
    if not skip_refine:
        _run_refine(session, ollama_model, ollama_host, context, glossary, think)


# ---- rename speakers --------------------------------------------------------------------------
@app.command()
def rename(
    names: list[str] = typer.Argument(..., help='Pairs like "Speaker 1=Maria" "Speaker 2=Juan".'),
    session: str = typer.Option(None, "--session", help="Session folder (default: latest)."),
    out_dir: Path = OutDir,
):
    """Give detected speakers real names in an existing transcript (no re-processing needed)."""
    mapping = {}
    for item in names:
        old, sep, new = item.partition("=")
        if not sep or not old.strip() or not new.strip():
            raise _fail(f'"{item}" is not of the form "Speaker 1=Maria".')
        mapping[old.strip()] = new.strip()
    target = _session(session, out_dir)
    try:
        files = pipeline.rename_speakers(target, mapping)
    except FileNotFoundError as exc:
        raise _fail(str(exc))
    console.print(f"[green]Renamed[/green] {', '.join(f'{a} → {b}' for a, b in mapping.items())} in {', '.join(files)}")


# ---- personal dictionary ----------------------------------------------------------------------
dictionary_app = typer.Typer(no_args_is_help=True, help="Your personal dictionary: fix terms the transcript gets wrong (calc → KalC).")
app.add_typer(dictionary_app, name="dictionary")


def _dict_text() -> str:
    try:
        return dictionary_mod.default_path().read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


@dictionary_app.command("add")
def dictionary_add(
    heard: str = typer.Argument(..., help='What it mishears, e.g. "calc". Several variants: "calc, kalk".'),
    correct: str = typer.Argument(..., help='How it should be written, e.g. "KalC".'),
    apply_now: bool = typer.Option(False, "--apply", help="Also fix existing transcripts of the latest recording."),
    out_dir: Path = OutDir,
):
    """Add `heard: correct` to the dictionary (updates the entry if it already exists)."""
    try:
        text = dictionary_mod.add_entry(_dict_text(), [h for h in heard.split(",")], correct)
    except ValueError as exc:
        raise _fail(str(exc))
    if dictionary_mod.Dictionary.parse(text).errors:
        raise _fail("That entry can't be saved (a term is empty or longer than 80 characters).")
    path = dictionary_mod.save(text)
    console.print(f"[green]Saved[/green] “{heard}” → “{correct}” in {path}")
    if apply_now:
        _dictionary_apply([_session(None, out_dir)])


@dictionary_app.command("remove")
def dictionary_remove(heard: str = typer.Argument(..., help="The misheard word to stop replacing.")):
    """Remove a misheard word from the dictionary."""
    text, changed = dictionary_mod.remove_entry(_dict_text(), heard)
    if not changed:
        raise _fail(f"“{heard}” is not in the dictionary.")
    dictionary_mod.save(text)
    console.print(f"[green]Removed[/green] “{heard}”. Transcripts already corrected are not changed back.")


@dictionary_app.command("list")
def dictionary_list():
    """Show the dictionary."""
    parsed = dictionary_mod.Dictionary.load()
    console.print(f"[dim]{dictionary_mod.default_path()}[/dim]")
    if not parsed:
        console.print('Empty. Add something with: [bold]a2t dictionary add calc KalC[/bold]')
        return
    table = Table("when it hears", "write")
    for e in parsed.entries:
        table.add_row(", ".join(e.heard), e.correct)
    for t in parsed.terms:
        table.add_row("[dim](remembered spelling)[/dim]", t)
    console.print(table)
    for issue in parsed.issues:
        console.print(f"[{'red' if issue.error else 'yellow'}]line {issue.line}:[/] {issue.message}")


@dictionary_app.command("path")
def dictionary_path_cmd():
    """Print where the dictionary file lives (edit it with any text editor)."""
    console.print(str(dictionary_mod.default_path()), soft_wrap=True)


@dictionary_app.command("test")
def dictionary_test(text: str = typer.Argument(..., help="A sentence to try the dictionary on.")):
    """Show what the dictionary would do to a sentence."""
    result, hits = dictionary_mod.Dictionary.load().apply(text)
    console.print(result)
    console.print(dictionary_mod.describe_hits(hits) if hits else "[dim]No changes.[/dim]")


def _dictionary_apply(sessions: list) -> None:
    parsed = dictionary_mod.Dictionary.load()
    total = 0
    for session in sessions:
        hits = pipeline.apply_dictionary_to_session(session, parsed)
        if hits:
            total += sum(hits.values())
            console.print(f"{session.dir.name}: {dictionary_mod.describe_hits(hits)}")
    console.print(f"[green]Done.[/green] {total} replacement(s) in {len(sessions)} recording(s) checked.")


@dictionary_app.command("apply")
def dictionary_apply(
    target: str = Target,
    all_sessions: bool = typer.Option(False, "--all", help="Apply to every recording."),
    out_dir: Path = OutDir,
):
    """Apply the dictionary to existing transcripts (no re-transcribing needed)."""
    sessions = list_sessions(recordings_root(out_dir)) if all_sessions else [_session(target, out_dir)]
    _dictionary_apply(sessions)


# ---- known voices ------------------------------------------------------------------------------------
speakers_app = typer.Typer(no_args_is_help=True, help="Known voices: name someone once and they are recognised in later recordings.")
app.add_typer(speakers_app, name="speakers")


def _voice_fail(exc: Exception) -> typer.Exit:
    return _fail(str(exc))


@speakers_app.command("list")
def speakers_list():
    """Show the people whose voices are remembered."""
    people = voices_mod.Registry.load().people
    console.print(f"[dim]{voices_mod.registry_path()}[/dim]")
    if not people:
        console.print('Nobody yet. Name a speaker, then: [bold]a2t speakers remember "Maria"[/bold]')
        return
    table = Table("name", "recordings", "speech", "last updated")
    for p in sorted(people, key=lambda p: p.name.casefold()):
        table.add_row(p.name, str(len(p.exemplars)), f"{round(p.seconds)} s", p.updated.replace("T", " "))
    console.print(table)


@speakers_app.command("remember")
def speakers_remember(
    speaker: str = typer.Argument(..., help='A speaker in the recording: a name you gave ("Maria") or "Speaker 2".'),
    as_name: str = typer.Option(None, "--as", help='Name to remember them as (needed for "Speaker 2").'),
    session: str = typer.Option(None, "--session", help="Session folder (default: latest)."),
    out_dir: Path = OutDir,
):
    """Remember how a speaker sounds in a recording, so later recordings can name them automatically."""
    try:
        person = pipeline.remember_voice(_session(session, out_dir), speaker, name=as_name)
    except (voices_mod.VoiceError, FileNotFoundError) as exc:
        raise _voice_fail(exc)
    console.print(f"[green]Remembered[/green] {person.name} ({len(person.exemplars)} recording(s), {round(person.seconds)} s of speech).")


@speakers_app.command("accept")
def speakers_accept(
    speaker: str = typer.Argument(..., help='The unnamed speaker with a suggestion, e.g. "Speaker 2".'),
    session: str = typer.Option(None, "--session", help="Session folder (default: latest)."),
    out_dir: Path = OutDir,
):
    """Confirm a suggestion ("Speaker 2 sounds like Maria"): names them and teaches the registry."""
    try:
        person = pipeline.accept_voice_suggestion(_session(session, out_dir), speaker)
    except (voices_mod.VoiceError, FileNotFoundError) as exc:
        raise _voice_fail(exc)
    console.print(f"[green]{speaker} is now {person.name}.[/green]")


@speakers_app.command("forget")
def speakers_forget(name: str = typer.Argument(..., help="Name of the person to remove from the registry.")):
    """Delete someone's voiceprint from the registry. Transcripts keep the names already written in them."""
    try:
        with voices_mod.edit() as registry:
            person = registry.find(name)
            if not person:
                raise voices_mod.VoiceError(f"“{name}” is not in the registry.")
            registry.forget(person.id)
    except voices_mod.VoiceError as exc:
        raise _voice_fail(exc)
    console.print(f"[green]Forgot[/green] {name}.")


@speakers_app.command("rename")
def speakers_rename(old: str = typer.Argument(...), new: str = typer.Argument(...)):
    """Change a remembered person's name."""
    try:
        with voices_mod.edit() as registry:
            person = registry.find(old)
            if not person:
                raise voices_mod.VoiceError(f"“{old}” is not in the registry.")
            registry.rename(person.id, new)
    except voices_mod.VoiceError as exc:
        raise _voice_fail(exc)
    console.print(f"[green]Renamed[/green] {old} → {new}.")


@speakers_app.command("match")
def speakers_match(
    session: str = typer.Option(None, "--session", help="Session folder (default: latest)."),
    apply: bool = typer.Option(False, "--apply", help="Also name/suggest speakers using the current thresholds."),
    out_dir: Path = OutDir,
):
    """Show how much each unnamed speaker sounds like each remembered person (to check or tune the thresholds)."""
    target = _session(session, out_dir)
    settings = settings_mod.load()
    try:
        scores = pipeline.voice_scores(target, settings=settings)
    except (voices_mod.VoiceError, FileNotFoundError) as exc:
        raise _voice_fail(exc)
    if not voices_mod.Registry.load().people:
        raise _fail("The registry is empty. Remember someone first: a2t speakers remember ...")
    if not scores:
        console.print("No unnamed speakers with enough clear speech in this recording.")
    for label, info in scores.items():
        table = Table(f"{label} sounds like", "similarity", "steady speech", "verdict")
        match = info["match"]
        for i, (name, score) in enumerate(info["ranked"][:5]):
            if match and i == 0:
                verdict = "[green]named automatically[/green]" if match.status == "auto" else "[yellow]suggested[/yellow]"
                if match.status == "suggested" and info["consistency"] is not None and info["consistency"] < settings.speaker_min_consistency \
                        and score >= settings.speaker_auto_threshold:
                    verdict += " [dim](turns differ: may be two people)[/dim]"
            else:
                verdict = "[dim]no[/dim]"
            steady = f"{info['consistency']:.0%}" if i == 0 and info["consistency"] is not None else ""
            table.add_row(name, f"{score:.2f}", steady, verdict)
        console.print(table)
    console.print(f"[dim]auto ≥ {settings.speaker_auto_threshold:.2f}, ahead by ≥ {settings.speaker_margin:.2f}, ≥ "
                  f"{settings.speaker_min_consistency:.0%} of speech steady; suggest ≥ {settings.speaker_suggest_threshold:.2f} "
                  f"(change in {settings_mod.settings_path()})[/dim]")
    if apply:
        matches = pipeline.recognize_session(target)
        for label, m in matches.items():
            console.print(f"{label}: {m.status} → {m.name} ({m.score:.0%})")


# ---- web interface ----------------------------------------------------------------------------
@app.command()
def web(
    port: int = typer.Option(8765, "--port", help="Port to listen on (127.0.0.1 only)."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the browser automatically."),
    out_dir: Path = OutDir,
):
    """Start the web interface: record, process and read transcripts in your browser."""
    import socket
    import threading
    import webbrowser

    import uvicorn

    from .web.server import create_app

    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise _fail(f"Port {port} is already in use (is `a2t web` already running?). Try --port {port + 1}.")

    root = recordings_root(out_dir)
    url = f"http://127.0.0.1:{port}"
    console.print(f"a2t web interface: [bold]{url}[/bold]   (recordings in {root}; Ctrl+C to quit)")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(root), host="127.0.0.1", port=port, log_level="warning")


# ---- doctor -----------------------------------------------------------------------------------
@app.command()
def doctor(
    capture: bool = typer.Option(False, "--capture", help="Play a sound and verify system audio is captured."),
    ollama_model: str = OllamaModel, ollama_host: str = OllamaHost,
):
    """Check that everything needed for recording, transcribing and cleaning is in place."""
    ok = lambda msg: console.print(f"[green]✓[/green] {msg}")  # noqa: E731
    bad = lambda msg: console.print(f"[red]✗[/red] {msg}")  # noqa: E731

    mac = platform.mac_ver()[0]
    ok(f"macOS {mac}") if mac else bad("not running on macOS — system audio capture will not work")

    try:
        helper.ensure_built()
        ok(f"system-audio helper built ({helper.BINARY})")
    except helper.HelperError as exc:
        bad(str(exc))

    inputs = recorder.list_input_devices()
    ok(f"{len(inputs)} microphone input device(s); see `a2t devices`") if inputs else bad("no microphone found")

    try:
        refine.check_ollama(ollama_model, ollama_host)
        ok(f"Ollama is running and has '{ollama_model}'")
    except refine.RefineError as exc:
        bad(str(exc))

    eleven = eleven_mod.load_config()
    if eleven.configured:
        ok(f"ElevenLabs is configured (model {' → '.join(eleven.models)}, {len(eleven.voices)} voice(s)) — optional, used only with "
           "`--engine elevenlabs` or the toggle in the web UI")
    else:
        console.print(f"[dim]–[/dim] ElevenLabs is not configured (optional). Add ELEVENLABS_API_KEY to "
                      f"{eleven.env_file or eleven_mod.suggested_env_path()} to enable it.")
    for warning in eleven.warnings:
        console.print(f"[yellow]![/yellow] {warning}")
    if eleven.configured:
        on = settings_mod.load().elevenlabs_enabled
        console.print(f"[dim]–[/dim] Web app ElevenLabs switch: [bold]{'ON — recordings processed in the web app are uploaded' if on else 'off'}[/bold]")

    if capture:
        console.print("Testing system audio capture (you should hear a short sound)...")
        with tempfile.TemporaryDirectory() as tmp:
            rec = recorder.SystemRecorder(Path(tmp) / "t.wav", Path(tmp) / "t.log")
            try:
                rec.start()
                subprocess.run(["afplay", "/System/Library/Sounds/Glass.aiff"], check=False)
                time.sleep(1)
                rec.stop()
                if rec.peak >= pipeline.SILENT:
                    ok(f"system audio captured (peak {rec.peak:.2f})")
                else:
                    bad("capture ran but heard silence — is the output muted? Is the permission granted?")
            except (recorder.RecorderError, helper.HelperError) as exc:
                bad(str(exc))
                rec.stop()


if __name__ == "__main__":
    app()
