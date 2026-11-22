"""`a2t` command line interface."""

from __future__ import annotations

import math
import platform
import shutil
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

from . import helper, pipeline, recorder, refine
from .audio import mix_tracks, peak_level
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
    recorders: list = []
    device = int(mic_device) if mic_device and mic_device.isdigit() else mic_device
    try:
        if system:
            rec = recorder.SystemRecorder(session.dir / "system.wav", session.dir / "system.log")
            rec.start()
            recorders.append(rec)
        if mic:
            rec = recorder.MicRecorder(session.dir / "mic.wav", device=device)
            rec.start()
            recorders.append(rec)
    except (recorder.RecorderError, helper.HelperError) as exc:
        for rec in recorders:
            rec.stop()
        shutil.rmtree(session.dir, ignore_errors=True)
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
    _finalise_session(session, recorders)


def _finalise_session(session: Session, recorders: list) -> None:
    starts = [r.started_at for r in recorders if r.started_at]
    t0 = min(starts) if starts else 0.0
    for rec in recorders:
        wav = rec.wav_path
        if not wav.exists() or wav.stat().st_size < 1000:
            console.print(f"[yellow]Warning:[/yellow] the {rec.name} track recorded nothing.")
            continue
        session.meta["tracks"][rec.name] = {
            "file": wav.name,
            "offset": round((rec.started_at - t0) if rec.started_at else 0.0, 3),
            "peak": round(peak_level(wav), 4),
        }
    tracks = session.tracks
    if not tracks:
        raise _fail("Nothing was recorded.")

    if len(tracks) > 1:
        mix_tracks([(session.track_path(t), tracks[t]["offset"]) for t in tracks], session.dir / "mixed.wav")
    for rec in recorders:
        track = tracks.get(rec.name)
        if track and track["peak"] < pipeline.SILENT:
            hint = ("Was anything playing? Check Screen & System Audio Recording permission (`a2t doctor --capture`)."
                    if rec.name == "system" else "Check the input device and Microphone permission for your terminal.")
            console.print(f"[yellow]Warning:[/yellow] the {rec.name} track is silent. {hint}")
    session.save_meta()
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
                    diarize=True, num_speakers=None) -> None:
    terms = pipeline.read_glossary(glossary)
    with Progress(TextColumn("{task.description}"), BarColumn(), TimeElapsedColumn(), console=console) as progress:
        tasks: dict[str, int] = {}

        def on_progress(label: str, pos: float, total: float) -> None:
            if label not in tasks:
                tasks[label] = progress.add_task(label, total=total)
            progress.update(tasks[label], completed=pos, total=total)

        console.print(f"Loading Whisper model [bold]{model}[/bold] (downloaded on first use)...")
        segments, meta = pipeline.transcribe_session(
            session, model, language, terms, context or None, me, speaker_label, on_progress, device,
            diarize, num_speakers)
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
    device: str = Device, out_dir: Path = OutDir,
):
    """Transcribe a recording with Whisper and identify who said what (raw transcript)."""
    _run_transcribe(_session(target, out_dir), model, language, glossary, context, me, speaker_label, device,
                    diarize, speakers)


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
    think: bool = Think, device: str = Device, out_dir: Path = OutDir,
):
    """Transcribe then clean up — the usual post-meeting command."""
    session = _session(target, out_dir)
    if not skip_refine:  # fail fast, before spending minutes on Whisper
        try:
            refine.check_ollama(ollama_model, ollama_host)
        except refine.RefineError as exc:
            raise _fail(f"{exc}\n(or pass --skip-refine)")
    _run_transcribe(session, model, language, glossary, context, me, speaker_label, device, diarize, speakers)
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
