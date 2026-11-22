"""Session-level steps: transcribe all tracks, merge them, then refine with Ollama."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from . import refine as refine_mod
from .session import Session
from .transcribe import Transcriber, build_prompt
from .transcript import Segment, drop_echo, format_ts, load_json, render_markdown, save_json

TRACK_ORDER = ["system", "mic", "audio"]
SILENT = 0.002  # peak below this (~ -54 dBFS) means nothing was captured

Progress = Callable[[str, float, float], None]


def read_glossary(path: Path | None) -> list[str]:
    """One term per line; blank lines and #comments are ignored."""
    if not path:
        return []
    lines = (ln.strip() for ln in Path(path).expanduser().read_text().splitlines())
    return [ln for ln in lines if ln and not ln.startswith("#")]


def _title(session: Session) -> str:
    name = session.meta.get("name")
    return f"Meeting transcript — {name}" if name else f"Meeting transcript — {session.meta.get('created', '')}"


def transcribe_session(
    session: Session,
    model: str,
    language: str | None = None,
    glossary: list[str] | None = None,
    prompt: str | None = None,
    me: str = "Me",
    remote: str = "Remote",
    on_progress: Progress | None = None,
    device: str = "cpu",
) -> tuple[list[Segment], dict]:
    names = [t for t in TRACK_ORDER if t in session.tracks]
    active = [t for t in names if session.tracks[t].get("peak", 1.0) >= SILENT]
    skipped = [t for t in names if t not in active]
    if not active:
        raise RuntimeError("Every recorded track is silent — nothing to transcribe.")

    labels = {"mic": me, "system": remote} if len(active) > 1 else {}
    transcriber = Transcriber(model, device)
    whisper_prompt = build_prompt(glossary or [], prompt)

    segments: list[Segment] = []
    info: dict = {}
    for track in active:
        def progress(pos: float, total: float, _t: str = track) -> None:
            if on_progress:
                on_progress(_t, pos, total)

        track_segments, track_info = transcriber.transcribe(
            session.track_path(track), language=language, prompt=whisper_prompt, on_progress=progress)
        offset = session.tracks[track].get("offset", 0.0)
        for seg in track_segments:
            seg.start += offset
            seg.end += offset
            seg.speaker = labels.get(track)
        segments += track_segments
        info.setdefault("language", track_info["language"])
        info["duration"] = max(info.get("duration", 0), track_info["duration"] + offset)
        if not language and track_info["language_probability"] >= 0.7:
            language = track_info["language"]  # reuse for the next track: short tracks detect poorly

    echo_dropped = 0
    if "mic" in active and "system" in active:
        segments, echo_dropped = drop_echo(segments, echo_speaker=me)
    segments.sort(key=lambda s: (s.start, s.end))

    meta = {
        "title": _title(session),
        "created": session.meta.get("created"),
        "tracks": active,
        "skipped_silent_tracks": skipped,
        "whisper_model": model,
        "echo_segments_dropped": echo_dropped,
        **info,
    }
    save_json(session.raw_json, segments, meta)
    session.raw_md.write_text(render_markdown(segments, meta["title"], _info_lines(meta)))
    return segments, meta


def refine_session(
    session: Session,
    ollama_model: str,
    host: str | None,
    context: str = "",
    glossary: list[str] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    think: bool | None = True,
) -> tuple[list[Segment], dict]:
    if not session.raw_json.exists():
        raise FileNotFoundError(f"No raw transcript in {session.dir}. Run `a2t transcribe` first.")
    refine_mod.check_ollama(ollama_model, host)

    segments, meta = load_json(session.raw_json)
    chat = refine_mod.make_chat(ollama_model, host, think=think)
    refined = refine_mod.refine_segments(segments, chat, context=context, glossary=glossary, on_progress=on_progress)

    meta = {**meta, "ollama_model": ollama_model, "context": context or None,
            "segments_refined": sum(s.status == "refined" for s in refined),
            "segments_kept_raw": sum(s.status == "fallback" for s in refined)}
    save_json(session.final_json, refined, meta)
    session.final_md.write_text(render_markdown(refined, meta["title"], _info_lines(meta)))
    return refined, meta


def _info_lines(meta: dict) -> list[str]:
    lines = []
    if meta.get("created"):
        lines.append(f"Recorded: {meta['created']}")
    if meta.get("duration"):
        lines.append(f"Duration: {format_ts(meta['duration'])}")
    if meta.get("language"):
        lines.append(f"Language: {meta['language']}")
    lines.append(f"Tracks: {', '.join(meta.get('tracks', []))}")
    lines.append(f"Transcribed with Whisper `{meta.get('whisper_model')}`")
    if meta.get("ollama_model"):
        lines.append(
            f"Cleaned with Ollama `{meta['ollama_model']}` "
            f"({meta['segments_refined']} segments edited/verified, "
            f"{meta['segments_kept_raw']} kept as raw Whisper text)"
        )
    if meta.get("context"):
        lines.append(f"Context: {meta['context']}")
    return lines
