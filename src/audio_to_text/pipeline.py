"""Session-level steps: transcribe all tracks, merge them, then refine with Ollama."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable

from . import diarize as diarize_mod
from . import elevenlabs as eleven_mod
from . import refine as refine_mod
from . import settings as settings_mod
from . import voices as voices_mod
from .audio import SILENT, duration as audio_duration
from .dictionary import Dictionary
from .session import Session
from .transcribe import Transcriber, build_prompt
from .transcript import Segment, drop_echo, format_ts, load_json, render_markdown, save_json

TRACK_ORDER = ["system", "mic", "audio"]
ENGINES = ("whisper", "elevenlabs")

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
    speaker_label: str = "Speaker",
    on_progress: Progress | None = None,
    device: str = "cpu",
    diarize: bool = True,
    num_speakers: int | None = None,
    dictionary: Dictionary | None = None,
    engine: str = "whisper",
    eleven_config: "eleven_mod.Config | None" = None,
    eleven_client=None,
    voice_registry: "voices_mod.Registry | None" = None,
    voice_settings: "settings_mod.Settings | None" = None,
    embedder=None,
) -> tuple[list[Segment], dict]:
    """Transcribe every track of a session.

    `engine="whisper"` (default) runs entirely on this Mac. `engine="elevenlabs"` uploads the audio to
    the ElevenLabs API (see elevenlabs.py) and uses its speaker labels instead of the local diarization.
    """
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine '{engine}'. Use one of: {', '.join(ENGINES)}.")
    eleven = (eleven_config or eleven_mod.load_config()) if engine == "elevenlabs" else None
    if eleven and not eleven.configured:
        raise eleven_mod.ElevenLabsError("ElevenLabs is not configured: add ELEVENLABS_API_KEY to your .env file.")
    dictionary = dictionary if dictionary is not None else Dictionary.load()
    terms = list(dict.fromkeys([*dictionary.glossary(), *(glossary or [])]))  # dictionary terms first
    names = [t for t in TRACK_ORDER if t in session.tracks]
    active = [t for t in names if session.tracks[t].get("peak", 1.0) >= SILENT]
    skipped = [t for t in names if t not in active]
    if not active:
        raise RuntimeError("Every recorded track is silent — nothing to transcribe.")

    # The mic track is "you" whenever there is also a system track; every other track is diarized.
    mic_is_me = "mic" in active and "system" in active
    fallback_labels = {"mic": me, "system": "Remote"} if len(active) > 1 else {}
    transcriber = Transcriber(model, device) if engine == "whisper" else None
    whisper_prompt = build_prompt(terms, prompt)
    dictionary_hits: Counter = Counter()
    label_track: dict[str, str] = {}                   # speaker label → the track it was heard on (for voice recognition)
    eleven_usage: dict[str, dict] = {}                 # per track: what ElevenLabs charged
    eleven_speakers: dict[str, dict[str, str]] = {}   # per track: ElevenLabs speaker id → label (helps fill in .env voices)

    segments: list[Segment] = []
    info: dict = {}
    diarization_error = None
    for track in active:
        def progress(pos: float, total: float, _t: str = track) -> None:
            if on_progress:
                on_progress(f"Transcribing {_t}", pos, total)

        labelled = False
        if eleven:
            track_is_me = track == "mic" and mic_is_me
            track_segments, track_info, ids, track_usage = _transcribe_elevenlabs(
                eleven, session.track_path(track), track, language=language, diarize=diarize and not track_is_me,
                num_speakers=num_speakers, terms=terms, fixed_speaker=me if track_is_me else None,
                speaker_label=speaker_label, on_progress=on_progress, client=eleven_client)
            labelled = track_is_me or (diarize and bool(ids))
            eleven_usage[track] = track_usage
            if ids:
                eleven_speakers[track] = ids
        else:
            track_segments, track_info = transcriber.transcribe(
                session.track_path(track), language=language, prompt=whisper_prompt, on_progress=progress)

        if not eleven and diarize and not (track == "mic" and mic_is_me):
            try:
                def dprogress(done: float, total: float, _t: str = track) -> None:
                    if on_progress:
                        on_progress(f"Identifying speakers ({_t})", done, total)

                turns = diarize_mod.diarize(session.track_path(track), num_speakers, dprogress)
                track_segments = diarize_mod.assign_speakers(track_segments, turns, prefix=speaker_label)
                labelled = True
            except Exception as exc:  # e.g. models cannot be downloaded offline: keep the transcript anyway
                diarization_error = f"{type(exc).__name__}: {exc}"
        if not labelled:
            for seg in track_segments:
                seg.speaker = me if track == "mic" and mic_is_me else fallback_labels.get(track)

        dictionary_hits.update(dictionary.apply_segments(track_segments))  # "calc" → "KalC", etc.
        for seg in track_segments:
            if seg.speaker:
                label_track.setdefault(seg.speaker, track)

        offset = session.tracks[track].get("offset", 0.0)
        for seg in track_segments:
            seg.start += offset
            seg.end += offset
        segments += track_segments
        info.setdefault("language", track_info["language"])
        info["duration"] = max(info.get("duration", 0), track_info["duration"] + offset)
        if not language and (track_info["language_probability"] or 0) >= 0.7 and track_info["language"]:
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
        "engine": engine,
        "whisper_model": model if engine == "whisper" else None,
        "elevenlabs_model": next(iter(eleven_usage.values()))["model"] if eleven_usage else None,   # the one actually used
        "elevenlabs_model_requested": eleven.model if eleven else None,
        "elevenlabs_usage": eleven_mod.summarize_usage(eleven, eleven_usage) if eleven and eleven_usage else None,
        "elevenlabs_speakers": eleven_speakers or None,
        "echo_segments_dropped": echo_dropped,
        "speakers": _speaker_names(segments),
        "dictionary_replacements": sum(dictionary_hits.values()),
        "diarization_error": diarization_error,
        **info,
    }
    meta.update({"speaker_tracks": label_track, "speaker_prefix": speaker_label, "me_label": me})
    if diarize:
        _recognize_known_voices(session, segments, meta, active, voice_registry, voice_settings, embedder)
    meta["speakers"] = _speaker_names(segments)
    save_json(session.raw_json, segments, meta)
    session.raw_md.write_text(render_markdown(segments, meta["title"], _info_lines(meta)))
    return segments, meta


def _recognize_known_voices(session: Session, segments: list[Segment], meta: dict, tracks: list[str],
                            registry=None, settings=None, embedder=None) -> None:
    """Name speakers whose voice is in the registry (see voices.py). Never fails the transcription."""
    try:
        registry = registry if registry is not None else voices_mod.Registry.load()
        if not registry.people:                                       # nothing to compare with: skip the model entirely
            return
        matches = voices_mod.recognize(
            segments, meta, tracks, voices_mod.TrackAudio(session), registry,
            settings or settings_mod.load(), embedder or voices_mod.DEFAULT_EMBEDDER)
        voices_mod.apply_matches(segments, meta, matches)
    except Exception as exc:                                         # e.g. model unavailable offline
        meta["voice_recognition_error"] = f"{type(exc).__name__}: {exc}"


def _transcribe_elevenlabs(
    config: "eleven_mod.Config", path: Path, track: str, *, language: str | None, diarize: bool,
    num_speakers: int | None, terms: list[str], fixed_speaker: str | None, speaker_label: str,
    on_progress: Progress | None, client=None,
) -> tuple[list[Segment], dict, dict[str, str], dict]:
    """One track through the ElevenLabs API → (segments, info like Whisper's, {speaker id → label}, what it cost)."""
    label = f"Transcribing {track} with ElevenLabs"
    seconds = audio_duration(path)

    def waiting(elapsed: float, estimate: float) -> None:
        if on_progress:
            on_progress(label, min(elapsed / estimate, 0.95), 1.0)   # an estimate: the API reports no progress

    if on_progress:
        on_progress(label, 0.0, 1.0)
    result = eleven_mod.transcribe_file(
        config, path, language=language, diarize=diarize, num_speakers=num_speakers, keyterms=terms,
        duration_hint=seconds, on_wait=waiting, client=client)
    if on_progress:
        on_progress(label, 1.0, 1.0)
    segments, ids = eleven_mod.build_segments(
        result.words, config.voices, fixed_speaker=fixed_speaker, prefix=speaker_label)
    billed = result.duration or seconds or (segments[-1].end if segments else 0.0)
    info = {"language": result.language, "language_probability": result.language_probability, "duration": round(billed, 1)}
    usage = {"model": result.model, "credits": result.credits, "seconds": billed, "reported_cost": result.reported_cost,
             "currency": result.currency, "transcription_id": result.transcription_id}
    return segments, info, ids, usage


def _speaker_names(segments: list[Segment]) -> list[str]:
    seen: dict[str, None] = {}
    for seg in sorted(segments, key=lambda s: s.start):
        if seg.speaker:
            seen.setdefault(seg.speaker)
    return list(seen)


def talk_time(segments: list[Segment]) -> dict[str, float]:
    """Seconds spoken per speaker, most talkative first."""
    totals: dict[str, float] = {}
    for seg in segments:
        if seg.speaker:
            totals[seg.speaker] = totals.get(seg.speaker, 0.0) + (seg.end - seg.start)
    return dict(sorted(totals.items(), key=lambda kv: -kv[1]))


def rename_speakers(session: Session, mapping: dict[str, str]) -> list[str]:
    """Rename speakers in the raw and cleaned transcripts (and re-render the Markdown). Returns files updated."""
    updated = []
    for json_path, md_path in [(session.raw_json, session.raw_md), (session.final_json, session.final_md)]:
        if not json_path.exists():
            continue
        segments, meta = load_json(json_path)
        for seg in segments:
            seg.speaker = mapping.get(seg.speaker, seg.speaker)
        _follow_renames(meta, mapping)
        meta["speakers"] = _speaker_names(segments)
        save_json(json_path, segments, meta)
        md_path.write_text(render_markdown(segments, meta["title"], _info_lines(meta)))
        updated.append(md_path.name)
    if not updated:
        raise FileNotFoundError(f"No transcript in {session.dir}. Run `a2t transcribe` first.")
    return updated


def _follow_renames(meta: dict, mapping: dict[str, str]) -> None:
    """Keep the voice-match bookkeeping pointing at the right speaker names after a rename."""
    matches = meta.get("speaker_matches")
    if not matches:
        return
    for old, new in mapping.items():
        if old not in matches or old == new:
            continue
        entry = matches.pop(old)
        if entry.get("status") != "suggested":       # you named a suggested speaker yourself: the suggestion is moot
            matches[new] = entry
    meta["speaker_tracks"] = {mapping.get(k, k): v for k, v in (meta.get("speaker_tracks") or {}).items()}


# ---- known voices: operations on an existing recording ---------------------------------------------------------------
def _transcripts(session: Session) -> list[tuple[Path, Path]]:
    return [(j, m) for j, m in [(session.raw_json, session.raw_md), (session.final_json, session.final_md)] if j.exists()]


def _primary(session: Session) -> tuple[list[Segment], dict]:
    files = _transcripts(session)
    if not files:
        raise FileNotFoundError(f"No transcript in {session.dir}. Run `a2t transcribe` first.")
    return load_json(files[-1][0])                                   # cleaned if it exists, else raw (same speakers/times)


def _update_all(session: Session, change: Callable[[list[Segment], dict], None]) -> None:
    """Apply the same change to the raw and the cleaned transcript and re-render their Markdown."""
    for json_path, md_path in _transcripts(session):
        segments, meta = load_json(json_path)
        change(segments, meta)
        meta["speakers"] = _speaker_names(segments)
        save_json(json_path, segments, meta)
        md_path.write_text(render_markdown(segments, meta["title"], _info_lines(meta)))


def recognize_session(session: Session, registry_path: Path | None = None, settings=None, embedder=None,
                      apply: bool = True) -> dict[str, "voices_mod.Match"]:
    """Compare the still-unnamed speakers of a recording with the known voices (and, if `apply`, label/suggest)."""
    segments, meta = _primary(session)
    registry = voices_mod.Registry.load(registry_path)
    matches = voices_mod.recognize(segments, meta, list(session.tracks), voices_mod.TrackAudio(session), registry,
                                   settings or settings_mod.load(), embedder or voices_mod.DEFAULT_EMBEDDER)
    if apply and matches:
        _update_all(session, lambda segs, m: voices_mod.apply_matches(segs, m, matches))
    return matches


def voice_scores(session: Session, registry_path: Path | None = None, settings=None, embedder=None) -> dict[str, dict]:
    """For each still-unnamed speaker: how much they sound like each known person, and what the app would decide.

    Changes nothing. The decision comes from the same code that names speakers, so it can be trusted for tuning.
    """
    segments, meta = _primary(session)
    registry = voices_mod.Registry.load(registry_path)
    settings = settings or settings_mod.load()
    prefix = meta.get("speaker_prefix", "Speaker")
    labels = [l for l in dict.fromkeys(s.speaker for s in segments) if voices_mod.is_generic(l, prefix)]
    prints = voices_mod.prints_for(segments, labels, list(session.tracks), voices_mod.TrackAudio(session),
                                   embedder or voices_mod.DEFAULT_EMBEDDER, meta.get("speaker_tracks"), meta.get("me_label", "Me"))
    decided = voices_mod.assign(prints, registry.people, settings, meta.get("voice_rejections"))
    out = {}
    for label, found in prints.items():
        ranked = voices_mod.rank(found.vec, registry.people)
        steady = decided[label].consistency if label in decided else (
            voices_mod.consistency(found, ranked[0][0], settings.speaker_auto_threshold) if ranked else None)
        out[label] = {"ranked": [(p.name, s) for p, s in ranked], "match": decided.get(label), "consistency": steady}
    return out


def remember_voice(session: Session, label: str, name: str | None = None, person_id: str | None = None,
                   registry_path: Path | None = None, embedder=None) -> "voices_mod.Person":
    """Learn how `label` sounds in this recording and add it to the registry (creating the person if needed)."""
    segments, meta = _primary(session)
    if label not in {s.speaker for s in segments}:
        raise voices_mod.VoiceError(f"There is no speaker called “{label}” in this recording.")
    prefix = meta.get("speaker_prefix", "Speaker")
    with voices_mod.edit(registry_path) as registry:
        person = voices_mod.learn_voice(
            registry, segments, meta, list(session.tracks), voices_mod.TrackAudio(session), label,
            embedder or voices_mod.DEFAULT_EMBEDDER, name=name, person_id=person_id, session_id=session.dir.name)

    def mark(segs: list[Segment], m: dict) -> None:
        shown = label
        if voices_mod.is_generic(label, prefix):                      # "Speaker 2" + a name → it becomes that person
            shown = person.name
            for seg in segs:
                if seg.speaker == label:
                    seg.speaker = shown
            _follow_renames(m, {label: shown})
        info = m.setdefault("speaker_matches", {})
        if shown != label:
            info.pop(label, None)                                     # the suggestion for "Speaker 2" is now answered
        info[shown] = {**info.get(shown, {}), "status": "confirmed", "person_id": person.id, "name": person.name}

    _update_all(session, mark)
    return person


def accept_voice_suggestion(session: Session, label: str, registry_path: Path | None = None, embedder=None) -> "voices_mod.Person":
    """“Yes, Speaker 2 is Maria”: name them, and let their voiceprint learn from this recording too."""
    _, meta = _primary(session)
    entry = (meta.get("speaker_matches") or {}).get(label)
    if not entry or entry.get("status") != "suggested":
        raise voices_mod.VoiceError(f"There is no suggestion for {label}.")
    return remember_voice(session, label, name=entry["name"], person_id=entry["person_id"], registry_path=registry_path, embedder=embedder)


def dismiss_voice_suggestion(session: Session, label: str) -> None:
    """“No, that isn't them”: drop the suggestion and don't offer that person for this speaker again."""
    def drop(_segs: list[Segment], m: dict) -> None:
        entry = (m.get("speaker_matches") or {}).pop(label, None)
        if entry:
            rejected = m.setdefault("voice_rejections", {})
            rejected[label] = sorted({*rejected.get(label, []), entry["person_id"]})

    _update_all(session, drop)


def undo_voice_match(session: Session, name: str) -> str:
    """“That isn't Maria”: take an automatic label back (to “Speaker N”) and remember not to repeat it. Returns the old label."""
    _, meta = _primary(session)
    entry = (meta.get("speaker_matches") or {}).get(name)
    if not entry or not entry.get("was"):
        raise voices_mod.VoiceError(f"“{name}” was not named automatically, so there is nothing to undo.")
    was, person_id = entry["was"], entry["person_id"]

    def revert(segs: list[Segment], m: dict) -> None:
        for seg in segs:
            if seg.speaker == name:
                seg.speaker = was
        (m.get("speaker_matches") or {}).pop(name, None)
        rejected = m.setdefault("voice_rejections", {})
        rejected[was] = sorted({*rejected.get(was, []), person_id})
        m["speaker_tracks"] = {(was if k == name else k): v for k, v in (m.get("speaker_tracks") or {}).items()}

    _update_all(session, revert)
    return was


def refine_session(
    session: Session,
    ollama_model: str,
    host: str | None,
    context: str = "",
    glossary: list[str] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    think: bool | None = False,
    dictionary: Dictionary | None = None,
) -> tuple[list[Segment], dict]:
    if not session.raw_json.exists():
        raise FileNotFoundError(f"No raw transcript in {session.dir}. Run `a2t transcribe` first.")
    refine_mod.check_ollama(ollama_model, host)
    dictionary = dictionary if dictionary is not None else Dictionary.load()
    terms = list(dict.fromkeys([*dictionary.glossary(), *(glossary or [])]))[:300]

    segments, meta = load_json(session.raw_json)
    hits = dictionary.apply_segments(segments)  # the model should see the corrected terms (dictionary may be newer)
    chat = refine_mod.make_chat(ollama_model, host, think=think)
    refined = refine_mod.refine_segments(segments, chat, context=context, glossary=terms, on_progress=on_progress)
    hits.update(dictionary.apply_segments(refined))  # ...and the model must not be able to undo them

    meta = {**meta, "ollama_model": ollama_model, "context": context or None,
            "dictionary_replacements": meta.get("dictionary_replacements", 0) + sum(hits.values()),
            "segments_refined": sum(s.status == "refined" for s in refined),
            "segments_kept_raw": sum(s.status == "fallback" for s in refined)}
    save_json(session.final_json, refined, meta)
    session.final_md.write_text(render_markdown(refined, meta["title"], _info_lines(meta)))
    return refined, meta


def apply_dictionary_to_session(session: Session, dictionary: Dictionary | None = None) -> Counter:
    """Re-apply the dictionary to an already-processed session (raw and cleaned transcripts).

    Returns what changed in the transcript the user sees (cleaned if it exists, else raw).
    """
    dictionary = dictionary if dictionary is not None else Dictionary.load()
    visible: Counter = Counter()
    for json_path, md_path in [(session.raw_json, session.raw_md), (session.final_json, session.final_md)]:
        if not json_path.exists():
            continue
        segments, meta = load_json(json_path)
        before = [(s.text, s.raw_text) for s in segments]
        hits = dictionary.apply_segments(segments)
        # Save when the visible text OR the pre-clean-up text changed: the AI may already have fixed a term
        # in `text` while the "Original" view (`raw_text`) still has the old spelling.
        if before != [(s.text, s.raw_text) for s in segments]:
            meta["dictionary_replacements"] = meta.get("dictionary_replacements", 0) + sum(hits.values())
            save_json(json_path, segments, meta)
            md_path.write_text(render_markdown(segments, meta["title"], _info_lines(meta)))
        visible = hits  # cleaned comes last, so it wins
    return visible


def _info_lines(meta: dict) -> list[str]:
    lines = []
    if meta.get("created"):
        lines.append(f"Recorded: {meta['created']}")
    if meta.get("duration"):
        lines.append(f"Duration: {format_ts(meta['duration'])}")
    if meta.get("language"):
        lines.append(f"Language: {meta['language']}")
    lines.append(f"Tracks: {', '.join(meta.get('tracks', []))}")
    if meta.get("speakers"):
        lines.append(f"Speakers: {', '.join(meta['speakers'])}")
    if meta.get("engine") == "elevenlabs":
        used, asked = meta.get("elevenlabs_model"), meta.get("elevenlabs_model_requested")
        fallback = f" ({asked} was not available)" if asked and used and asked != used else ""
        lines.append(f"Transcribed with ElevenLabs `{used}`{fallback} (audio uploaded to ElevenLabs)")
        if meta.get("elevenlabs_usage"):
            lines.append(eleven_mod.describe_usage(meta["elevenlabs_usage"]))
    else:
        lines.append(f"Transcribed with Whisper `{meta.get('whisper_model')}`")
    if meta.get("ollama_model"):
        lines.append(
            f"Cleaned with Ollama `{meta['ollama_model']}` "
            f"({meta['segments_refined']} segments edited/verified, "
            f"{meta['segments_kept_raw']} kept as raw Whisper text)"
        )
    if meta.get("dictionary_replacements"):
        lines.append(f"Dictionary: {meta['dictionary_replacements']} term replacements")
    auto = [v["name"] for v in (meta.get("speaker_matches") or {}).values() if v.get("status") == "auto"]
    if auto:
        lines.append(f"Recognised from the voice registry: {', '.join(auto)}")
    if meta.get("context"):
        lines.append(f"Context: {meta['context']}")
    return lines
