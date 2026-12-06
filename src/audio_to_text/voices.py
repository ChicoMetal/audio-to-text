"""A registry of known voices, so you only have to name someone once.

How it works
------------
* A *voiceprint* is a vector that describes how someone sounds. It is computed on this Mac from the
  audio of the turns a speaker took, with the same TitaNet model that already tells speakers apart.
  Two recordings of the same person give similar voiceprints (cosine similarity close to 1).
* When you name a speaker and choose "Remember this voice", their voiceprint is stored in a small
  local file. Every later recording is compared against it after the speakers have been separated.
* A confident match is labelled automatically; an uncertain one is only *suggested* for you to
  confirm; anything else stays "Speaker N". A wrong name on someone's words is worse than no name,
  so the defaults are conservative: see `settings.py` (auto ≥ 0.70 and clearly ahead of the runner-up,
  suggestion ≥ 0.50). One person is never given to two speakers of the same recording.

Privacy: a voiceprint is biometric data about a real person. It never leaves this Mac, the file is
readable only by you (0600), the web API never returns the numbers (only names and counts), and
anyone can be removed again ("forget").
"""

from __future__ import annotations

import json
import os
import re
import secrets
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from .settings import Settings
from .transcript import Segment

DEFAULT_PATH = "~/.config/audio-to-text/speakers.json"
SAMPLE_RATE = 16000
MIN_SECONDS = 3.0        # speech needed to learn or recognise a voice
MIN_TURN = 1.5           # shorter turns are too noisy to describe a voice
MAX_TURNS = 8            # use the longest few turns of a speaker
MAX_CLIP = 15.0          # seconds taken from any one turn
MAX_EXEMPLARS = 20       # voiceprints kept per person (one per recording they were confirmed in)
MAX_NAME = 80


class VoiceError(RuntimeError):
    """Something the user can act on (message is safe to show)."""


def registry_path() -> Path:
    return Path(os.environ.get("A2T_SPEAKERS_FILE") or DEFAULT_PATH).expanduser()


def is_generic(label: str | None, prefix: str = "Speaker") -> bool:
    """"Speaker 3": a label the program made up, as opposed to a name a person chose."""
    return bool(label) and re.fullmatch(rf"{re.escape(prefix)} \d+", label) is not None


# ---- turning speech into a voiceprint -----------------------------------------------------------
class Embedder:
    """Voiceprints from audio, via the TitaNet model that diarization already downloaded."""

    def __init__(self) -> None:
        self._extractor = None
        self._lock = threading.Lock()

    def embed(self, samples: np.ndarray) -> np.ndarray | None:
        import sherpa_onnx

        from . import diarize

        with self._lock:                                    # the native extractor is not thread-safe
            if self._extractor is None:
                diarize.ensure_models()
                self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
                    sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(diarize.EMBEDDING_MODEL)))
            stream = self._extractor.create_stream()
            stream.accept_waveform(SAMPLE_RATE, np.asarray(samples, dtype=np.float32))
            stream.input_finished()
            if not self._extractor.is_ready(stream):
                return None
            vec = np.array(self._extractor.compute(stream), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else None


DEFAULT_EMBEDDER = Embedder()


def speaker_turns(segments: list[Segment], label: str, gap: float = 1.0) -> list[tuple[float, float]]:
    """A speaker's talking turns (consecutive segments less than `gap` seconds apart are one turn)."""
    spans = sorted((s.start, s.end) for s in segments if s.speaker == label)
    turns: list[list[float]] = []
    for start, end in spans:
        if turns and start - turns[-1][1] <= gap:
            turns[-1][1] = max(turns[-1][1], end)
        else:
            turns.append([start, end])
    return [(a, b) for a, b in turns]


@dataclass
class Print:
    """A speaker's voiceprint in one recording, plus the voiceprint of each turn it was built from."""
    vec: np.ndarray
    seconds: float
    turns: list[tuple[np.ndarray, float]] = field(default_factory=list)      # (voiceprint, seconds) per turn


def voiceprint(audio: np.ndarray, offset: float, turns: list[tuple[float, float]], embedder) -> Print | None:
    """A speaker's voiceprint from their longest turns, or None if there is no usable speech. `offset` = where the track starts."""
    usable = sorted(((e - s, s, e) for s, e in turns if e - s >= MIN_TURN), reverse=True)[:MAX_TURNS]
    vectors, seconds, per_turn = [], 0.0, []
    for duration, start, _ in usable:
        a = int(max(0.0, start - offset) * SAMPLE_RATE)
        b = min(len(audio), a + int(min(duration, MAX_CLIP) * SAMPLE_RATE))
        if b - a < MIN_TURN * SAMPLE_RATE * 0.8:
            continue
        vec = embedder.embed(audio[a:b])
        if vec is not None:
            vectors.append(vec)
            per_turn.append((vec, (b - a) / SAMPLE_RATE))
            seconds += (b - a) / SAMPLE_RATE
    if not vectors:
        return None
    mean = np.mean(vectors, axis=0)
    norm = float(np.linalg.norm(mean))
    return Print(mean / norm, seconds, per_turn) if norm else None


# ---- which track holds a speaker's voice ------------------------------------------------------------
def speaker_track(label: str, tracks: list[str], saved: dict[str, str] | None = None, me: str = "Me") -> str | None:
    """The recorded track to take a speaker's audio from (exact when saved at transcription time)."""
    if saved and saved.get(label) in tracks:
        return saved[label]
    if label == me and "mic" in tracks and "system" in tracks:
        return "mic"
    for track in ("system", "audio", "mic"):             # everyone else was separated out of one track
        if track in tracks:
            return track
    return None


class TrackAudio:
    """Each track of a session, decoded once (16 kHz mono) with its start offset."""

    def __init__(self, session, loader: Callable[[Path], np.ndarray] | None = None):
        self.session, self._loader, self._cache = session, loader, {}

    def get(self, track: str) -> tuple[np.ndarray, float]:
        if track not in self._cache:
            path = self.session.track_path(track)
            if not path.exists():
                raise VoiceError("The audio of this recording is no longer on disk, so voices cannot be learned or recognised from it.")
            if self._loader:
                audio = self._loader(path)
            else:
                from faster_whisper.audio import decode_audio

                audio = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
            self._cache[track] = (np.asarray(audio, dtype=np.float32), float(self.session.tracks[track].get("offset", 0.0)))
        return self._cache[track]


# ---- the registry ---------------------------------------------------------------------------------------------
def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class Exemplar:
    vec: list[float]
    seconds: float
    session: str | None = None
    added: str = field(default_factory=_now)


@dataclass
class Person:
    id: str
    name: str
    exemplars: list[Exemplar] = field(default_factory=list)
    created: str = field(default_factory=_now)
    updated: str = field(default_factory=_now)

    def centroid(self) -> np.ndarray | None:
        if not self.exemplars:
            return None
        mean = np.mean([np.asarray(e.vec, dtype=np.float32) for e in self.exemplars], axis=0)
        norm = float(np.linalg.norm(mean))
        return mean / norm if norm else None

    @property
    def seconds(self) -> float:
        return sum(e.seconds for e in self.exemplars)

    def summary(self) -> dict:
        """Everything the UI may see: never the voiceprints themselves."""
        return {"id": self.id, "name": self.name, "recordings": len(self.exemplars), "seconds": round(self.seconds),
                "created": self.created, "updated": self.updated}


class Registry:
    def __init__(self, people: list[Person] | None = None):
        self.people = people or []

    @classmethod
    def load(cls, path: Path | None = None) -> "Registry":
        try:
            data = json.loads((path or registry_path()).read_text(encoding="utf-8"))
            people = [
                Person(id=str(p["id"]), name=str(p["name"]), created=p.get("created", ""), updated=p.get("updated", ""),
                       exemplars=[Exemplar(vec=[float(x) for x in e["vec"]], seconds=float(e.get("seconds", 0)),
                                           session=e.get("session"), added=e.get("added", "")) for e in p.get("exemplars", [])])
                for p in data.get("people", [])
            ]
            return cls(people)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return cls()

    def save(self, path: Path | None = None) -> Path:
        """Atomic, and readable only by you (this is biometric data)."""
        path = path or registry_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "people": [
            {"id": p.id, "name": p.name, "created": p.created, "updated": p.updated,
             "exemplars": [{"vec": [round(float(x), 6) for x in e.vec], "seconds": round(e.seconds, 1), "session": e.session, "added": e.added}
                           for e in p.exemplars]} for p in self.people]}
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
            os.chmod(tmp.name, 0o600)
            json.dump(payload, tmp)
        Path(tmp.name).replace(path)
        return path

    # -- lookups
    def get(self, person_id: str) -> Person | None:
        return next((p for p in self.people if p.id == person_id), None)

    def find(self, name: str) -> Person | None:
        key = name.strip().casefold()
        return next((p for p in self.people if p.name.casefold() == key), None)

    # -- changes (call inside `edit()` so they are saved)
    def learn(self, name: str | None, vec: np.ndarray, seconds: float, session: str | None = None,
              person_id: str | None = None) -> Person:
        """Add a voiceprint to an existing person (by id, else by name) or create the person."""
        person = self.get(person_id) if person_id else (self.find(name) if name else None)
        if person_id and not person:
            raise VoiceError("That person is not in the voice registry any more.")
        if not person:
            clean = (name or "").strip()
            if not clean or len(clean) > MAX_NAME:
                raise VoiceError(f"Give the person a name (up to {MAX_NAME} characters).")
            person = Person(id="v_" + secrets.token_hex(4), name=clean)
            self.people.append(person)
        person.exemplars = [e for e in person.exemplars if not (session and e.session == session)]   # re-learning replaces
        person.exemplars.append(Exemplar(vec=[float(x) for x in vec], seconds=float(seconds), session=session))
        person.exemplars = person.exemplars[-MAX_EXEMPLARS:]
        person.updated = _now()
        return person

    def rename(self, person_id: str, name: str) -> Person:
        person, clean = self.get(person_id), name.strip()
        if not person:
            raise VoiceError("That person is not in the voice registry.")
        if not clean or len(clean) > MAX_NAME:
            raise VoiceError(f"Give the person a name (up to {MAX_NAME} characters).")
        other = self.find(clean)
        if other and other.id != person.id:
            raise VoiceError(f"“{clean}” already exists. Merge the two entries instead.")
        person.name, person.updated = clean, _now()
        return person

    def forget(self, person_id: str) -> Person:
        person = self.get(person_id)
        if not person:
            raise VoiceError("That person is not in the voice registry.")
        self.people = [p for p in self.people if p.id != person_id]
        return person

    def merge(self, ids: list[str], name: str | None = None) -> Person:
        people = [self.get(i) for i in dict.fromkeys(ids)]
        if len(people) < 2 or any(p is None for p in people):
            raise VoiceError("Pick two or more people from the list to merge.")
        keep = people[0]
        for other in people[1:]:
            keep.exemplars += other.exemplars
        keep.exemplars = keep.exemplars[-MAX_EXEMPLARS:]
        self.people = [p for p in self.people if p.id == keep.id or p.id not in {o.id for o in people[1:]}]
        if name:
            keep.name = name.strip()[:MAX_NAME] or keep.name
        keep.updated = _now()
        return keep


_LOCK = threading.RLock()


@contextmanager
def edit(path: Path | None = None) -> Iterator[Registry]:
    """Load, change, save: one writer at a time. Nothing is saved if the body raises."""
    path = path or registry_path()
    with _LOCK:
        registry = Registry.load(path)
        yield registry
        registry.save(path)


# ---- deciding who is who -----------------------------------------------------------------------------------------
@dataclass
class Match:
    label: str
    person_id: str
    name: str
    score: float
    status: str                       # "auto" | "suggested"
    runner_up: str | None = None
    runner_up_score: float | None = None
    consistency: float = 1.0          # share of their speech that individually matches (low → maybe two people)

    def to_meta(self) -> dict:
        return {"status": self.status, "person_id": self.person_id, "name": self.name, "score": round(self.score, 3),
                "runner_up": self.runner_up, "runner_up_score": None if self.runner_up_score is None else round(self.runner_up_score, 3),
                "consistency": round(self.consistency, 2)}


def rank(vec: np.ndarray, people: list[Person]) -> list[tuple[Person, float]]:
    scored = [(p, float(np.dot(vec, c))) for p in people if (c := p.centroid()) is not None]
    return sorted(scored, key=lambda x: x[1], reverse=True)


def consistency(print_: Print, person: Person, threshold: float) -> float:
    """Share of the speaker's speech (by seconds) whose individual voiceprint matches the person at least `threshold`."""
    centroid = person.centroid()
    total = sum(sec for _, sec in print_.turns)
    if centroid is None or not total:
        return 1.0                                      # nothing per turn to check (e.g. a very short recording)
    return sum(sec for vec, sec in print_.turns if float(np.dot(vec, centroid)) >= threshold) / total


def assign(prints: dict[str, "Print | np.ndarray"], people: list[Person], settings: Settings,
           rejected: dict[str, list[str]] | None = None) -> dict[str, Match]:
    """Match each detected speaker to at most one known person, and each person to at most one speaker.

    A match is "auto" only when the score is high, the person is clearly ahead of the runner-up, and they are
    this voice's best match overall; anything weaker but plausible is only "suggested".
    """
    rejected = rejected or {}
    prints = {label: p if isinstance(p, Print) else Print(np.asarray(p), 0.0) for label, p in prints.items()}
    ranked = {label: rank(p.vec, people) for label, p in prints.items()}
    out: dict[str, Match] = {}
    taken: set[str] = set()
    for label in sorted(ranked, key=lambda l: ranked[l][0][1] if ranked[l] else -1.0, reverse=True):
        everyone = ranked[label]
        # A person you rejected for this voice can't be chosen again, but is still a competitor: if they sound close,
        # the next best person is not a clear match either.
        free = [(p, s) for p, s in everyone if p.id not in rejected.get(label, []) and p.id not in taken]
        if not free:
            continue
        person, score = free[0]
        others = [s for p, s in everyone if p.id != person.id]
        runner_up = next(((p.name, s) for p, s in everyone if p.id != person.id), (None, None))
        clear_lead = not others or score - max(others) >= settings.speaker_margin
        top_overall = person.id == everyone[0][0].id
        steady = consistency(prints[label], person, settings.speaker_auto_threshold)
        # "Auto" also needs the speaker's turns to match one by one: a speaker whose turns only match *on average* may be
        # two similar-sounding people that speaker separation lumped together.
        if (settings.speaker_auto_label and score >= settings.speaker_auto_threshold and clear_lead and top_overall
                and steady >= settings.speaker_min_consistency):
            status = "auto"
        elif score >= settings.speaker_suggest_threshold:
            status = "suggested"
        else:
            continue
        taken.add(person.id)
        out[label] = Match(label, person.id, person.name, score, status, runner_up[0], runner_up[1], steady)
    return out


# ---- high-level operations on one recording -------------------------------------------------------------------------
def prints_for(segments: list[Segment], labels: list[str], tracks: list[str], audio: TrackAudio, embedder,
               saved_tracks: dict[str, str] | None = None, me: str = "Me") -> dict[str, Print]:
    """Voiceprints of the given speakers (those with at least MIN_SECONDS of usable speech)."""
    prints: dict[str, Print] = {}
    for label in labels:
        track = speaker_track(label, tracks, saved_tracks, me)
        if not track:
            continue
        samples, offset = audio.get(track)
        found = voiceprint(samples, offset, speaker_turns(segments, label), embedder)
        if found is not None and found.seconds >= MIN_SECONDS:
            prints[label] = found
    return prints


def recognize(segments: list[Segment], meta: dict, tracks: list[str], audio: TrackAudio, registry: Registry,
              settings: Settings, embedder=DEFAULT_EMBEDDER) -> dict[str, Match]:
    """Matches for the still-unnamed ("Speaker N") speakers of a transcript."""
    if not registry.people:
        return {}
    prefix = meta.get("speaker_prefix", "Speaker")
    labels = [l for l in dict.fromkeys(s.speaker for s in segments) if is_generic(l, prefix)]
    prints = prints_for(segments, labels, tracks, audio, embedder, meta.get("speaker_tracks"), meta.get("me_label", "Me"))
    return assign(prints, registry.people, settings, meta.get("voice_rejections"))


def apply_matches(segments: list[Segment], meta: dict, matches: dict[str, Match]) -> None:
    """Write matches into a transcript: automatic ones rename the speaker, others are kept as suggestions."""
    info = {k: v for k, v in (meta.get("speaker_matches") or {}).items() if v.get("status") != "suggested"}
    for label, match in matches.items():
        if match.status == "auto":
            for seg in segments:
                if seg.speaker == label:
                    seg.speaker = match.name
            info[match.name] = {**match.to_meta(), "was": label}
        else:
            info[label] = match.to_meta()
    meta["speaker_matches"] = info


def learn_voice(registry: Registry, segments: list[Segment], meta: dict, tracks: list[str], audio: TrackAudio, label: str,
                embedder=DEFAULT_EMBEDDER, name: str | None = None, person_id: str | None = None,
                session_id: str | None = None) -> Person:
    """Remember how `label` sounds in this recording (under `name`, or the speaker's own name)."""
    prefix = meta.get("speaker_prefix", "Speaker")
    who = (name or "").strip() or (None if is_generic(label, prefix) else label)
    if not who and not person_id:
        raise VoiceError("Name this speaker first, then remember their voice.")
    track = speaker_track(label, tracks, meta.get("speaker_tracks"), meta.get("me_label", "Me"))
    if not track:
        raise VoiceError("This recording has no audio to learn a voice from.")
    samples, offset = audio.get(track)
    found = voiceprint(samples, offset, speaker_turns(segments, label), embedder)
    if found is None or found.seconds < MIN_SECONDS:
        raise VoiceError(f"There isn't enough clear speech from {label} in this recording to learn their voice "
                         f"(about {MIN_SECONDS:.0f} seconds in turns longer than {MIN_TURN:.1f} s are needed).")
    return registry.learn(who, found.vec, found.seconds, session=session_id, person_id=person_id)
