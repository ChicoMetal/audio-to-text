"""Long-lived state of the web server: the active recording and the active processing job."""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .. import pipeline, recorder, recording, refine
from ..dictionary import Dictionary
from ..session import Session


class Conflict(RuntimeError):
    """Raised when an action clashes with what is already running."""


# ---- recording ----------------------------------------------------------------------------------
class RecordingManager:
    """At most one recording at a time. The browser only observes it: closing the tab does not stop it."""

    def __init__(self, root: Path):
        self.root = root
        self._lock = threading.RLock()
        self.session: Session | None = None
        self.recorders: list = []
        self._began = 0.0
        self._levels: dict[str, float] = {}
        self._sampler: threading.Thread | None = None
        self._stop = threading.Event()

    @property
    def active(self) -> bool:
        return self.session is not None

    def start(self, system: bool, mic: bool, mic_device: int | str | None, name: str | None) -> Session:
        with self._lock:
            if self.active:
                raise Conflict("A recording is already in progress.")
            session = Session.create(self.root, name or None)
            self.recorders = recording.start_recorders(session, system, mic, mic_device)  # cleans up on failure
            self.session, self._began = session, time.monotonic()
            self._levels = {r.name: 0.0 for r in self.recorders}
            self._stop.clear()
            self._sampler = threading.Thread(target=self._sample, daemon=True)
            self._sampler.start()
            return session

    def _sample(self) -> None:
        """Poll the recorders ~10x/s so every browser tab sees the same smoothed levels."""
        while not self._stop.wait(0.1):
            for rec in list(self.recorders):
                level = rec.take_level()
                self._levels[rec.name] = max(level, self._levels.get(rec.name, 0.0) * 0.8)

    def stop(self) -> tuple[Session, list[str]]:
        with self._lock:
            if not self.active:
                raise Conflict("No recording is in progress.")
            session, recorders = self.session, self.recorders
            self._stop.set()
            for rec in recorders:
                rec.stop()
            try:
                warnings = recording.finalize_session(session, recorders)
            finally:
                self.session, self.recorders = None, []
            return session, warnings

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if not self.active:
                return {"active": False}
            return {
                "active": True,
                "session_id": self.session.dir.name,
                "elapsed": round(time.monotonic() - self._began, 1),
                "sources": [
                    {"name": r.name, "level": round(self._levels.get(r.name, 0.0), 3),
                     "peak": round(r.peak, 3), "alive": r.is_alive()}
                    for r in self.recorders
                ],
            }

    def shutdown(self) -> None:
        if self.active:
            try:
                self.stop()
            except Exception:
                pass


# ---- processing jobs ----------------------------------------------------------------------------
class Cancelled(Exception):
    pass


class Job:
    def __init__(self, session: Session):
        self.id = uuid.uuid4().hex[:8]
        self.session = session
        self.state = "queued"  # queued | running | done | error | cancelled
        self.error: str | None = None
        self.label = "Starting…"
        self.activities: dict[str, float] = {}
        self.started = time.monotonic()
        self.finished: float | None = None
        self.cancel_requested = False
        self.usage: dict | None = None          # what ElevenLabs charged, once known

    def snapshot(self) -> dict[str, Any]:
        end = self.finished or time.monotonic()
        return {
            "id": self.id,
            "session_id": self.session.dir.name,
            "state": self.state,
            "label": self.label,
            "activities": [{"label": k, "fraction": round(v, 3)} for k, v in self.activities.items()],
            "elapsed": round(end - self.started, 1),
            "error": self.error,
            "cancelling": self.cancel_requested and self.state == "running",
            "usage": self.usage,
        }


class JobManager:
    """Runs one transcription/cleanup job at a time in a background thread."""

    def __init__(self, dictionary_path: Path | None = None):
        self._lock = threading.Lock()
        self.job: Job | None = None
        self.dictionary_path = dictionary_path  # None → the default personal dictionary

    def start(self, session: Session, opts: dict[str, Any]) -> Job:
        with self._lock:
            if self.job and self.job.state in ("queued", "running"):
                raise Conflict("Another job is still running. Wait for it or cancel it first.")
            if opts["refine"]:  # fail fast, before spending minutes on Whisper
                refine.check_ollama(opts["ollama_model"], opts.get("ollama_host"))
            if opts["refine"] and not opts["transcribe"] and not session.raw_json.exists():
                raise Conflict("This recording has no transcript yet; transcribe it first.")
            self.job = Job(session)
            threading.Thread(target=self._run, args=(self.job, opts), daemon=True).start()
            return self.job

    def cancel(self) -> bool:
        with self._lock:
            if self.job and self.job.state in ("queued", "running"):
                self.job.cancel_requested = True
                return True
            return False

    def snapshot(self) -> dict[str, Any] | None:
        return self.job.snapshot() if self.job else None

    def _run(self, job: Job, o: dict[str, Any]) -> None:
        def progress(label: str, pos: float, total: float) -> None:
            if job.cancel_requested:
                raise Cancelled()
            if label != job.label:  # a new activity started: the previous one is finished
                if job.label in job.activities:
                    job.activities[job.label] = 1.0
                job.label = label
            job.activities[label] = min(pos / total, 1.0) if total else 0.0

        job.state = "running"
        dictionary = Dictionary.load(self.dictionary_path)  # read fresh: it may have changed since the app started
        # Whisper emits no progress until its first segment is decoded; say what is happening meanwhile.
        job.label = ("Uploading to ElevenLabs…" if o["engine"] == "elevenlabs" else "Loading the speech model…") \
            if o["transcribe"] else "Connecting to Ollama…"
        try:
            if o["transcribe"]:
                _, transcript_meta = pipeline.transcribe_session(
                    job.session, o["model"], o["language"], o["glossary"], o["context"] or None, o["me"],
                    "Speaker", progress, o["device"], o["diarize"], o["speakers"], dictionary, engine=o["engine"])
                job.usage = transcript_meta.get("elevenlabs_usage")
            if o["refine"]:
                pipeline.refine_session(
                    job.session, o["ollama_model"], o.get("ollama_host"), o["context"], o["glossary"],
                    lambda done, total: progress(f"Cleaning up with {o['ollama_model']}", done, total), o["think"], dictionary)
            job.activities = {k: 1.0 for k in job.activities}
            job.state = "done"
        except Cancelled:
            job.state = "cancelled"
        except Exception as exc:
            job.state, job.error = "error", f"{type(exc).__name__}: {exc}" if not str(exc) else str(exc)
        finally:
            job.finished = time.monotonic()
            job.label = {"done": "Done", "cancelled": "Cancelled", "error": "Failed"}.get(job.state, job.label)


def list_mics(refresh: bool = False) -> list[dict]:
    return recorder.list_input_devices(refresh=refresh)
