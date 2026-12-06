"""FastAPI app behind `a2t web`: record, process and browse transcripts from the browser.

Security model: the server only listens on loopback, but a malicious web page could still try to
reach it from the user's browser. So (1) requests whose Host header is not loopback are rejected
(DNS rebinding) and (2) every state-changing request must carry a custom header, which cross-site
pages cannot send without a CORS preflight that we never grant.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
import json
import platform
import re
import shutil
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import audio, helper, pipeline, recorder
from .. import dictionary as dictionary_mod
from .. import elevenlabs as eleven_mod
from .. import settings as settings_mod
from .. import voices as voices_mod
from ..refine import DEFAULT_OLLAMA_MODEL, RefineError
from ..session import META, Session, list_sessions
from ..transcribe import DEFAULT_WHISPER_MODEL
from .state import Conflict, JobManager, RecordingManager, list_mics

STATIC = Path(__file__).parent / "static"


def build_id() -> str:
    """Identifies the version of the UI files. Changes whenever index.html, app.js or app.css change."""
    digest = hashlib.sha1()
    for name in ("index.html", "app.js", "app.css"):
        stat = (STATIC / name).stat()
        digest.update(f"{name}:{stat.st_mtime_ns}:{stat.st_size}".encode())
    return digest.hexdigest()[:10]


class RevalidatedStatic(StaticFiles):
    """Static files that browsers must revalidate on every load (a cheap 304 via the ETag when unchanged).

    Without this a browser may reuse an old app.js/app.css for days after an upgrade (heuristic caching), so
    new features silently fail to appear.
    """

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response

CLIENT_HEADER = "x-a2t-client"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".mp4", ".mov", ".aac", ".flac", ".ogg", ".opus", ".webm", ".mkv", ".aiff"}
WHISPER_MODELS = {  # name → approximate download size
    "tiny": "75 MB", "base": "145 MB", "small": "480 MB", "medium": "1.5 GB",
    "large-v3": "3 GB", "large-v3-turbo": "1.6 GB",
}


# ---- request models ---------------------------------------------------------------------------
class StartRecording(BaseModel):
    system: bool = True
    mic: bool = False
    mic_device: int | str | None = None
    name: str | None = Field(None, max_length=80)


class ProcessRequest(BaseModel):
    transcribe: bool = True
    refine: bool = True
    model: str = DEFAULT_WHISPER_MODEL
    language: str | None = None
    speakers: int | None = Field(None, ge=1, le=20)
    diarize: bool = True
    glossary: list[str] = Field(default_factory=list, max_length=300)
    context: str = Field("", max_length=1000)
    me: str = Field("Me", min_length=1, max_length=40)
    ollama_model: str = Field(DEFAULT_OLLAMA_MODEL, max_length=120)
    think: bool = False
    device: Literal["cpu", "mps"] = "cpu"
    engine: Literal["whisper", "elevenlabs"] = "whisper"  # "elevenlabs" uploads the audio to the cloud: opt-in per run

    @field_validator("model")
    @classmethod
    def _known_model(cls, v: str) -> str:
        if v not in WHISPER_MODELS:  # never let a request make the server download arbitrary repos
            raise ValueError(f"model must be one of {', '.join(WHISPER_MODELS)}")
        return v

    @field_validator("language")
    @classmethod
    def _language(cls, v: str | None) -> str | None:
        if v in (None, "", "auto"):
            return None
        if not re.fullmatch(r"[a-z]{2,3}", v):
            raise ValueError("language must be a code like 'en' or 'es', or 'auto'")
        return v

    @field_validator("glossary")
    @classmethod
    def _glossary(cls, v: list[str]) -> list[str]:
        return [t.strip()[:80] for t in v if t.strip()]


class SettingsUpdate(BaseModel):
    elevenlabs_enabled: bool | None = None
    speaker_auto_label: bool | None = None


class RememberVoice(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    name: str | None = Field(None, max_length=voices_mod.MAX_NAME)
    person_id: str | None = Field(None, max_length=40)


class SpeakerLabel(BaseModel):
    label: str = Field(min_length=1, max_length=80)


class PersonRename(BaseModel):
    name: str = Field(min_length=1, max_length=voices_mod.MAX_NAME)


class PersonMerge(BaseModel):
    ids: list[str] = Field(min_length=2, max_length=20)
    name: str | None = Field(None, max_length=voices_mod.MAX_NAME)


class DictionaryText(BaseModel):
    text: str = Field(max_length=200_000)


class DictionaryAdd(BaseModel):
    heard: list[str] = Field(min_length=1, max_length=20)
    correct: str = Field(min_length=1, max_length=dictionary_mod.MAX_TERM)


class DictionaryTest(BaseModel):
    text: str = Field(max_length=5_000)
    dictionary: str | None = Field(None, max_length=200_000)  # unsaved editor contents; None → the saved file


class DictionaryApply(BaseModel):
    session_id: str | None = None  # None → every recording


class RenameRequest(BaseModel):
    mapping: dict[str, str] = Field(max_length=50)


# ---- helpers ----------------------------------------------------------------------------------
def whisper_models_info() -> list[dict]:
    """Known Whisper models, flagged when already in the local Hugging Face cache."""
    try:
        from faster_whisper.utils import _MODELS
        from huggingface_hub.constants import HF_HUB_CACHE
    except Exception:
        _MODELS, HF_HUB_CACHE = {}, ""
    out = []
    for name, size in WHISPER_MODELS.items():
        repo = _MODELS.get(name)
        cached = bool(repo) and (Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))).exists()
        out.append({"name": name, "size": size, "downloaded": cached})
    return out


def ollama_status(host: str | None = None) -> dict[str, Any]:
    try:
        import ollama

        models = sorted(m.model for m in ollama.Client(host=host, timeout=2).list().models)
        return {"ok": True, "models": models, "error": None}
    except Exception as exc:
        return {"ok": False, "models": [], "error": f"Cannot reach Ollama ({type(exc).__name__}). "
                                                   "Start the Ollama app or run `ollama serve`."}


def elevenlabs_status(enabled: bool = False) -> dict[str, Any]:
    """What the UI needs to know about the optional ElevenLabs engine. Never includes the API key.

    `enabled` is the master switch (saved setting); `active` is what actually applies: on AND a key present.
    """
    cfg = eleven_mod.load_config()
    return {
        "enabled": enabled,
        "active": enabled and cfg.configured,
        "configured": cfg.configured,
        "model": cfg.model,
        "models": list(cfg.models),
        "price_per_hour": cfg.price_per_hour(cfg.model),
        "voices": [{"name": v.name, "id": v.id} for v in cfg.voices],
        "use_speaker_library": cfg.use_speaker_library,
        "keyterms": cfg.keyterms,
        "env_file": str(cfg.env_file) if cfg.env_file else None,
        "env_hint": str(cfg.env_file or eleven_mod.suggested_env_path()),
        "warnings": list(cfg.warnings),
    }


_json_cache: dict[tuple[str, float], Any] = {}


def read_json_cached(path: Path) -> Any:
    key = (str(path), path.stat().st_mtime)
    if key not in _json_cache:
        if len(_json_cache) > 64:
            _json_cache.clear()
        _json_cache[key] = json.loads(path.read_text())
    return _json_cache[key]


def best_transcript(session: Session) -> Path | None:
    for p in (session.final_json, session.raw_json):
        if p.exists():
            return p
    return None


def audio_file(session: Session) -> Path | None:
    mixed = session.dir / "mixed.wav"
    if mixed.exists():
        return mixed
    for track in ("system", "mic", "audio"):
        if track in session.tracks and session.track_path(track).exists():
            return session.track_path(track)
    return None


def summarize(session: Session) -> dict[str, Any]:
    meta = session.meta
    transcript = best_transcript(session)
    t_meta = read_json_cached(transcript)["meta"] if transcript else {}
    duration = meta.get("duration") or t_meta.get("duration")
    if duration is None and (f := audio_file(session)):
        duration = audio.duration(f)
    status = "cleaned" if session.final_json.exists() else "transcribed" if session.raw_json.exists() \
        else "recorded" if session.tracks else "empty"
    return {
        "id": session.dir.name,
        "name": meta.get("name") or None,
        "created": meta.get("created"),
        "duration": round(duration, 1) if duration else None,
        "tracks": list(session.tracks),
        "status": status,
        "speakers": t_meta.get("speakers", []),
        "language": t_meta.get("language"),
        "whisper_model": t_meta.get("whisper_model"),
        "ollama_model": t_meta.get("ollama_model"),
        "segments_kept_raw": t_meta.get("segments_kept_raw"),
        "dictionary_replacements": t_meta.get("dictionary_replacements", 0),
        "speaker_matches": t_meta.get("speaker_matches", {}),
        "voice_recognition_error": t_meta.get("voice_recognition_error"),
        "engine": t_meta.get("engine", "whisper"),
        "elevenlabs_model": t_meta.get("elevenlabs_model"),
        "elevenlabs_model_requested": t_meta.get("elevenlabs_model_requested"),
        "elevenlabs_usage": t_meta.get("elevenlabs_usage"),
        "elevenlabs_speakers": t_meta.get("elevenlabs_speakers"),
    }


def trash(path: Path) -> Path:
    """Move a folder to the macOS Trash (recoverable), never delete outright."""
    trash_dir = Path.home() / ".Trash"
    trash_dir.mkdir(exist_ok=True)
    dest = trash_dir / path.name
    if dest.exists():
        dest = trash_dir / f"{path.name}-{int(time.time())}"
    shutil.move(str(path), str(dest))
    return dest


# ---- app --------------------------------------------------------------------------------------
def source_stamp(directory: Path) -> int:
    """Newest modification time of the program's own Python files (nanoseconds)."""
    return max((p.stat().st_mtime_ns for p in directory.rglob("*.py")), default=0)


def create_app(root: Path, extra_hosts: tuple[str, ...] = (), dictionary_path: Path | None = None,
               settings_path: Path | None = None, watch_dir: Path | None = None,
               voices_path: Path | None = None) -> FastAPI:
    # A running server keeps the code it started with. If the files on disk are newer (an update, or a setting only
    # the new code understands), it must say so: otherwise you get confusing behaviour from a half-old program.
    watch_dir = watch_dir or Path(__file__).resolve().parents[1]
    started_with = source_stamp(watch_dir)
    recording = RecordingManager(root)
    jobs = JobManager(dictionary_path)

    def dict_path() -> Path:
        return dictionary_path or dictionary_mod.default_path()

    def voices_file() -> Path:
        return voices_path or voices_mod.registry_path()

    def current_settings() -> settings_mod.Settings:
        return settings_mod.load(settings_path)    # read fresh: another tab or process may have changed it

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        root.mkdir(parents=True, exist_ok=True)
        # Compile the system-audio helper now so the first recording does not stall on swiftc.
        threading.Thread(target=lambda: _quiet(helper.ensure_built), daemon=True).start()
        yield
        recording.shutdown()

    app = FastAPI(title="a2t", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", *extra_hosts])

    @app.middleware("http")
    async def require_client_header(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS") and CLIENT_HEADER not in request.headers:
            return JSONResponse({"detail": "Missing client header."}, status_code=403)
        return await call_next(request)

    def get_session(session_id: str) -> Session:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", session_id) or session_id.startswith("."):
            raise HTTPException(404, "Session not found.")
        path = root / session_id
        if not (path / META).exists():
            raise HTTPException(404, "Session not found.")
        return Session(path)

    # -- status & health
    @app.get("/api/status")
    def status():
        return {"recording": recording.snapshot(), "job": jobs.snapshot(), "build": build_id(),
                "restart_needed": source_stamp(watch_dir) > started_with,
                # lets every open tab notice the switch being flipped in another tab
                "elevenlabs_active": current_settings().elevenlabs_enabled and eleven_mod.load_config().configured}

    @app.get("/api/health")
    def health(refresh_devices: bool = False):
        return {
            "platform": f"macOS {platform.mac_ver()[0]}" if platform.mac_ver()[0] else platform.system(),
            "system_audio_ready": helper.is_built(),
            "mic_devices": list_mics(refresh=refresh_devices and not recording.active),
            "ollama": ollama_status(),
            "whisper_models": whisper_models_info(),
            "defaults": {"whisper_model": DEFAULT_WHISPER_MODEL, "ollama_model": DEFAULT_OLLAMA_MODEL},
            "recordings_dir": str(root),
            "elevenlabs": elevenlabs_status(current_settings().elevenlabs_enabled),
            "voices": {"count": len(voices_mod.Registry.load(voices_file()).people), "auto_label": current_settings().speaker_auto_label},
        }

    # -- recording
    @app.post("/api/recording/start")
    def start_recording(req: StartRecording):
        device = int(req.mic_device) if isinstance(req.mic_device, str) and req.mic_device.isdigit() else req.mic_device
        try:
            session = recording.start(req.system, req.mic, device, req.name)
        except Conflict as exc:
            raise HTTPException(409, str(exc))
        except (recorder.RecorderError, helper.HelperError) as exc:
            raise HTTPException(400, str(exc))
        return {"session_id": session.dir.name}

    @app.post("/api/recording/stop")
    def stop_recording():
        try:
            session, warnings = recording.stop()
        except Conflict as exc:
            raise HTTPException(409, str(exc))
        except recorder.RecorderError as exc:
            raise HTTPException(400, str(exc))
        return {"session_id": session.dir.name, "warnings": warnings}

    # -- sessions
    @app.get("/api/sessions")
    def sessions():
        return [summarize(s) for s in list_sessions(root)]

    @app.get("/api/sessions/{session_id}")
    def session_detail(session_id: str):
        return summarize(get_session(session_id))

    @app.get("/api/sessions/{session_id}/transcript")
    def transcript(session_id: str, kind: Literal["best", "raw"] = "best"):
        session = get_session(session_id)
        path = session.raw_json if kind == "raw" else best_transcript(session)
        if not path or not path.exists():
            raise HTTPException(404, "No transcript yet.")
        return {"kind": "cleaned" if path == session.final_json else "raw", **read_json_cached(path)}

    @app.get("/api/sessions/{session_id}/audio")
    def session_audio(session_id: str):
        path = audio_file(get_session(session_id))
        if not path:
            raise HTTPException(404, "No audio.")
        return FileResponse(path)  # supports HTTP Range, so the player can seek

    @app.get("/api/sessions/{session_id}/export")
    def export(session_id: str, kind: Literal["cleaned", "raw"] = "cleaned", format: Literal["md", "json"] = "md"):
        session = get_session(session_id)
        path = {("cleaned", "md"): session.final_md, ("cleaned", "json"): session.final_json,
                ("raw", "md"): session.raw_md, ("raw", "json"): session.raw_json}[(kind, format)]
        if not path.exists():
            raise HTTPException(404, "That transcript has not been generated yet.")
        suffix = "" if kind == "cleaned" else ".raw"
        return FileResponse(path, filename=f"{session.dir.name}{suffix}.{format}")

    @app.post("/api/sessions/{session_id}/process")
    def process(session_id: str, req: ProcessRequest):
        session = get_session(session_id)
        if not session.tracks:
            raise HTTPException(400, "This recording has no audio.")
        if not (req.transcribe or req.refine):
            raise HTTPException(400, "Nothing to do.")
        if req.engine == "elevenlabs" and req.transcribe:
            if not eleven_mod.load_config().configured:
                raise HTTPException(400, "ElevenLabs is not configured. Add ELEVENLABS_API_KEY to your .env file.")
            if not current_settings().elevenlabs_enabled:       # the master switch is enforced here, not just in the UI
                raise HTTPException(409, "ElevenLabs is turned off. Turn it on with the ElevenLabs switch in the top bar first.")
        try:
            job = jobs.start(session, req.model_dump())
        except Conflict as exc:
            raise HTTPException(409, str(exc))
        except RefineError as exc:
            raise HTTPException(400, str(exc))
        return job.snapshot()

    @app.post("/api/jobs/cancel")
    def cancel_job():
        return {"cancelling": jobs.cancel()}

    @app.post("/api/sessions/{session_id}/rename-speakers")
    def rename_speakers(session_id: str, req: RenameRequest):
        session = get_session(session_id)
        mapping = {k.strip(): v.strip() for k, v in req.mapping.items() if k.strip() and v.strip()}
        if not mapping:
            raise HTTPException(400, "Nothing to rename.")
        if jobs.job and jobs.job.state == "running" and jobs.job.session.dir == session.dir:
            raise HTTPException(409, "This recording is being processed; try again when it finishes.")
        try:
            pipeline.rename_speakers(session, mapping)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))
        return summarize(session)

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str):
        session = get_session(session_id)
        if recording.session and recording.session.dir == session.dir:
            raise HTTPException(409, "This recording is in progress.")
        if jobs.job and jobs.job.state == "running" and jobs.job.session.dir == session.dir:
            raise HTTPException(409, "This recording is being processed.")
        dest = trash(session.dir)
        return {"moved_to": str(dest)}

    @app.post("/api/import")
    def import_audio(file: UploadFile = File(...), name: str | None = Form(None)):
        ext = Path(file.filename or "").suffix.lower()
        if ext not in AUDIO_EXTENSIONS:
            raise HTTPException(400, f"Unsupported file type '{ext}'. Use one of: {', '.join(sorted(AUDIO_EXTENSIONS))}")
        session = Session.create(root, (name or Path(file.filename).stem)[:80])
        dest = session.dir / f"audio{ext}"
        try:
            with dest.open("wb") as out:
                shutil.copyfileobj(file.file, out, 1 << 20)
            seconds = audio.duration(dest)
            if not seconds:
                raise HTTPException(400, "That file could not be read as audio.")
        except Exception:
            shutil.rmtree(session.dir, ignore_errors=True)
            raise
        session.meta["tracks"]["audio"] = {"file": dest.name, "offset": 0.0}
        session.meta["duration"] = round(seconds, 1)
        session.save_meta()
        return {"session_id": session.dir.name}

    # -- settings (the ElevenLabs master switch)
    @app.get("/api/settings")
    def get_settings():
        current = current_settings()
        return {"elevenlabs_enabled": current.elevenlabs_enabled,
                "elevenlabs_active": current.elevenlabs_enabled and eleven_mod.load_config().configured,
                "speaker_auto_label": current.speaker_auto_label}

    @app.put("/api/settings")
    def put_settings(req: SettingsUpdate):
        if req.elevenlabs_enabled is None and req.speaker_auto_label is None:
            raise HTTPException(400, "Nothing to change.")
        if req.elevenlabs_enabled and not eleven_mod.load_config().configured:
            raise HTTPException(400, "ElevenLabs is not configured. Add ELEVENLABS_API_KEY to your .env file first.")
        changes = {k: v for k, v in req.model_dump().items() if v is not None}
        settings_mod.save(replace(current_settings(), **changes), settings_path)          # keep every other setting as it was
        return get_settings()

    # -- known voices (the speaker registry)
    def voice_call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except voices_mod.VoiceError as exc:
            raise HTTPException(400, str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))

    def not_busy(session: Session) -> None:
        if jobs.job and jobs.job.state in ("queued", "running") and jobs.job.session.dir == session.dir:
            raise HTTPException(409, "This recording is being processed; try again when it finishes.")

    def voices_state() -> dict[str, Any]:
        s = current_settings()
        return {"people": [p.summary() for p in sorted(voices_mod.Registry.load(voices_file()).people, key=lambda p: p.name.casefold())],
                "auto_label": s.speaker_auto_label,
                "thresholds": {"auto": s.speaker_auto_threshold, "suggest": s.speaker_suggest_threshold, "margin": s.speaker_margin,
                               "min_consistency": s.speaker_min_consistency}}

    @app.get("/api/voices")
    def list_voices():
        return voices_state()

    @app.patch("/api/voices/{person_id}")
    def rename_voice(person_id: str, req: PersonRename):
        with voices_mod.edit(voices_file()) as registry:
            person = voice_call(registry.rename, person_id, req.name)
        return person.summary()

    @app.delete("/api/voices/{person_id}")
    def forget_voice(person_id: str):
        with voices_mod.edit(voices_file()) as registry:
            person = voice_call(registry.forget, person_id)
        return {"forgotten": person.name}

    @app.post("/api/voices/merge")
    def merge_voices(req: PersonMerge):
        with voices_mod.edit(voices_file()) as registry:
            person = voice_call(registry.merge, req.ids, req.name)
        return person.summary()

    @app.post("/api/sessions/{session_id}/voices/remember")
    def remember_voice(session_id: str, req: RememberVoice):
        session = get_session(session_id)
        not_busy(session)
        person = voice_call(pipeline.remember_voice, session, req.label, req.name, req.person_id, voices_file())
        return {"person": person.summary(), "session": summarize(session)}

    @app.post("/api/sessions/{session_id}/voices/accept")
    def accept_voice(session_id: str, req: SpeakerLabel):
        session = get_session(session_id)
        not_busy(session)
        person = voice_call(pipeline.accept_voice_suggestion, session, req.label, voices_file())
        return {"person": person.summary(), "session": summarize(session)}

    @app.post("/api/sessions/{session_id}/voices/dismiss")
    def dismiss_voice(session_id: str, req: SpeakerLabel):
        session = get_session(session_id)
        not_busy(session)
        voice_call(pipeline.dismiss_voice_suggestion, session, req.label)
        return summarize(session)

    @app.post("/api/sessions/{session_id}/voices/undo")
    def undo_voice(session_id: str, req: SpeakerLabel):
        session = get_session(session_id)
        not_busy(session)
        was = voice_call(pipeline.undo_voice_match, session, req.label)
        return {"restored": was, "session": summarize(session)}

    @app.post("/api/sessions/{session_id}/voices/recognize")
    def recognize_voices(session_id: str):
        session = get_session(session_id)
        not_busy(session)
        matches = voice_call(pipeline.recognize_session, session, voices_file(), current_settings())
        return {"matches": {k: m.to_meta() for k, m in matches.items()}, "session": summarize(session)}

    # -- personal dictionary
    def dictionary_state(text: str) -> dict[str, Any]:
        parsed = dictionary_mod.Dictionary.parse(text)
        return {
            "path": str(dict_path()), "text": text, "entries": len(parsed.entries), "terms": len(parsed.terms),
            "issues": [{"line": i.line, "message": i.message, "error": i.error} for i in parsed.issues],
        }

    def dictionary_text() -> str:
        try:
            return dict_path().read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def hits_json(hits) -> list[dict]:
        return [{"heard": h, "correct": c, "count": n} for (h, c), n in hits.most_common()]

    @app.get("/api/dictionary")
    def get_dictionary():
        return dictionary_state(dictionary_text())

    @app.put("/api/dictionary")
    def put_dictionary(req: DictionaryText):
        parsed = dictionary_mod.Dictionary.parse(req.text)
        if parsed.errors:
            raise HTTPException(422, {"message": "Fix the highlighted lines first.",
                                      "issues": [{"line": i.line, "message": i.message, "error": True} for i in parsed.errors]})
        dictionary_mod.save(req.text, dict_path())
        return dictionary_state(dictionary_text())

    @app.post("/api/dictionary/add")
    def add_to_dictionary(req: DictionaryAdd):
        heard = [h.strip() for part in req.heard for h in part.split(",") if h.strip()]
        try:
            text = dictionary_mod.add_entry(dictionary_text(), heard, req.correct)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        if dictionary_mod.Dictionary.parse(text).errors:
            raise HTTPException(400, "That entry can't be saved (a term is empty or too long).")
        dictionary_mod.save(text, dict_path())
        return dictionary_state(dictionary_text())

    @app.post("/api/dictionary/test")
    def test_dictionary(req: DictionaryTest):
        parsed = dictionary_mod.Dictionary.parse(dictionary_text() if req.dictionary is None else req.dictionary)
        text, hits = parsed.apply(req.text)
        return {"text": text, "hits": hits_json(hits), "entries": len(parsed.entries), "terms": len(parsed.terms),
                "issues": [{"line": i.line, "message": i.message, "error": i.error} for i in parsed.issues]}

    @app.post("/api/dictionary/apply")
    def apply_dictionary(req: DictionaryApply):
        parsed = dictionary_mod.Dictionary.load(dict_path())
        targets = [get_session(req.session_id)] if req.session_id else list_sessions(root)
        busy = jobs.job.session.dir if jobs.job and jobs.job.state in ("queued", "running") else None
        total: dict = {}
        changed, skipped = [], []
        for session in targets:
            if session.dir == busy or (recording.session and recording.session.dir == session.dir):
                skipped.append(session.dir.name)
                continue
            hits = pipeline.apply_dictionary_to_session(session, parsed)
            if hits:
                changed.append({"session_id": session.dir.name, "replacements": sum(hits.values())})
                for key, n in hits.items():
                    total[key] = total.get(key, 0) + n
        from collections import Counter
        return {"sessions_changed": len(changed), "replacements": sum(total.values()), "details": changed,
                "hits": hits_json(Counter(total)), "skipped": skipped}

    # -- UI
    @app.get("/")
    def index():
        # The build id goes into the asset URLs (?v=...), so a browser can never reuse an old app.js/app.css,
        # and into a <meta> tag so an open tab can tell when the server has a newer version.
        page = (STATIC / "index.html").read_text(encoding="utf-8").replace("__BUILD__", build_id())
        return HTMLResponse(page, headers={"Cache-Control": "no-cache"})

    app.mount("/static", RevalidatedStatic(directory=STATIC), name="static")
    return app


def _quiet(fn) -> None:
    try:
        fn()
    except Exception:
        pass
