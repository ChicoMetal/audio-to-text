"""Optional cloud transcription with the ElevenLabs Speech-to-Text API (Scribe).

OFF by default (in the web app it sits behind a master switch, see settings.py). When it is used, the recorded audio is uploaded to ElevenLabs and billed to your
ElevenLabs account; Whisper and the on-device speaker identification are skipped. Credentials and
voices live in a `.env` file (never committed):

    ELEVENLABS_API_KEY=sk_...
    ELEVENLABS_VOICE_1=Carlos Guzman:speaker_0     # <name>:<id the API reports for that speaker>
    ELEVENLABS_VOICES=Maria:speaker_1,Juan:speaker_2   # same thing, comma separated (optional)

See `.env.example` for every setting.
"""

from __future__ import annotations

import mimetypes
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx
from dotenv import dotenv_values

from .transcript import Segment

DEFAULT_BASE_URL = "https://api.elevenlabs.io"
DEFAULT_MODEL = "scribe_v3"
GENERIC_ID = re.compile(r"^speaker_\d+$")           # per-recording labels, e.g. speaker_0
SENTENCE_END = ("." , "?", "!", "…", "。", "！", "？")
MAX_KEYTERMS = 1000                                  # API limits: <=1000 terms, <=50 chars, <=5 words each
KEYTERM_FORBIDDEN = set("<>{}[]\\")

_ISO3_TO_ISO1 = {"eng": "en", "spa": "es", "fra": "fr", "fre": "fr", "deu": "de", "ger": "de", "por": "pt",
                 "ita": "it", "nld": "nl", "dut": "nl", "zho": "zh", "chi": "zh", "jpn": "ja", "kor": "ko",
                 "rus": "ru", "ara": "ar", "hin": "hi"}


class ElevenLabsError(RuntimeError):
    """A problem with the ElevenLabs configuration or API call (message is safe to show: no secrets)."""


@dataclass(frozen=True)
class Voice:
    name: str
    id: str


@dataclass(frozen=True)
class Config:
    api_key: str | None = field(default=None, repr=False)  # never print the key
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    voices: tuple[Voice, ...] = ()
    use_speaker_library: bool = False
    keyterms: bool = False
    env_file: Path | None = None
    warnings: tuple[str, ...] = ()

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


# ---- configuration (.env) ----------------------------------------------------------------------
def env_file_candidates() -> list[Path]:
    project_root = Path(__file__).resolve().parents[2]
    found = [Path(os.environ["A2T_ENV_FILE"]).expanduser()] if os.environ.get("A2T_ENV_FILE") else []
    found.append(Path.cwd() / ".env")
    if (project_root / "pyproject.toml").exists():          # running from a checkout (editable install)
        found.append(project_root / ".env")
    found.append(Path("~/.config/audio-to-text/.env").expanduser())
    return found


def suggested_env_path() -> Path:
    """Where to create a `.env` when none exists: the project folder for a checkout, else the user config folder."""
    project_root = Path(__file__).resolve().parents[2]
    if (project_root / "pyproject.toml").exists():
        return project_root / ".env"
    return Path("~/.config/audio-to-text/.env").expanduser()


def find_env_file() -> Path | None:
    return next((p for p in env_file_candidates() if p.is_file()), None)


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def parse_voices(values: dict[str, str | None]) -> tuple[list[Voice], list[str]]:
    """Voices from ELEVENLABS_VOICE_<anything>=name:id lines and/or ELEVENLABS_VOICES=name:id,name:id."""
    raw: list[tuple[str, str]] = []
    for key in sorted(values):
        if key.startswith("ELEVENLABS_VOICE_") and values[key]:
            raw.append((key, values[key].strip()))
    for item in (values.get("ELEVENLABS_VOICES") or "").split(","):
        if item.strip():
            raw.append(("ELEVENLABS_VOICES", item.strip()))

    voices: list[Voice] = []
    warnings: list[str] = []
    seen: dict[str, str] = {}
    for key, entry in raw:
        name, sep, speaker_id = entry.rpartition(":")      # names may contain ':'; ids do not
        name, speaker_id = name.strip(), speaker_id.strip()
        if not sep or not name or not speaker_id:
            warnings.append(f"{key}: “{entry}” is not in the form  Name:id  — ignored.")
            continue
        if speaker_id in seen:
            warnings.append(f"{key}: id “{speaker_id}” is already used by “{seen[speaker_id]}” — ignored.")
            continue
        seen[speaker_id] = name
        voices.append(Voice(name, speaker_id))
        if GENERIC_ID.match(speaker_id):
            warnings.append(
                f"“{name}” uses the id {speaker_id}. ElevenLabs numbers speakers per recording, so this name will be "
                "wrong whenever that person is not the same detected speaker. Use a speaker-library id for reliable names.")
    return voices, warnings


def load_config() -> Config:
    """Read the settings fresh every time, so editing `.env` needs no restart."""
    env_file = find_env_file()
    values: dict[str, str | None] = dict(dotenv_values(env_file)) if env_file else {}
    for key, val in os.environ.items():                      # real environment variables win over the file
        if key.startswith("ELEVENLABS_"):
            values[key] = val

    warnings: list[str] = []
    base_url = (values.get("ELEVENLABS_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    local = re.match(r"^http://(127\.0\.0\.1|localhost)(:\d+)?(/|$)", base_url)
    if not (base_url.startswith("https://") or local):
        warnings.append("ELEVENLABS_BASE_URL must start with https:// — using the default instead.")
        base_url = DEFAULT_BASE_URL
    voices, voice_warnings = parse_voices(values)
    return Config(
        api_key=(values.get("ELEVENLABS_API_KEY") or "").strip() or None,
        model=(values.get("ELEVENLABS_STT_MODEL") or DEFAULT_MODEL).strip(),
        base_url=base_url,
        voices=tuple(voices),
        use_speaker_library=_truthy(values.get("ELEVENLABS_USE_SPEAKER_LIBRARY")),
        keyterms=_truthy(values.get("ELEVENLABS_KEYTERMS")),
        env_file=env_file,
        warnings=tuple(warnings + voice_warnings),
    )


# ---- API call -----------------------------------------------------------------------------------
@dataclass
class RawWord:
    text: str
    start: float | None
    end: float | None
    kind: str                    # word | spacing | audio_event
    speaker_id: str | None


@dataclass
class Transcription:
    language: str | None
    language_probability: float | None
    duration: float | None
    words: list[RawWord]


def clean_keyterms(terms: list[str]) -> list[str]:
    """Only terms the API accepts (<=50 chars, <=5 words, no < > { } [ ] \\)."""
    out: dict[str, str] = {}
    for t in terms:
        t = " ".join(t.split())
        if t and len(t) <= 50 and len(t.split()) <= 5 and not (set(t) & KEYTERM_FORBIDDEN):
            out.setdefault(t.lower(), t)
    return list(out.values())[:MAX_KEYTERMS]


def _explain(response: httpx.Response, api_key: str | None) -> str:
    """A short, safe explanation of an error response."""
    detail = ""
    try:
        body = response.json().get("detail")
        if isinstance(body, str):
            detail = body
        elif isinstance(body, dict):
            detail = str(body.get("message") or body.get("status") or "")
        elif isinstance(body, list) and body:
            detail = "; ".join(str(i.get("msg", i)) for i in body[:3])
    except Exception:
        detail = response.text[:200]
    if api_key:
        detail = detail.replace(api_key, "***")
    code = response.status_code
    if code in (401, 403):
        hint = "ElevenLabs rejected the API key or it lacks permission for speech-to-text. Check ELEVENLABS_API_KEY in your .env."
    elif code == 429:
        hint = "ElevenLabs says you are sending too many requests or have no quota left. Try again later."
    elif code == 422:
        hint = "ElevenLabs rejected the request."
    elif code >= 500:
        hint = "ElevenLabs had a problem on its side. Try again in a few minutes."
    else:
        hint = f"ElevenLabs returned HTTP {code}."
    return f"{hint} {detail}".strip()[:400]


def _post(config: Config, audio: Path, fields: dict, client: httpx.Client | None) -> dict:
    suffix = audio.suffix.lower() or ".wav"
    mime = mimetypes.guess_type(f"x{suffix}")[0] or "application/octet-stream"
    owns = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(connect=20.0, read=3600.0, write=1800.0, pool=20.0))
    try:
        with audio.open("rb") as handle:
            response = client.post(
                f"{config.base_url}/v1/speech-to-text",
                headers={"xi-api-key": config.api_key or ""},
                data=fields,
                files={"file": (f"audio{suffix}", handle, mime)},   # generic name: don't leak folder names
                params={"use_speaker_library": "true"} if fields.get("use_speaker_library") == "true" else None,
            )
    except httpx.TimeoutException as exc:
        raise ElevenLabsError("Timed out talking to ElevenLabs.") from exc
    except httpx.HTTPError as exc:
        raise ElevenLabsError(f"Could not reach ElevenLabs ({type(exc).__name__}). Check your internet connection.") from exc
    finally:
        if owns:
            client.close()
    if response.status_code != 200:
        raise ElevenLabsError(_explain(response, config.api_key))
    try:
        return response.json()
    except ValueError as exc:
        raise ElevenLabsError("ElevenLabs returned an unreadable response.") from exc


def transcribe_file(
    config: Config,
    audio: Path,
    *,
    language: str | None = None,
    diarize: bool = True,
    num_speakers: int | None = None,
    keyterms: list[str] | None = None,
    duration_hint: float | None = None,
    on_wait: Callable[[float, float], None] | None = None,
    client: httpx.Client | None = None,
) -> Transcription:
    """Upload one audio file and return its word-level transcription.

    `on_wait(elapsed, estimate)` is called about twice a second while waiting and may raise to
    abort (the web UI's Cancel button). The upload itself cannot be interrupted, so after a cancel
    the request finishes in the background and its result is discarded.
    """
    if not config.configured:
        raise ElevenLabsError("ElevenLabs is not configured: add ELEVENLABS_API_KEY to your .env file.")

    fields: dict = {
        "model_id": config.model,
        "diarize": "true" if diarize else "false",
        "timestamps_granularity": "word",
        "tag_audio_events": "false",
    }
    if language:
        fields["language_code"] = language
    if diarize and num_speakers:
        fields["num_speakers"] = str(min(int(num_speakers), 32))
    if diarize and config.use_speaker_library:
        fields["use_speaker_library"] = "true"
    terms = clean_keyterms(keyterms or []) if config.keyterms else []
    if terms:
        fields["keyterms"] = terms                            # repeated form field; +20% cost on ElevenLabs' side

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="elevenlabs")
    future = pool.submit(_post, config, audio, fields, client)
    started = time.monotonic()
    estimate = (duration_hint or 60.0) * 0.3 + 5.0            # rough: ElevenLabs documents ~0.3x real time
    try:
        while True:
            try:
                payload = future.result(timeout=0.5)
                break
            except FutureTimeout:
                if on_wait:
                    on_wait(time.monotonic() - started, estimate)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=False)

    words = [
        RawWord(str(w.get("text", "")), w.get("start"), w.get("end"), str(w.get("type", "word")), w.get("speaker_id"))
        for w in payload.get("words") or []
    ]
    if not words and not payload.get("text"):
        raise ElevenLabsError("ElevenLabs returned no transcript for this audio.")
    code = payload.get("language_code")
    return Transcription(
        language=_ISO3_TO_ISO1.get(code, code) if code else None,
        language_probability=payload.get("language_probability"),
        duration=payload.get("audio_duration_secs"),
        words=words,
    )


# ---- words → transcript segments ----------------------------------------------------------------
def build_segments(
    words: list[RawWord],
    voices: tuple[Voice, ...] = (),
    fixed_speaker: str | None = None,
    prefix: str = "Speaker",
    max_seconds: float = 30.0,
    max_words: int = 80,
) -> tuple[list[Segment], dict[str, str]]:
    """Group word-level output into sentence-sized segments, one speaker per segment.

    A new segment starts at a speaker change, after sentence-ending punctuation, or when a segment
    gets too long. Returns the segments and the {elevenlabs speaker id → label} mapping used.
    """
    by_id = {v.id: v.name for v in voices}
    labels: dict[str, str] = {}
    generic = 0

    def label_for(speaker_id: str | None, previous: str | None) -> str | None:
        nonlocal generic
        if fixed_speaker:
            return fixed_speaker
        if not speaker_id:
            return previous                                   # unresolved speaker: keep the current one
        if speaker_id not in labels:
            if speaker_id in by_id:
                labels[speaker_id] = by_id[speaker_id]
            else:
                generic += 1
                labels[speaker_id] = f"{prefix} {generic}"
        return labels[speaker_id]

    # a "unit" is a word plus the spacing that follows it
    units: list[list] = []                                    # [text, start, end, speaker_id]
    for w in words:
        if w.kind == "word" and w.start is not None and w.end is not None:
            units.append([w.text, w.start, w.end, w.speaker_id])
        elif w.kind == "spacing" and units:
            units[-1][0] += w.text

    segments: list[Segment] = []
    current: list[list] = []
    current_label: str | None = None
    previous_label: str | None = None

    def flush() -> None:
        nonlocal current
        if not current:
            return
        text = " ".join("".join(u[0] for u in current).split())
        if text:
            segments.append(Segment(start=current[0][1], end=current[-1][2], text=text, speaker=current_label))
        current = []

    for unit in units:
        label = label_for(unit[3], previous_label)
        previous_label = label
        if current and (label != current_label
                        or unit[2] - current[0][1] > max_seconds or len(current) >= max_words):
            flush()
        current_label = label
        current.append(unit)
        if unit[0].strip().endswith(SENTENCE_END):
            flush()
    flush()
    return segments, labels
