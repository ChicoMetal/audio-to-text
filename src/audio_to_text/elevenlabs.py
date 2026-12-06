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

import hashlib
import json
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
# Batch (recorded-audio) Scribe models, newest first. The realtime ones (scribe_v3_live, scribe_v2_realtime) only
# stream over a WebSocket and are rejected by this endpoint. If the first one is not available to the account the
# next is used (ElevenLabs' own error lists what is available).
DEFAULT_MODELS = ("scribe_v3", "scribe_v2")
DEFAULT_MODEL = DEFAULT_MODELS[0]
# USD per hour of audio. ElevenLabs bills speech-to-text by audio duration; rates vary by plan and model and I found
# no API that publishes them, so these are settings. scribe_v3 = $0.20/h (the figure you gave me, consistent with the
# dollar amounts ElevenLabs reports); other models have no built-in rate. Override with ELEVENLABS_PRICE_PER_HOUR.
DEFAULT_PRICES = {"scribe_v3": 0.20}
MODEL_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
GENERIC_ID = re.compile(r"^speaker_\d+$")           # per-recording labels, e.g. speaker_0
SENTENCE_END = ("." , "?", "!", "…", "。", "！", "？")
MAX_KEYTERMS = 1000                                  # API limits: <=1000 terms, <=50 chars, <=5 words each
KEYTERM_FORBIDDEN = set("<>{}[]\\")

_ISO3_TO_ISO1 = {"eng": "en", "spa": "es", "fra": "fr", "fre": "fr", "deu": "de", "ger": "de", "por": "pt",
                 "ita": "it", "nld": "nl", "dut": "nl", "zho": "zh", "chi": "zh", "jpn": "ja", "kor": "ko",
                 "rus": "ru", "ara": "ar", "hin": "hi"}


class ElevenLabsError(RuntimeError):
    """A problem with the ElevenLabs configuration or API call (message is safe to show: no secrets)."""


class ModelUnavailable(ElevenLabsError):
    """ElevenLabs refused the requested model. `available` is the list it reported (may be empty)."""

    def __init__(self, message: str, available: tuple[str, ...] = ()):
        super().__init__(message)
        self.available = available


# Models ElevenLabs said are available, per account (learned from its own "unsupported_model" error), so later
# uploads go straight to a model that works instead of being refused first. Keyed by a hash: never the key itself.
_AVAILABLE: dict[tuple[str, str], tuple[str, ...]] = {}


def _account_key(config: "Config") -> tuple[str, str]:
    return config.base_url, hashlib.sha256((config.api_key or "").encode()).hexdigest()[:12]


@dataclass(frozen=True)
class Voice:
    name: str
    id: str


@dataclass(frozen=True)
class Config:
    api_key: str | None = field(default=None, repr=False)  # never print the key
    models: tuple[str, ...] = DEFAULT_MODELS                      # in order of preference
    prices: tuple[tuple[str, float], ...] = tuple(DEFAULT_PRICES.items())   # (model, USD per hour)
    any_price: float | None = None                                # one rate for every model (ELEVENLABS_PRICE_PER_HOUR=0.20)
    base_url: str = DEFAULT_BASE_URL
    voices: tuple[Voice, ...] = ()
    use_speaker_library: bool = False
    keyterms: bool = False
    env_file: Path | None = None
    warnings: tuple[str, ...] = ()

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    @property
    def model(self) -> str:
        """The preferred model (the first in ELEVENLABS_STT_MODEL)."""
        return self.models[0]

    def price_per_hour(self, model: str | None) -> float | None:
        return dict(self.prices).get(model or "", self.any_price)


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


def parse_models(raw: str | None) -> tuple[list[str], list[str]]:
    """`scribe_v3,scribe_v2` → ordered preference list. Realtime-only models are refused (they can't take a file)."""
    models: list[str] = []
    warnings: list[str] = []
    for name in re.split(r"[,\s]+", (raw or "").strip().lower()):
        if not name:
            continue
        if not MODEL_NAME.match(name):
            warnings.append(f"ELEVENLABS_STT_MODEL: “{name}” is not a valid model id — ignored.")
        elif name.endswith(("_live", "_realtime")) or "realtime" in name:
            warnings.append(f"ELEVENLABS_STT_MODEL: {name} is a realtime (streaming) model and cannot transcribe a recording — ignored.")
        elif name not in models:
            models.append(name)
    if not models:
        if (raw or "").strip():
            warnings.append(f"ELEVENLABS_STT_MODEL has no usable model — using {', '.join(DEFAULT_MODELS)}.")
        models = list(DEFAULT_MODELS)
    return models, warnings


def parse_prices(raw: str | None) -> tuple[dict[str, float], float | None, list[str]]:
    """`scribe_v3:0.20,scribe_v2:0.22` (per model) or just `0.20` (every model), in USD per hour of audio."""
    explicit: dict[str, float] = {}
    single: float | None = None
    warnings: list[str] = []
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, value = item.rpartition(":")
        try:
            price = float(value)
            if not price > 0 or price != price or price == float("inf"):
                raise ValueError
        except ValueError:
            warnings.append(f"ELEVENLABS_PRICE_PER_HOUR: “{item}” is not a positive number (use  model:0.20  or  0.20 ) — ignored.")
            continue
        if sep and name.strip():
            explicit[name.strip().lower()] = price
        else:
            single = price
    return explicit, single, warnings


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
    models, model_warnings = parse_models(values.get("ELEVENLABS_STT_MODEL"))
    explicit, single, price_warnings = parse_prices(values.get("ELEVENLABS_PRICE_PER_HOUR"))
    prices = dict(explicit) if single is not None else {**DEFAULT_PRICES, **explicit}   # one rate for all → no built-ins
    return Config(
        api_key=(values.get("ELEVENLABS_API_KEY") or "").strip() or None,
        models=tuple(models),
        prices=tuple(prices.items()),
        any_price=single,
        base_url=base_url,
        voices=tuple(voices),
        use_speaker_library=_truthy(values.get("ELEVENLABS_USE_SPEAKER_LIBRARY")),
        keyterms=_truthy(values.get("ELEVENLABS_KEYTERMS")),
        env_file=env_file,
        warnings=tuple(warnings + model_warnings + price_warnings + voice_warnings),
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
    duration: float | None                # audio length ElevenLabs billed for
    words: list[RawWord]
    model: str | None = None              # the model that actually did the work
    credits: int | None = None            # credits charged for THIS request (response header `character-cost`)
    reported_cost: float | None = None    # dollars, as reported by ElevenLabs (header `fiat-cost-before-overages`)
    currency: str | None = None
    transcription_id: str | None = None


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


def _model_problem(response: httpx.Response) -> ModelUnavailable | None:
    """Is this error about the model (e.g. 400 `unsupported_model`)? ElevenLabs then lists the models it has."""
    if response.status_code not in (400, 403, 404, 422):
        return None
    try:
        detail = response.json().get("detail")
    except ValueError:
        return None
    text = json.dumps(detail) if not isinstance(detail, str) else detail
    if isinstance(detail, dict):
        about_model = detail.get("code") == "unsupported_model" or detail.get("status") == "invalid_model_id" \
            or detail.get("param") == "model_id"
        message = str(detail.get("message", ""))
    else:
        about_model, message = "model_id" in text, text
    if not about_model:
        return None
    listed = message.partition("Available models:")[2]
    return ModelUnavailable(message[:300], tuple(re.findall(r"'([A-Za-z0-9_.-]+)'", listed)))


def _usage(headers: httpx.Headers) -> dict:
    """What this request cost, as reported by ElevenLabs in its response headers."""
    def number(name: str) -> float | None:
        try:
            return float(headers.get(name, ""))
        except ValueError:
            return None

    credits = number("character-cost")
    return {"credits": int(round(credits)) if credits is not None else None,
            "reported_cost": number("fiat-cost-before-overages"),
            "currency": (headers.get("fiat-currency") or "").lower() or None,
            "transcription_id": headers.get("transcription-id")}


def _post(config: Config, audio: Path, fields: dict, client: httpx.Client | None) -> tuple[dict, dict]:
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
        problem = _model_problem(response)
        if problem:
            raise problem
        raise ElevenLabsError(_explain(response, config.api_key))
    try:
        return response.json(), _usage(response.headers)
    except ValueError as exc:
        raise ElevenLabsError("ElevenLabs returned an unreadable response.") from exc


def estimate_cost(config: Config, model: str | None, seconds: float | None) -> tuple[float | None, float | None]:
    """(estimated dollars, rate per hour) = audio duration × the configured rate for that model, if there is one.

    Excludes optional surcharges ElevenLabs applies (e.g. key terms +20%); the credits figure includes them.
    """
    rate = config.price_per_hour(model)
    if rate is None or not seconds:
        return None, rate
    return seconds / 3600.0 * rate, rate


def format_money(amount: float | None, currency: str | None = "usd") -> str:
    if amount is None:
        return ""
    symbol = "$" if (currency or "usd") == "usd" else f"{(currency or '').upper()} "
    if amount >= 0.01:
        return f"{symbol}{amount:,.2f}"
    return f"{symbol}{amount:.4f}" if amount >= 0.0001 else f"<{symbol}0.0001"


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

    def attempt(model: str) -> tuple[dict, dict]:
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="elevenlabs")
        future = pool.submit(_post, config, audio, {**fields, "model_id": model}, client)
        started = time.monotonic()
        estimate = (duration_hint or 60.0) * 0.3 + 5.0        # rough: ElevenLabs documents ~0.3x real time
        try:
            while True:
                try:
                    result = future.result(timeout=0.5)
                    break
                except FutureTimeout:
                    if on_wait:
                        on_wait(time.monotonic() - started, estimate)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown(wait=False)
        return result

    # Use the first model in ELEVENLABS_STT_MODEL that this account can use ("Scribe v3 if available").
    key = _account_key(config)
    order = [m for m in config.models if m in _AVAILABLE.get(key, config.models)]
    tried: list[str] = []
    reason = ""
    while True:
        if not order:
            offered = _AVAILABLE.get(key, ())
            raise ElevenLabsError(
                f"None of the models in ELEVENLABS_STT_MODEL ({', '.join(config.models)}) is available."
                + (f" ElevenLabs offers: {', '.join(offered)}." if offered else (f" ElevenLabs said: {reason}" if reason else ""))
                + " Change ELEVENLABS_STT_MODEL in your .env.")
        model = order[0]
        try:
            payload, usage = attempt(model)
            break
        except ModelUnavailable as exc:
            tried.append(model)
            reason = str(exc)
            if exc.available:
                _AVAILABLE[key] = exc.available
            order = [m for m in order if m not in tried and (not exc.available or m in exc.available)]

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
        model=model,
        credits=usage["credits"],
        reported_cost=usage["reported_cost"],
        currency=usage["currency"],
        transcription_id=usage["transcription_id"] or payload.get("transcription_id"),
    )


def summarize_usage(config: Config, per_track: dict[str, dict]) -> dict:
    """Combine what each upload cost.

    Credits are exactly what ElevenLabs reported. The dollar figure is audio duration × your configured rate
    ("calculated"); if there is no rate for the model, ElevenLabs' own dollar figure ("reported") is used.
    """
    credit_values = [u["credits"] for u in per_track.values()]
    credits = sum(c for c in credit_values if c is not None) if any(c is not None for c in credit_values) else None
    seconds = sum(u["seconds"] or 0.0 for u in per_track.values())

    calculated: float | None = 0.0
    for u in per_track.values():
        cost, _ = estimate_cost(config, u["model"], u["seconds"])
        calculated = None if (cost is None or calculated is None) else calculated + cost
    reported_values = [u["reported_cost"] for u in per_track.values()]
    reported = sum(reported_values) if reported_values and all(r is not None for r in reported_values) else None

    if calculated is not None and per_track:
        cost, source, currency = calculated, "calculated", "usd"
    elif reported is not None:
        cost, source, currency = reported, "reported", next((u["currency"] for u in per_track.values() if u["currency"]), "usd")
    else:
        cost, source, currency = None, None, None
    rates = {config.price_per_hour(u["model"]) for u in per_track.values()}
    return {
        "credits": credits,
        "seconds": round(seconds, 1),
        "cost": round(cost, 6) if cost is not None else None,
        "cost_source": source,
        "currency": currency,
        "rate_per_hour": rates.pop() if len(rates) == 1 else None,
        "reported_cost": round(reported, 6) if reported is not None else None,
        "per_track": {t: {"credits": u["credits"], "seconds": round(u["seconds"] or 0.0, 1), "model": u["model"]}
                      for t, u in per_track.items()},
        "transcription_ids": [u["transcription_id"] for u in per_track.values() if u["transcription_id"]],
    }


def describe_usage(usage: dict | None) -> str:
    """One line for the transcript header and the command line."""
    if not usage:
        return ""
    credits, cost = usage.get("credits"), usage.get("cost")
    if credits is None and cost is None:
        return "ElevenLabs did not report what this cost."
    parts = [f"{credits:,} credit{'' if credits == 1 else 's'}" if credits is not None else None,
             f"≈ {format_money(cost, usage.get('currency'))}" if cost is not None else None]
    return "ElevenLabs charged " + " · ".join(p for p in parts if p)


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
