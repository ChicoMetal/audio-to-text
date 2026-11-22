"""Clean up a raw Whisper transcript with a local Ollama model — without letting it invent anything.

How reliability is enforced:
  * Timestamps and speakers never go through the LLM. Every segment has an id; the model only
    returns `{id, text}` pairs, constrained to a JSON schema.
  * Each rewritten line is checked against the original (length and character similarity). A line
    that was summarised, translated, expanded or dropped is rejected and the raw Whisper text is
    kept (status "fallback").
  * Temperature 0 and a fixed seed, small chunks, and a read-only window of previous lines so
    names and terms stay consistent across chunks.
"""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Callable

from .transcript import Segment

DEFAULT_OLLAMA_MODEL = "qwen3.6:35b-a3b"
DEFAULT_OLLAMA_HOST = None  # None → the ollama client honours $OLLAMA_HOST, else localhost:11434

SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["id", "text"],
            },
        }
    },
    "required": ["lines"],
}

SYSTEM_PROMPT = """\
You are a meticulous transcript editor. You receive consecutive lines of an automatic speech-to-text \
transcript of a work meeting and must return a corrected version of each line.

Do:
- Fix words the speech recognizer got wrong, using the surrounding conversation, the meeting context and \
the glossary (names, product names, acronyms, technical terms) to decide the right word.
- Always spell glossary terms exactly as written there, including capitalisation.
- Fix punctuation, capitalisation and obvious grammar slips caused by transcription.
- Remove pure disfluencies: "um", "uh", "eh", "mm", and accidental stutters/repeated words.

Never:
- Add, infer or invent information. Never summarise, shorten, reorder or paraphrase.
- Translate. Keep each line in the language it was spoken in (lines may mix languages).
- Merge, split, drop or renumber lines. Return exactly one entry per input id, in the same order.
- Change numbers, dates, names or figures unless the glossary or context clearly shows they are misspelled.

If a line is already correct, or you are unsure, return it unchanged. The `speaker` field and \
`previous_lines` are context only: do not output them.
Respond with JSON only: {"lines": [{"id": <int>, "text": <string>}, ...]}"""


class RefineError(RuntimeError):
    pass


ChatFn = Callable[[list[dict]], str]


# ---- Ollama plumbing --------------------------------------------------------------------------
def make_chat(model: str, host: str | None = DEFAULT_OLLAMA_HOST, num_ctx: int = 8192,
              think: bool | None = False) -> ChatFn:
    """Chat function for Ollama.

    Uses schema-constrained JSON output when the model/runner supports it and degrades gracefully
    otherwise (some runners answer HTTP 501). `think`: False = no reasoning (default: ~20x faster and
    sticks closer to what was said), True = let reasoning models think first (measured: it paraphrases), None = the model's default.
    """
    import ollama

    client = ollama.Client(host=host)
    state = {"format": SCHEMA, "think": think}

    def chat(messages: list[dict]) -> str:
        while True:
            kwargs: dict = {"model": model, "messages": messages,
                            "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx}}
            if state["format"]:
                kwargs["format"] = state["format"]
            if state["think"] is not None:
                kwargs["think"] = state["think"]
            try:
                response = client.chat(**kwargs)
            except ollama.ResponseError as exc:
                if state["format"] and exc.status_code == 501:  # structured output unsupported
                    state["format"] = None
                    continue
                if state["think"] is not None and "think" in str(exc).lower():  # model can't toggle thinking
                    state["think"] = None
                    continue
                raise
            return response.message.content or ""

    return chat


def check_ollama(model: str, host: str | None = DEFAULT_OLLAMA_HOST) -> None:
    """Raise a RefineError with an actionable message if Ollama or the model is unavailable."""
    import ollama

    try:
        installed = [m.model for m in ollama.Client(host=host).list().models]
    except Exception as exc:
        raise RefineError(
            f"Cannot reach Ollama at {host or 'localhost:11434'} ({exc}). Start the Ollama app or run `ollama serve`."
        ) from exc
    wanted = model if ":" in model else f"{model}:latest"
    if wanted not in installed:
        raise RefineError(f"Model '{model}' is not installed. Run: ollama pull {model}")


# ---- chunking & validation --------------------------------------------------------------------
def chunk_segments(segments: list[Segment], max_chars: int = 3500, max_lines: int = 40) -> list[list[int]]:
    """Group segment indexes into chunks small enough for a local model to handle faithfully."""
    chunks: list[list[int]] = []
    current: list[int] = []
    size = 0
    for i, seg in enumerate(segments):
        if current and (size + len(seg.text) > max_chars or len(current) >= max_lines):
            chunks.append(current)
            current, size = [], 0
        current.append(i)
        size += len(seg.text)
    if current:
        chunks.append(current)
    return chunks


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())


def is_faithful(raw: str, new: str) -> bool:
    """True when `new` looks like a light edit of `raw` rather than a rewrite, summary or translation."""
    a, b = _norm(raw), _norm(new)
    if not b:
        return False
    if not a:
        return True
    if not 0.5 <= len(b) / len(a) <= 1.5 and max(len(a), len(b)) > 12:
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= (0.6 if len(a) >= 15 else 0.4)


def _build_messages(lines: list[dict], previous: list[dict], context: str, glossary: list[str]) -> list[dict]:
    payload = {
        "meeting_context": context or "(none provided)",
        "glossary": glossary,
        "previous_lines": previous,
        "lines": lines,
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def _parse(content: str) -> dict[int, str]:
    """Parse the model's JSON, tolerating code fences or stray text around it."""
    content = content.strip()
    start, end = content.find("{"), content.rfind("}")
    data = json.loads(content[start:end + 1] if start != -1 and end > start else content)
    return {int(item["id"]): str(item["text"]) for item in data["lines"]}


# ---- main entry point -------------------------------------------------------------------------
def refine_segments(
    segments: list[Segment],
    chat: ChatFn,
    context: str = "",
    glossary: list[str] | None = None,
    max_chars: int = 3500,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[Segment]:
    """Return new segments with cleaned text. Input segments are not modified."""
    glossary = glossary or []
    result = [Segment(**{**s.__dict__}) for s in segments]
    done = 0

    for chunk in chunk_segments(segments, max_chars=max_chars):
        lines = [{"id": i, "speaker": segments[i].speaker or "", "text": segments[i].text} for i in chunk]
        first = chunk[0]
        previous = [
            {"speaker": result[j].speaker or "", "text": result[j].text} for j in range(max(0, first - 3), first)
        ]
        messages = _build_messages(lines, previous, context, glossary)

        cleaned: dict[int, str] = {}
        for _attempt in range(2):
            try:
                cleaned = _parse(chat(messages))
                break
            except Exception:  # invalid JSON, connection hiccup... retry once, then fall back to raw
                cleaned = {}

        for i in chunk:
            seg = result[i]
            seg.raw_text = segments[i].text
            new = cleaned.get(i)
            if new is not None and is_faithful(seg.raw_text, new):
                seg.text, seg.status = new.strip(), "refined"
            else:
                seg.status = "fallback"
        done += len(chunk)
        if on_progress:
            on_progress(done, len(segments))

    return result
