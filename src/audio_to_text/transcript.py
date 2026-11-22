"""Transcript data model, merging of tracks, echo removal and Markdown rendering."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path


@dataclass
class Word:
    start: float
    end: float
    text: str  # Whisper words carry their own leading space


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None
    raw_text: str | None = None  # Whisper's original text once refined
    status: str = "raw"  # raw | refined | fallback (LLM output rejected, raw text kept)
    words: list[Word] = field(default_factory=list, repr=False)  # transient, only used for diarization

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("words")
        d["start"], d["end"] = round(self.start, 2), round(self.end, 2)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Segment":
        return cls(**{k: d.get(k) for k in ("start", "end", "text", "speaker", "raw_text")},
                   status=d.get("status", "raw"))


def format_ts(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", "", text.lower()).split()


def drop_echo(segments: list[Segment], echo_speaker: str, tolerance: float = 2.0,
              threshold: float = 0.6) -> tuple[list[Segment], int]:
    """Remove mic segments that are just the speakers' sound leaking into the microphone.

    A mic segment is dropped when another speaker's segment overlaps it in time and has
    near-identical text. Wearing headphones avoids the problem altogether.
    """
    others = [s for s in segments if s.speaker != echo_speaker]
    kept: list[Segment] = []
    dropped = 0
    for seg in segments:
        if seg.speaker == echo_speaker:
            words = _words(seg.text)
            if words and any(
                o.start - tolerance < seg.end and seg.start - tolerance < o.end
                and SequenceMatcher(None, words, _words(o.text)).ratio() >= threshold
                for o in others
            ):
                dropped += 1
                continue
        kept.append(seg)
    return kept, dropped


def collapse_repeats(segments: list[Segment], max_repeats: int = 2) -> list[Segment]:
    """Whisper sometimes loops on one phrase; keep at most `max_repeats` consecutive copies."""
    out: list[Segment] = []
    run = 0
    for seg in segments:
        same = bool(out) and _words(out[-1].text) == _words(seg.text) and out[-1].speaker == seg.speaker
        run = run + 1 if same else 1
        if run <= max_repeats:
            out.append(seg)
    return out


def render_markdown(segments: list[Segment], title: str, info: list[str], merge_gap: float = 10.0) -> str:
    """Readable transcript. Consecutive segments of one speaker are joined into a paragraph."""
    lines = [f"# {title}", ""]
    lines += [f"- {item}" for item in info]
    lines += ["", "---", ""]

    paragraphs: list[tuple[float, str | None, list[str], float]] = []  # start, speaker, texts, end
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        if paragraphs and paragraphs[-1][1] == seg.speaker and seg.start - paragraphs[-1][3] <= merge_gap:
            paragraphs[-1][2].append(text)
            paragraphs[-1] = (paragraphs[-1][0], seg.speaker, paragraphs[-1][2], seg.end)
        else:
            paragraphs.append((seg.start, seg.speaker, [text], seg.end))

    for start, speaker, texts, _ in paragraphs:
        label = f"**[{format_ts(start)}] {speaker}:**" if speaker else f"**[{format_ts(start)}]**"
        lines.append(f"{label} {' '.join(texts)}")
        lines.append("")
    return "\n".join(lines)


def save_json(path: Path, segments: list[Segment], meta: dict) -> None:
    payload = {"meta": meta, "segments": [s.to_dict() for s in segments]}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def load_json(path: Path) -> tuple[list[Segment], dict]:
    payload = json.loads(path.read_text())
    return [Segment.from_dict(d) for d in payload["segments"]], payload.get("meta", {})
