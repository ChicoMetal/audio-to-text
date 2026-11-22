"""Personal dictionary: terms the speech recogniser keeps getting wrong ("calc" → "KalC").

The file is plain text, one entry per line:

    # comments start with '#'
    calc: KalC                 whenever "calc" is heard, write "KalC"
    calc, kalk, cow sea: KalC  several misheard variants for one term
    Kobie                      no colon: just a correct spelling to remember

Matching is whole-word and case-insensitive ("calc" matches "Calc" and "calc's", not "calculate");
the replacement is always written exactly as in the dictionary. Longer phrases win over shorter ones.

Replacements are deterministic (no AI involved) and run after Whisper and again after the Ollama
clean-up, so the language model cannot undo them. The correct spellings are also fed to Whisper
(as a prompt) and to the language model (as a glossary), which fixes some mistakes at the source.
"""

from __future__ import annotations

import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = "~/.config/audio-to-text/dictionary.txt"
MAX_TERM = 80


def default_path() -> Path:
    return Path(os.environ.get("A2T_DICTIONARY") or DEFAULT_PATH).expanduser()


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


@dataclass(frozen=True)
class Entry:
    heard: tuple[str, ...]
    correct: str
    line: int = 0


@dataclass(frozen=True)
class Issue:
    line: int
    message: str
    error: bool  # errors stop the dictionary from being saved from the UI; warnings don't


class Dictionary:
    def __init__(self, entries: list[Entry] | None = None, terms: list[str] | None = None,
                 issues: list[Issue] | None = None):
        self.entries = entries or []
        self.terms = terms or []
        self.issues = issues or []
        self._compiled: tuple[re.Pattern, dict[str, str]] | None = None

    # ---- loading ------------------------------------------------------------------------------
    @classmethod
    def parse(cls, text: str) -> "Dictionary":
        entries: list[Entry] = []
        terms: list[str] = []
        issues: list[Issue] = []
        defined: dict[str, int] = {}
        for number, raw in enumerate(text.splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                if len(line) > MAX_TERM:
                    issues.append(Issue(number, f"Term is longer than {MAX_TERM} characters.", True))
                else:
                    terms.append(line)
                continue
            left, _, right = line.partition(":")
            heard = tuple(dict.fromkeys(h.strip() for h in left.split(",") if h.strip()))
            correct = right.strip()
            if not heard:
                issues.append(Issue(number, "Nothing before ':' — write what it mishears, e.g.  calc: KalC", True))
            elif not correct:
                issues.append(Issue(number, f"Nothing after ':' — what should “{heard[0]}” be written as?", True))
            elif len(correct) > MAX_TERM or any(len(h) > MAX_TERM for h in heard):
                issues.append(Issue(number, f"Terms must be at most {MAX_TERM} characters.", True))
            else:
                for h in heard:
                    if _norm(h) in defined:
                        issues.append(Issue(number, f"“{h}” is already defined on line {defined[_norm(h)]}; this line wins.", False))
                    if len(h) <= 2 and h.isalnum():
                        issues.append(Issue(number, f"“{h}” is very short and may change unrelated words.", False))
                    defined[_norm(h)] = number
                entries.append(Entry(heard, correct, number))
        return cls(entries, terms, issues)

    @classmethod
    def load(cls, path: Path | None = None) -> "Dictionary":
        path = path or default_path()
        try:
            return cls.parse(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()

    # ---- using it -----------------------------------------------------------------------------
    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.error]

    def glossary(self) -> list[str]:
        """Correct spellings, to bias Whisper and guide the language model."""
        seen: dict[str, str] = {}
        for term in [e.correct for e in self.entries] + self.terms:
            seen.setdefault(term.lower(), term)
        return list(seen.values())

    def _compile(self) -> tuple[re.Pattern, dict[str, str]]:
        if self._compiled is None:
            mapping: dict[str, str] = {}
            for entry in self.entries:  # later lines override earlier ones
                for heard in entry.heard:
                    mapping[_norm(heard)] = entry.correct
            parts = sorted(mapping, key=len, reverse=True)  # longest phrase first
            body = "|".join(r"\s+".join(re.escape(w) for w in p.split()) for p in parts) or r"(?!)"
            self._compiled = (re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.IGNORECASE), mapping)
        return self._compiled

    def apply(self, text: str) -> tuple[str, Counter]:
        """Return the corrected text and a count of what changed, keyed by (heard, correct)."""
        pattern, mapping = self._compile()
        hits: Counter = Counter()

        def swap(match: re.Match) -> str:
            key = _norm(match.group(0))
            new = mapping[key]
            if new != match.group(0):
                hits[(key, new)] += 1
            return new

        return pattern.sub(swap, text), hits

    def apply_segments(self, segments) -> Counter:
        """Correct `text` (and the pre-clean-up `raw_text`) of transcript segments in place."""
        total: Counter = Counter()
        for seg in segments:
            seg.text, hits = self.apply(seg.text)
            total.update(hits)
            if seg.raw_text:
                seg.raw_text, _ = self.apply(seg.raw_text)
        return total

    def __bool__(self) -> bool:
        return bool(self.entries or self.terms)


def describe_hits(hits: Counter, limit: int = 6) -> str:
    """'calc → KalC ×4, kalk → KalC ×1' for messages."""
    parts = [f"{heard} → {correct} ×{n}" for (heard, correct), n in hits.most_common(limit)]
    more = len(hits) - limit
    return ", ".join(parts) + (f", +{more} more" if more > 0 else "")


# ---- editing the file's text (keeps the user's comments and ordering) -----------------------------
def add_entry(text: str, heard: list[str], correct: str) -> str:
    """Add `heard: correct`; if those exact variants already exist, update the line instead."""
    heard = [h.strip() for h in heard if h.strip()]
    if not heard or not correct.strip():
        raise ValueError("Both the misheard word and the correct term are required.")
    new_line = f"{', '.join(heard)}: {correct.strip()}"
    lines = text.splitlines()
    wanted = {_norm(h) for h in heard}
    for entry in Dictionary.parse(text).entries:
        if {_norm(h) for h in entry.heard} == wanted:
            lines[entry.line - 1] = new_line
            return "\n".join(lines) + "\n"
    return "\n".join([*lines, new_line]) + "\n"


def remove_entry(text: str, heard: str) -> tuple[str, bool]:
    """Remove `heard` from the dictionary text. Drops the line when it was the only variant."""
    key = _norm(heard)
    lines = text.splitlines()
    changed = False
    for entry in reversed(Dictionary.parse(text).entries):
        variants = [h for h in entry.heard if _norm(h) != key]
        if len(variants) == len(entry.heard):
            continue
        changed = True
        if variants:
            lines[entry.line - 1] = f"{', '.join(variants)}: {entry.correct}"
        else:
            del lines[entry.line - 1]
    return ("\n".join(lines) + "\n" if lines else ""), changed


def save(text: str, path: Path | None = None) -> Path:
    """Write the dictionary atomically (never leaves a half-written file)."""
    path = path or default_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = text.rstrip() + "\n" if text.strip() else ""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
    Path(tmp.name).replace(path)
    return path
