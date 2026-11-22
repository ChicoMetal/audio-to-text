"""Speech-to-text with faster-whisper, tuned to avoid the usual meeting-audio hallucinations."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from .transcript import Segment, Word, collapse_repeats

DEFAULT_WHISPER_MODEL = "large-v3-turbo"
MAX_PROMPT_CHARS = 600  # Whisper only uses ~224 tokens of prompt


def build_prompt(glossary: list[str], prompt: str | None) -> str | None:
    """Biases Whisper towards names/acronyms spelled the way you want them."""
    parts = []
    if prompt and prompt.strip():
        # End with sentence punctuation: Whisper imitates the prompt's style, and an unpunctuated prompt
        # ("Weekly sync") measurably makes it write run-on sentences full of commas.
        context = prompt.strip()
        parts.append(context if context[-1] in ".!?…。" else context + ".")
    if glossary:
        parts.append("Glossary: " + ", ".join(glossary) + ".")
    text = " ".join(parts)
    if len(text) > MAX_PROMPT_CHARS:  # cut between terms, not in the middle of one
        head = text[:MAX_PROMPT_CHARS]
        text = (head.rsplit(",", 1)[0] + ".") if "," in head else head
    return text or None


class Transcriber:
    def __init__(self, model: str = DEFAULT_WHISPER_MODEL, device: str = "cpu"):
        self.model_name, self.device = model, device
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # heavy import, keep it lazy

            # "cpu" + int8 is the proven path. "mps" is CTranslate2's experimental Apple-GPU backend.
            compute_type = "int8" if self.device == "cpu" else "default"
            self._model = WhisperModel(self.model_name, device=self.device, compute_type=compute_type)
        return self._model

    def transcribe(
        self,
        audio: Path,
        language: str | None = None,
        prompt: str | None = None,
        on_progress: Callable[[float, float], None] | None = None,
    ) -> tuple[list[Segment], dict]:
        model = self._load()
        raw_segments, info = model.transcribe(
            str(audio),
            language=language,
            task="transcribe",
            beam_size=5,
            vad_filter=True,                       # skip silence: main source of hallucinations
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,      # prevents repetition loops snowballing
            temperature=[0.0, 0.2, 0.4],           # only fall back to sampling when decoding fails
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            initial_prompt=prompt,
            word_timestamps=True,                  # lets us split text exactly at speaker changes
        )

        segments: list[Segment] = []
        for seg in raw_segments:
            text = seg.text.strip()
            if text and not (seg.no_speech_prob > 0.8 and seg.avg_logprob < -1.0):
                words = [Word(w.start, w.end, w.word) for w in seg.words or []]
                segments.append(Segment(start=seg.start, end=seg.end, text=text, words=words))
            if on_progress:
                on_progress(seg.end, info.duration)

        meta = {
            "language": info.language,
            "language_probability": round(info.language_probability, 3),
            "duration": round(info.duration, 1),
        }
        return collapse_repeats(segments), meta
