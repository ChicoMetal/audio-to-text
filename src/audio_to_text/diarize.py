"""Speaker diarization ("who spoke when") with sherpa-onnx — local, no PyTorch, no account/token.

Pipeline: pyannote segmentation-3.0 finds speech regions and speaker changes, NVIDIA NeMo TitaNet-small
embeds each region, and clustering groups the regions per speaker. Models are small (~47 MB) and
downloaded once into ~/.cache/audio-to-text/models.

Embedding model and threshold were chosen by sweeping 3 models x several thresholds on real
recordings with known speaker counts (4, 2, 2, 2): TitaNet was correct on all of them for every
threshold from 0.80 to 0.90, so 0.85 sits in the middle of a stable range.
"""

from __future__ import annotations

import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .helper import CACHE_DIR
from .transcript import Segment, Word

MODELS_DIR = CACHE_DIR / "models"
_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEGMENTATION_URL = f"{_RELEASES}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
EMBEDDING_URL = f"{_RELEASES}/speaker-recongition-models/nemo_en_titanet_small.onnx"  # sic: upstream typo
SEGMENTATION_MODEL = MODELS_DIR / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
EMBEDDING_MODEL = MODELS_DIR / "nemo_en_titanet_small.onnx"

CLUSTER_THRESHOLD = 0.85  # lower → more speakers, higher → fewer (stable between 0.80 and 0.90)


@dataclass
class Turn:
    start: float
    end: float
    speaker: int


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - fixed https URLs above
            while chunk := response.read(1 << 20):
                tmp.write(chunk)
    Path(tmp.name).replace(dest)


def ensure_models() -> None:
    if not SEGMENTATION_MODEL.exists():
        archive = MODELS_DIR / "segmentation.tar.bz2"
        _download(SEGMENTATION_URL, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(MODELS_DIR, filter="data")  # "data" filter refuses unsafe paths/links
        archive.unlink()
    if not EMBEDDING_MODEL.exists():
        _download(EMBEDDING_URL, EMBEDDING_MODEL)


def diarize(
    audio: Path,
    num_speakers: int | None = None,
    on_progress: Callable[[float, float], None] | None = None,
) -> list[Turn]:
    """Return speaker turns for an audio file (any format PyAV can decode)."""
    import sherpa_onnx
    from faster_whisper.audio import decode_audio

    ensure_models()
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(SEGMENTATION_MODEL))),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(EMBEDDING_MODEL)),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_speakers or -1, threshold=CLUSTER_THRESHOLD),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("Invalid speaker diarization configuration (are the models downloaded?)")
    engine = sherpa_onnx.OfflineSpeakerDiarization(config)

    samples = decode_audio(str(audio), sampling_rate=engine.sample_rate).astype(np.float32)

    stop_reason: BaseException | None = None

    def callback(done: int, total: int, _arg=None) -> int:
        nonlocal stop_reason
        try:
            if on_progress:
                on_progress(done, total)
        except BaseException as exc:  # e.g. the user cancelled: stop the engine, then re-raise below
            stop_reason = exc
            return 1  # non-zero tells sherpa-onnx to stop
        return 0

    result = engine.process(samples, callback=callback).sort_by_start_time()
    if stop_reason:
        raise stop_reason
    return [Turn(r.start, r.end, r.speaker) for r in result]


# ---- assigning speakers to transcript text -----------------------------------------------------
def _speaker_for(word: Word, turns: list[Turn], max_gap: float = 1.0) -> int | None:
    """Turn overlapping the word the most; else the nearest turn within `max_gap` seconds."""
    best, best_overlap = None, 0.0
    nearest, nearest_gap = None, max_gap
    for t in turns:
        overlap = min(word.end, t.end) - max(word.start, t.start)
        if overlap > best_overlap:
            best, best_overlap = t.speaker, overlap
        elif best is None:
            gap = max(t.start - word.end, word.start - t.end, 0.0)
            if gap < nearest_gap:
                nearest, nearest_gap = t.speaker, gap
    return best if best is not None else nearest


def assign_speakers(segments: list[Segment], turns: list[Turn], prefix: str = "Speaker",
                    min_run_words: int = 3) -> list[Segment]:
    """Label segments with diarization speakers, splitting a segment wherever the speaker changes.

    Works on word timestamps. A short burst of words inside one speaker's talk (a diarization
    flicker) is absorbed into that speaker; short interjections between *different* speakers
    ("yeah", "right") are kept as their own line.
    Speakers are named "<prefix> 1", "<prefix> 2"... in order of first appearance.
    """
    out: list[Segment] = []
    for seg in segments:
        near = [t for t in turns if t.end >= seg.start - 1.0 and t.start <= seg.end + 1.0]
        if not seg.words:  # no word timing: whole-segment majority vote
            probe = Word(seg.start, seg.end, seg.text)
            out.append(Segment(seg.start, seg.end, seg.text, speaker=_speaker_for(probe, near), words=[]))
            continue

        labels = [_speaker_for(w, near) for w in seg.words]
        for i, label in enumerate(labels):  # words outside every turn inherit from the previous word
            if label is None:
                labels[i] = labels[i - 1] if i else next((x for x in labels if x is not None), None)

        runs: list[list] = []  # [label, first_index, last_index]
        for i, label in enumerate(labels):
            if runs and runs[-1][0] == label:
                runs[-1][2] = i
            else:
                runs.append([label, i, i])
        for k in range(1, len(runs) - 1):  # absorb flickers: A [b b] A → A A A
            label, first, last = runs[k]
            if last - first + 1 < min_run_words and runs[k - 1][0] == runs[k + 1][0]:
                runs[k][0] = runs[k - 1][0]
        merged: list[list] = []
        for run in runs:
            if merged and merged[-1][0] == run[0]:
                merged[-1][2] = run[2]
            else:
                merged.append(run)

        for label, first, last in merged:
            words = seg.words[first:last + 1]
            text = "".join(w.text for w in words).strip()
            if text:
                out.append(Segment(words[0].start, words[-1].end, text, speaker=label, words=words))

    order: dict[int, int] = {}
    for seg in sorted(out, key=lambda s: s.start):
        if seg.speaker is not None and seg.speaker not in order:
            order[seg.speaker] = len(order)
    for seg in out:
        seg.speaker = f"{prefix} {order[seg.speaker] + 1}" if seg.speaker is not None else None
    return out
