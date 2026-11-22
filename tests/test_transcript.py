import numpy as np
import soundfile as sf

from audio_to_text.audio import mix_tracks, peak_level
from audio_to_text.pipeline import read_glossary
from audio_to_text.session import Session, resolve_target
from audio_to_text.transcribe import build_prompt
from audio_to_text.transcript import Segment, collapse_repeats, drop_echo, format_ts, render_markdown


def test_format_ts():
    assert format_ts(0) == "00:00:00" and format_ts(3725.9) == "01:02:05"


def test_drop_echo_removes_only_matching_overlapping_mic_segments():
    segments = [
        Segment(10, 14, "we should move the launch to next quarter", "Remote"),
        Segment(10.3, 14.2, "we should move the launch to next quarter", "Me"),  # echo of the speakers
        Segment(15, 17, "agreed, let's do that", "Me"),                           # genuine
        Segment(40, 43, "we should move the launch to next quarter", "Me"),       # same words, no overlap
    ]
    kept, dropped = drop_echo(segments, echo_speaker="Me")
    assert dropped == 1
    assert [s.start for s in kept] == [10, 15, 40]


def test_collapse_repeats():
    loop = [Segment(i, i + 1, "Thank you.", "Me") for i in range(6)] + [Segment(7, 8, "Different.", "Me")]
    assert [s.text for s in collapse_repeats(loop)] == ["Thank you.", "Thank you.", "Different."]


def test_render_markdown_merges_same_speaker_paragraphs():
    md = render_markdown(
        [Segment(0, 3, "Hello.", "Me"), Segment(4, 6, "Welcome.", "Me"), Segment(8, 9, "Hi!", "Remote"),
         Segment(60, 62, "Later.", "Me")],
        "Title", ["Language: en"])
    assert "**[00:00:00] Me:** Hello. Welcome." in md
    assert "**[00:00:08] Remote:** Hi!" in md
    assert "**[00:01:00] Me:** Later." in md


def test_glossary_and_prompt(tmp_path):
    f = tmp_path / "g.txt"
    f.write_text("# names\nKobie\n\nSKU\n")
    assert read_glossary(f) == ["Kobie", "SKU"]
    assert build_prompt(["Kobie", "SKU"], "Loyalty sync") == "Loyalty sync. Glossary: Kobie, SKU."
    assert build_prompt([], "Already punctuated!") == "Already punctuated!"       # no double punctuation
    assert build_prompt([], None) is None


def test_mix_tracks_applies_offsets_and_clips(tmp_path):
    sf.write(tmp_path / "a.wav", np.full(16000, 20000, dtype=np.int16), 16000, subtype="PCM_16")
    sf.write(tmp_path / "b.wav", np.full(16000, 20000, dtype=np.int16), 16000, subtype="PCM_16")
    mix_tracks([(tmp_path / "a.wav", 0.0), (tmp_path / "b.wav", 0.5)], tmp_path / "m.wav")
    data, rate = sf.read(tmp_path / "m.wav", dtype="int16")
    assert rate == 16000 and len(data) == 24000
    assert data[0] == 20000 and data[12000] == 32767 and data[-1] == 20000  # overlap is clipped
    assert peak_level(tmp_path / "m.wav") > 0.99


def test_session_resolution(tmp_path):
    audio = tmp_path / "standup.m4a"
    audio.write_bytes(b"x")
    root = tmp_path / "rec"
    root.mkdir()
    imported = resolve_target(str(audio), root)
    assert imported.tracks["audio"]["file"] == str(audio)
    assert imported.track_path("audio") == audio
    assert resolve_target(None, root).dir == imported.dir  # "latest"
    assert resolve_target(str(imported.dir), root).dir == imported.dir
    assert isinstance(Session.create(root, "weekly sync"), Session)
