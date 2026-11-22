from audio_to_text.diarize import Turn, assign_speakers
from audio_to_text.pipeline import rename_speakers, talk_time
from audio_to_text.session import Session
from audio_to_text.transcript import Segment, Word, load_json, save_json


def seg_from(text: str, start: float = 0.0, step: float = 0.5) -> Segment:
    """Segment with evenly spaced word timestamps (words carry a leading space like Whisper's)."""
    words = [Word(start + i * step, start + (i + 1) * step - 0.05, ("" if i == 0 else " ") + w)
             for i, w in enumerate(text.split())]
    return Segment(words[0].start, words[-1].end, text, words=words)


def test_segment_is_split_where_the_speaker_changes():
    seg = seg_from("thanks for joining everyone I have a question about the release")  # 11 words, 0..5.5s
    turns = [Turn(0, 2.5, 7), Turn(2.5, 6.0, 3)]  # raw ids are arbitrary
    out = assign_speakers([seg], turns)
    assert [(s.speaker, s.text) for s in out] == [
        ("Speaker 1", "thanks for joining everyone I"),
        ("Speaker 2", "have a question about the release"),
    ]
    assert out[0].end <= out[1].start


def test_prefix_and_order_of_first_appearance():
    a, b = seg_from("first words here", 0), seg_from("then someone else", 10)
    out = assign_speakers([a, b], [Turn(0, 3, 9), Turn(10, 13, 2)], prefix="Voice")
    assert [s.speaker for s in out] == ["Voice 1", "Voice 2"]


def test_diarization_flicker_is_absorbed_but_real_interjection_is_kept():
    # one speaker, a 1-word flicker in the middle → stays a single segment
    seg = seg_from("we should move the launch to next quarter")
    out = assign_speakers([seg], [Turn(0, 1.4, 0), Turn(1.5, 2.0, 1), Turn(2.0, 5, 0)])
    assert len(out) == 1 and out[0].speaker == "Speaker 1" and out[0].text == seg.text
    # a short interjection that sits between two *different* speakers is kept
    seg = seg_from("agreed yeah okay then")
    out = assign_speakers([seg], [Turn(0, 1.0, 0), Turn(1.0, 1.5, 1), Turn(1.5, 3, 2)])
    assert [(s.speaker, s.text) for s in out] == [("Speaker 1", "agreed yeah"), ("Speaker 2", "okay"),
                                                   ("Speaker 3", "then")]


def test_words_outside_any_turn_inherit_nearby_speaker():
    seg = seg_from("hello there everyone")
    out = assign_speakers([seg], [Turn(0, 0.9, 0)])  # last words are past the turn, within 1 s
    assert len(out) == 1 and out[0].speaker == "Speaker 1"


def test_rename_speakers_updates_json_and_markdown(tmp_path):
    session = Session.create(tmp_path, "t")
    segs = [Segment(0, 2, "Hello.", "Speaker 1"), Segment(3, 5, "Hi.", "Speaker 2"), Segment(6, 7, "Ok.", "Me")]
    meta = {"title": "T", "tracks": ["system"], "speakers": ["Me", "Speaker 1"]}
    save_json(session.raw_json, segs, meta)
    rename_speakers(session, {"Speaker 1": "Maria"})
    loaded, new_meta = load_json(session.raw_json)
    assert [s.speaker for s in loaded] == ["Maria", "Speaker 2", "Me"]
    assert "Maria" in new_meta["speakers"]
    assert "**[00:00:00] Maria:** Hello." in session.raw_md.read_text()


def test_talk_time():
    segs = [Segment(0, 10, "a", "A"), Segment(10, 14, "b", "B"), Segment(14, 20, "c", "A")]
    assert talk_time(segs) == {"A": 16.0, "B": 4.0}
