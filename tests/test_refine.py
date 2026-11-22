import json

from audio_to_text.refine import chunk_segments, is_faithful, refine_segments
from audio_to_text.transcript import Segment


def segs(*texts):
    return [Segment(start=i * 5.0, end=i * 5.0 + 4, text=t, speaker="Me" if i % 2 else "Remote")
            for i, t in enumerate(texts)]


def fake_chat(edits: dict[int, str]):
    """A chat function that returns the input lines with some texts replaced."""
    def chat(messages):
        lines = json.loads(messages[1]["content"])["lines"]
        return json.dumps({"lines": [{"id": l["id"], "text": edits.get(l["id"], l["text"])} for l in lines]})
    return chat


def test_chunking_respects_limits():
    chunks = chunk_segments(segs(*["x" * 100] * 10), max_chars=250)
    assert [len(c) for c in chunks] == [2, 2, 2, 2, 2]
    assert [i for c in chunks for i in c] == list(range(10))


def test_faithfulness_accepts_light_edits_and_rejects_rewrites():
    assert is_faithful("so uh we deploy to cuber netes on tuesday", "So we deploy to Kubernetes on Tuesday.")
    assert not is_faithful("we deploy on tuesday", "The team will deploy on Tuesday and everyone agreed it was a great plan.")
    assert not is_faithful("we deploy to production on tuesday afternoon", "Deploy Tuesday.")  # summarised
    assert not is_faithful("vamos a desplegar el martes por la tarde", "We are going to deploy on Tuesday afternoon.")
    assert not is_faithful("anything", "")


def test_refine_keeps_timestamps_and_speakers_and_marks_status():
    raw = segs("so uh we deploy to cuber netes", "ok sounds good")
    out = refine_segments(raw, fake_chat({0: "So we deploy to Kubernetes."}))
    assert [s.text for s in out] == ["So we deploy to Kubernetes.", "ok sounds good"]
    assert [s.status for s in out] == ["refined", "refined"]
    assert [(s.start, s.end, s.speaker) for s in out] == [(s.start, s.end, s.speaker) for s in raw]
    assert out[0].raw_text == "so uh we deploy to cuber netes"
    assert raw[0].text == "so uh we deploy to cuber netes"  # input untouched


def test_unfaithful_line_falls_back_to_raw():
    raw = segs("we ship the release on friday afternoon")
    out = refine_segments(raw, fake_chat({0: "Release Friday."}))
    assert out[0].text == raw[0].text and out[0].status == "fallback"


def test_missing_ids_and_broken_json_fall_back():
    raw = segs("first line of the meeting here", "second line of the meeting here")

    def drops_second(messages):
        return json.dumps({"lines": [{"id": 0, "text": "First line of the meeting here."}]})

    out = refine_segments(raw, drops_second)
    assert [s.status for s in out] == ["refined", "fallback"]

    out = refine_segments(raw, lambda m: "not json at all")
    assert [s.status for s in out] == ["fallback", "fallback"]
    assert [s.text for s in out] == [s.text for s in raw]


def test_glossary_and_context_reach_the_model():
    seen = {}

    def chat(messages):
        seen.update(json.loads(messages[1]["content"]))
        return json.dumps({"lines": []})

    refine_segments(segs("hello"), chat, context="Loyalty platform sync", glossary=["Kobie", "SKU"])
    assert seen["meeting_context"] == "Loyalty platform sync" and seen["glossary"] == ["Kobie", "SKU"]


def test_parse_tolerates_code_fences_and_extra_text():
    from audio_to_text.refine import _parse

    assert _parse('```json\n{"lines": [{"id": 3, "text": "Hi."}]}\n```') == {3: "Hi."}
    assert _parse('Here you go: {"lines": [{"id": 1, "text": "A"}]} done') == {1: "A"}
