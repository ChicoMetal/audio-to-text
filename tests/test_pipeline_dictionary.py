import json

import numpy as np
import soundfile as sf

from audio_to_text import pipeline
from audio_to_text.dictionary import Dictionary
from audio_to_text.session import Session
from audio_to_text.transcript import Segment, load_json, save_json


class FakeTranscriber:
    prompts: list = []

    def __init__(self, model, device="cpu"):
        pass

    def transcribe(self, audio, language=None, prompt=None, on_progress=None):
        FakeTranscriber.prompts.append(prompt)
        return [Segment(0, 2, "the calc is slow today"), Segment(2, 4, "ask cow sea about the calc")], \
            {"language": "en", "language_probability": 0.99, "duration": 4.0}


def make_session(tmp_path) -> Session:
    s = Session.create(tmp_path, "t")
    sf.write(s.dir / "system.wav", np.zeros(8000, dtype=np.int16) + 1000, 16000)
    s.meta["tracks"]["system"] = {"file": "system.wav", "offset": 0.0, "peak": 0.5}
    s.save_meta()
    return s


def test_transcribe_applies_dictionary_and_biases_whisper(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "Transcriber", FakeTranscriber)
    d = Dictionary.parse("calc: KalC\ncow sea: KowC\nKobie")
    s = make_session(tmp_path)
    segs, meta = pipeline.transcribe_session(s, "tiny", diarize=False, dictionary=d, glossary=["Extra"])
    assert [x.text for x in segs] == ["the KalC is slow today", "ask KowC about the KalC"]
    assert meta["dictionary_replacements"] == 3
    assert "KalC" in s.raw_md.read_text() and "Dictionary: 3 term replacements" in s.raw_md.read_text()
    prompt = FakeTranscriber.prompts[-1]
    assert "KalC" in prompt and "Kobie" in prompt and "Extra" in prompt           # terms reach Whisper
    assert prompt.index("KalC") < prompt.index("Extra")                           # dictionary terms come first


def test_llm_cannot_undo_dictionary_and_model_sees_corrected_text(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "Transcriber", FakeTranscriber)
    s = make_session(tmp_path)
    pipeline.transcribe_session(s, "tiny", diarize=False, dictionary=Dictionary.parse("calc: KalC"))

    seen = {}

    def hostile_chat(messages):  # a model that "helpfully" rewrites KalC back to Calc
        payload = json.loads(messages[1]["content"])
        seen.update(payload)
        return json.dumps({"lines": [{"id": l["id"], "text": l["text"].replace("KalC", "Calc")} for l in payload["lines"]]})

    monkeypatch.setattr(pipeline.refine_mod, "check_ollama", lambda *a, **k: None)
    monkeypatch.setattr(pipeline.refine_mod, "make_chat", lambda *a, **k: hostile_chat)
    refined, meta = pipeline.refine_session(s, "m", None, dictionary=Dictionary.parse("calc: KalC\nKobie"))

    assert all("Calc" not in r.text and "KalC" in r.text for r in refined)         # fixed again after the model
    assert [l["text"] for l in seen["lines"]][0] == "the KalC is slow today"        # the model saw corrected text
    assert "KalC" in seen["glossary"] and "Kobie" in seen["glossary"]
    assert meta["dictionary_replacements"] >= 2


def test_dictionary_added_later_is_picked_up_by_refine(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "Transcriber", FakeTranscriber)
    s = make_session(tmp_path)
    pipeline.transcribe_session(s, "tiny", diarize=False, dictionary=Dictionary())    # processed with no dictionary
    monkeypatch.setattr(pipeline.refine_mod, "check_ollama", lambda *a, **k: None)
    monkeypatch.setattr(pipeline.refine_mod, "make_chat", lambda *a, **k: (lambda m: json.dumps(
        {"lines": [{"id": l["id"], "text": l["text"]} for l in json.loads(m[1]["content"])["lines"]]})))
    refined, _ = pipeline.refine_session(s, "m", None, dictionary=Dictionary.parse("cow sea: KowC"))
    assert refined[1].text == "ask KowC about the calc" and refined[1].raw_text == "ask KowC about the calc"


def test_apply_to_existing_session_updates_both_transcripts(tmp_path):
    s = make_session(tmp_path)
    segs = [Segment(0, 2, "the calc works", "Me", raw_text="the calc works uh", status="refined")]
    meta = {"title": "T", "tracks": ["system"], "speakers": ["Me"]}
    save_json(s.raw_json, [Segment(0, 2, "the calc works uh", "Me")], meta)
    save_json(s.final_json, segs, meta)
    hits = pipeline.apply_dictionary_to_session(s, Dictionary.parse("calc: KalC"))
    assert dict(hits) == {("calc", "KalC"): 1}
    raw, _ = load_json(s.raw_json)
    final, final_meta = load_json(s.final_json)
    assert raw[0].text == "the KalC works uh" and final[0].text == "the KalC works" and final[0].raw_text == "the KalC works uh"
    assert "KalC" in s.final_md.read_text() and final_meta["dictionary_replacements"] == 1
    # idempotent: nothing left to change the second time
    assert not pipeline.apply_dictionary_to_session(s, Dictionary.parse("calc: KalC"))
    assert load_json(s.final_json)[1]["dictionary_replacements"] == 1


def test_prompt_is_cut_between_terms():
    from audio_to_text.transcribe import MAX_PROMPT_CHARS, build_prompt
    prompt = build_prompt([f"Term{i:03d}" for i in range(200)], "Context.")
    assert len(prompt) <= MAX_PROMPT_CHARS and prompt.endswith(".") and not prompt.endswith("Term0.")
    assert prompt.rsplit(", ", 1)[1].rstrip(".").startswith("Term") and len(prompt.rsplit(", ", 1)[1].rstrip(".")) == 7


def test_apply_also_fixes_the_original_view_when_the_ai_already_fixed_the_visible_text(tmp_path):
    s = make_session(tmp_path)
    meta = {"title": "T", "tracks": ["system"], "speakers": ["Me"]}
    # the model already wrote "Kobie" in `text`, but the "Original" text still has Whisper's "co be"
    save_json(s.final_json, [Segment(0, 2, "the Kobie engine", "Me", raw_text="the co be engine", status="refined")], meta)
    hits = pipeline.apply_dictionary_to_session(s, Dictionary.parse("co be: Kobie"))
    assert not hits                                                    # nothing visible changed...
    assert load_json(s.final_json)[0][0].raw_text == "the Kobie engine"  # ...but the Original view was still fixed and saved
