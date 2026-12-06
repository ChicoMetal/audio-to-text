"""Voice registry: voiceprints, matching rules, and the operations on a recording.

A fake voice model keeps these exact and fast: a tone's pitch stands in for "who is speaking".
"""

import json
import os
import stat

import httpx
import numpy as np
import pytest
import soundfile as sf

from audio_to_text import elevenlabs as el
from audio_to_text import pipeline, settings, voices
from audio_to_text.dictionary import Dictionary
from audio_to_text.session import Session
from audio_to_text.transcript import Segment, load_json, save_json

SR = 16000


class ToneVoice:
    """Stand-in for the voice model: the dominant pitch decides the voiceprint (nearby pitches sound alike)."""

    def embed(self, samples):
        spectrum = np.abs(np.fft.rfft(np.asarray(samples, dtype=np.float32)))
        peak = np.argmax(spectrum) * SR / len(samples)
        centres = np.arange(100, 420, 10)
        vec = np.exp(-((centres - peak) / 12.0) ** 2).astype(np.float32)
        return vec / np.linalg.norm(vec)


def tone(hz, seconds):
    t = np.arange(int(SR * seconds)) / SR
    return (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


EMB = ToneVoice()


def vp(hz):
    return EMB.embed(tone(hz, 2.0))


def person(name, *hz_list, pid=None):
    reg = voices.Registry()
    p = voices.Person(id=pid or "v_" + name.lower(), name=name)
    for hz in hz_list:
        p.exemplars.append(voices.Exemplar(vec=[float(x) for x in vp(hz)], seconds=10.0))
    return p


S = settings.Settings()


# ---- turns and voiceprints ---------------------------------------------------------------------------------------
def test_turns_merge_close_segments():
    segs = [Segment(0, 2, "a", "A"), Segment(2.5, 4, "b", "A"), Segment(10, 12, "c", "A"), Segment(5, 6, "x", "B")]
    assert voices.speaker_turns(segs, "A") == [(0, 4), (10, 12)] and voices.speaker_turns(segs, "B") == [(5, 6)]


def test_voiceprint_uses_long_turns_and_respects_the_track_offset():
    audio = np.concatenate([tone(200, 4), tone(300, 4)])                 # track starts 10 s into the recording
    both = voices.voiceprint(audio, 10.0, [(10.0, 14.0), (14.0, 18.0), (30.0, 30.5)], EMB)
    assert both.seconds == 8.0 and len(both.turns) == 2                                # the 0.5 s turn is too short to use
    assert float(both.vec @ vp(200)) == pytest.approx(0.707, abs=0.02) and float(both.vec @ vp(300)) == pytest.approx(0.707, abs=0.02)
    only_first = voices.voiceprint(audio, 10.0, [(10.0, 14.0)], EMB)
    assert only_first.seconds == 4.0 and float(only_first.vec @ vp(200)) > 0.99      # offset applied: 10 s → sample 0
    assert voices.voiceprint(audio, 0.0, [(0.0, 1.0)], EMB) is None                  # too short to describe a voice


def test_generic_labels():
    assert voices.is_generic("Speaker 3") and not voices.is_generic("Maria") and not voices.is_generic("Me")
    assert voices.is_generic("Voice 2", "Voice") and not voices.is_generic("Speaker 2", "Voice")


# ---- deciding who is who ------------------------------------------------------------------------------------------
def test_clear_match_is_automatic_and_unknown_voices_are_left_alone():
    people = [person("Maria", 200), person("Juan", 300)]
    m = voices.assign({"Speaker 1": vp(201), "Speaker 2": vp(400)}, people, S)
    assert m["Speaker 1"].name == "Maria" and m["Speaker 1"].status == "auto" and m["Speaker 1"].score > 0.9
    assert "Speaker 2" not in m                                                       # a stranger stays "Speaker 2"


def test_similar_sounding_people_are_only_suggested_never_auto():
    people = [person("Maria", 200), person("Karen", 208)]                              # close pitches → small lead
    m = voices.assign({"Speaker 1": vp(203)}, people, S)
    assert m["Speaker 1"].status == "suggested" and m["Speaker 1"].name == "Maria"
    assert m["Speaker 1"].runner_up == "Karen"


def test_a_weak_resemblance_is_a_suggestion_a_very_weak_one_is_nothing():
    people = [person("Maria", 200)]
    assert voices.assign({"Speaker 1": vp(212)}, people, S)["Speaker 1"].status == "suggested"      # somewhat alike
    assert voices.assign({"Speaker 1": vp(300)}, people, S) == {}


def test_auto_labelling_can_be_switched_off_so_everything_is_a_suggestion():
    m = voices.assign({"Speaker 1": vp(200)}, [person("Maria", 200)], settings.Settings(speaker_auto_label=False))
    assert m["Speaker 1"].status == "suggested"


def test_one_person_is_never_given_to_two_speakers():
    people = [person("Maria", 200)]
    m = voices.assign({"Speaker 1": vp(200), "Speaker 2": vp(206)}, people, S)
    assert {k: v.name for k, v in m.items()} == {"Speaker 1": "Maria"}                 # the better match gets her; the other doesn't


def test_a_rejected_pairing_is_not_offered_again():
    people = [person("Maria", 200)]
    assert voices.assign({"Speaker 1": vp(200)}, people, S, rejected={"Speaker 1": ["v_maria"]}) == {}


def test_more_recordings_make_a_voiceprint_steadier():
    p = person("Maria", 195, 205)                                                      # two recordings average out
    assert float(p.centroid() @ vp(200)) > float(person("M", 195).centroid() @ vp(200))


# ---- the registry file ---------------------------------------------------------------------------------------------
def test_registry_roundtrip_is_private_and_never_exposes_voiceprints(tmp_path):
    path = tmp_path / "cfg" / "voices.json"
    with voices.edit(path) as reg:
        reg.learn("Maria", vp(200), 12.0, session="s1")
        reg.learn("Maria", vp(205), 9.0, session="s2")
        reg.learn("Juan", vp(300), 8.0, session="s1")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600                                # readable only by you
    loaded = voices.Registry.load(path)
    maria = loaded.find("  maria ")                                                    # case/space-insensitive
    assert len(loaded.people) == 2 and len(maria.exemplars) == 2 and round(maria.seconds) == 21
    summary = maria.summary()
    assert set(summary) == {"id", "name", "recordings", "seconds", "created", "updated"}   # no numbers that describe a voice


def test_relearning_from_the_same_recording_replaces_instead_of_piling_up():
    reg = voices.Registry()
    reg.learn("Maria", vp(200), 5.0, session="s1")
    reg.learn("Maria", vp(210), 6.0, session="s1")
    assert len(reg.people[0].exemplars) == 1 and reg.people[0].seconds == 6.0


def test_nothing_is_saved_when_an_edit_fails(tmp_path):
    path = tmp_path / "v.json"
    with pytest.raises(voices.VoiceError):
        with voices.edit(path) as reg:
            reg.learn("Maria", vp(200), 5.0)
            raise voices.VoiceError("boom")
    assert not path.exists()


def test_rename_forget_and_merge():
    reg = voices.Registry()
    a, b = reg.learn("Maria", vp(200), 5.0), reg.learn("María García", vp(202), 5.0)
    with pytest.raises(voices.VoiceError, match="already exists"):
        reg.rename(a.id, "maría garcía")
    reg.rename(a.id, "Maria G.")
    merged = reg.merge([a.id, b.id], name="María García")
    assert [p.name for p in reg.people] == ["María García"] and len(merged.exemplars) == 2
    reg.forget(merged.id)
    assert reg.people == []
    with pytest.raises(voices.VoiceError):
        reg.merge(["x"])
    with pytest.raises(voices.VoiceError):
        reg.learn("", vp(200), 5.0)


def test_a_damaged_registry_file_is_treated_as_empty(tmp_path):
    path = tmp_path / "v.json"
    for junk in ("not json", "[]", '{"people": [{"id": 1}]}', ""):
        path.write_text(junk)
        assert voices.Registry.load(path).people == []


# ---- thresholds in settings --------------------------------------------------------------------------------------------
def test_threshold_settings_validate(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"speaker_auto_threshold": 0.8, "speaker_suggest_threshold": 0.55, "speaker_margin": 0.2, "speaker_auto_label": False}))
    s = settings.load(path)
    assert (s.speaker_auto_threshold, s.speaker_suggest_threshold, s.speaker_margin, s.speaker_auto_label) == (0.8, 0.55, 0.2, False)
    path.write_text(json.dumps({"speaker_auto_threshold": 0.4, "speaker_suggest_threshold": 0.6}))   # suggest > auto: nonsense
    s = settings.load(path)
    assert (s.speaker_auto_threshold, s.speaker_suggest_threshold) == (0.70, 0.50)
    path.write_text(json.dumps({"speaker_margin": "wide", "speaker_auto_label": "no", "speaker_auto_threshold": 7}))
    assert settings.load(path) == settings.Settings()


# ---- through the pipeline and on an existing recording ---------------------------------------------------------------
def make_call(tmp_path, pitches=(200, 300), name="call"):
    """A 'recording': each speaker talks twice for 4 s, in their own pitch. Words are scripted below to match."""
    s = Session.create(tmp_path, name)
    parts, t = [], 0.0
    for _ in range(2):
        for hz in pitches:
            parts.append(tone(hz, 4.0))
            t += 4.0
    sf.write(s.dir / "system.wav", np.concatenate(parts), SR)
    s.meta["tracks"]["system"] = {"file": "system.wav", "offset": 0.0, "peak": 0.5}
    s.save_meta()
    return s


def call_words(n_speakers=2):
    words, t = [], 0.0
    for _ in range(2):
        for k in range(n_speakers):
            for w in ("Hello", "again."):
                words += [{"text": w, "start": t, "end": t + 1.8, "type": "word", "speaker_id": f"speaker_{k}"},
                          {"text": " ", "start": t + 1.8, "end": t + 1.8, "type": "spacing"}]
                t += 2.0
    return words


def run_transcription(session, registry=None, settings_=None, n=2):
    handler = lambda r: httpx.Response(200, json={"language_code": "eng", "language_probability": 0.9, "text": "x",
                                                  "audio_duration_secs": 16.0, "words": call_words(n)})
    return pipeline.transcribe_session(
        session, "tiny", engine="elevenlabs", eleven_config=el.Config(api_key="k"), dictionary=Dictionary(),
        eleven_client=httpx.Client(transport=httpx.MockTransport(handler)),
        voice_registry=registry, voice_settings=settings_, embedder=EMB)


def test_known_voices_are_named_automatically_during_transcription(tmp_path):
    reg = voices.Registry([person("Maria", 200), person("Juan", 300)])
    session = make_call(tmp_path)
    segs, meta = run_transcription(session, reg)
    assert {s.speaker for s in segs} == {"Maria", "Juan"}
    assert meta["speakers"] == ["Maria", "Juan"]
    assert meta["speaker_matches"]["Maria"]["status"] == "auto" and meta["speaker_matches"]["Maria"]["was"] == "Speaker 1"
    assert "Recognised from the voice registry: Maria, Juan" in session.raw_md.read_text()
    assert "**[00:00:00] Maria:**" in session.raw_md.read_text()


def test_unknown_voices_stay_generic_and_an_empty_registry_costs_nothing(tmp_path):
    segs, meta = run_transcription(make_call(tmp_path, name="a"), voices.Registry([person("Maria", 200)]))
    assert {s.speaker for s in segs} == {"Maria", "Speaker 2"}                         # Maria known, the other is a stranger

    class Exploding:
        def embed(self, samples):
            raise AssertionError("the voice model must not even load when nobody is registered")

    segs, meta = pipeline.transcribe_session(
        make_call(tmp_path, name="b"), "tiny", engine="elevenlabs", eleven_config=el.Config(api_key="k"), dictionary=Dictionary(),
        eleven_client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"language_code": "eng", "words": call_words(), "text": "x"}))),
        voice_registry=voices.Registry(), embedder=Exploding())
    assert {s.speaker for s in segs} == {"Speaker 1", "Speaker 2"} and "speaker_matches" not in meta


def test_a_voice_model_failure_never_breaks_the_transcription(tmp_path):
    class Broken:
        def embed(self, samples):
            raise RuntimeError("model missing")

    reg = voices.Registry([person("Maria", 200)])
    session = make_call(tmp_path)
    handler = lambda r: httpx.Response(200, json={"language_code": "eng", "words": call_words(), "text": "x"})
    segs, meta = pipeline.transcribe_session(
        session, "tiny", engine="elevenlabs", eleven_config=el.Config(api_key="k"), dictionary=Dictionary(),
        eleven_client=httpx.Client(transport=httpx.MockTransport(handler)), voice_registry=reg, embedder=Broken())
    assert {s.speaker for s in segs} == {"Speaker 1", "Speaker 2"} and "model missing" in meta["voice_recognition_error"]
    assert session.raw_json.exists()


def test_suggestions_are_kept_for_you_to_confirm(tmp_path):
    reg = voices.Registry([person("Maria", 200), person("Karen", 208)])
    segs, meta = run_transcription(make_call(tmp_path, pitches=(203, 400)), reg)
    assert "Speaker 1" in {s.speaker for s in segs}                                    # not renamed
    assert meta["speaker_matches"]["Speaker 1"]["status"] == "suggested" and meta["speaker_matches"]["Speaker 1"]["name"] == "Maria"


def test_remember_a_voice_from_a_named_speaker_then_recognise_it_next_time(tmp_path):
    reg_path = tmp_path / "voices.json"
    first = make_call(tmp_path, name="first")
    run_transcription(first, voices.Registry())                                         # nobody known yet
    pipeline.rename_speakers(first, {"Speaker 1": "Maria", "Speaker 2": "Juan"})
    person_ = pipeline.remember_voice(first, "Maria", registry_path=reg_path, embedder=EMB)
    assert person_.name == "Maria" and len(voices.Registry.load(reg_path).people) == 1
    _, meta = load_json(first.raw_json)
    assert meta["speaker_matches"]["Maria"]["status"] == "confirmed"                    # no more "remember?" prompts for her

    second = make_call(tmp_path, name="second")                                        # a different day, same voice
    segs, meta = run_transcription(second, voices.Registry.load(reg_path))
    assert "Maria" in {s.speaker for s in segs} and "Speaker 2" in {s.speaker for s in segs}


def test_remembering_a_generic_speaker_with_a_name_also_renames_them(tmp_path):
    reg_path = tmp_path / "voices.json"
    session = make_call(tmp_path)
    run_transcription(session, voices.Registry())
    pipeline.remember_voice(session, "Speaker 2", name="Juan", registry_path=reg_path, embedder=EMB)
    segs, meta = load_json(session.raw_json)
    assert "Juan" in {s.speaker for s in segs} and "Speaker 2" not in {s.speaker for s in segs}
    assert meta["speaker_matches"]["Juan"]["status"] == "confirmed" and "Speaker 2" not in meta["speaker_matches"]
    with pytest.raises(voices.VoiceError, match="Name this speaker first"):
        pipeline.remember_voice(session, "Speaker 1", registry_path=reg_path, embedder=EMB)


def test_not_enough_speech_is_explained(tmp_path):
    session = make_call(tmp_path)
    save_json(session.raw_json, [Segment(0, 2.0, "hi", "Maria"), Segment(8, 8.5, "yes", "Maria")], {"title": "T", "tracks": ["system"], "speakers": ["Maria"]})
    session.raw_md.write_text("x")
    with pytest.raises(voices.VoiceError, match="enough clear speech"):
        pipeline.remember_voice(session, "Maria", registry_path=tmp_path / "v.json", embedder=EMB)
    with pytest.raises(voices.VoiceError, match="no speaker called"):
        pipeline.remember_voice(session, "Nobody", registry_path=tmp_path / "v.json", embedder=EMB)


def test_accept_dismiss_and_undo(tmp_path):
    reg_path = tmp_path / "voices.json"
    with voices.edit(reg_path) as reg:
        reg.people = [person("Maria", 200), person("Karen", 208)]
    session = make_call(tmp_path, pitches=(203, 400))
    run_transcription(session, voices.Registry.load(reg_path))                          # → suggestion "Speaker 1 is Maria?"

    pipeline.dismiss_voice_suggestion(session, "Speaker 1")                             # "no, that's not Maria"
    _, meta = load_json(session.raw_json)
    assert "Speaker 1" not in meta["speaker_matches"] and meta["voice_rejections"]["Speaker 1"] == ["v_maria"]
    m = pipeline.recognize_session(session, reg_path, S, EMB, apply=False)
    # Maria is never offered for them again. Karen sounds almost the same as Maria, so she is only a suggestion too.
    assert m["Speaker 1"].name == "Karen" and m["Speaker 1"].status == "suggested"

    with voices.edit(reg_path) as reg:
        reg.people = [person("Maria", 200), person("Karen", 208)]
    other = make_call(tmp_path, pitches=(203, 400), name="other")
    run_transcription(other, voices.Registry.load(reg_path))
    p = pipeline.accept_voice_suggestion(other, "Speaker 1", registry_path=reg_path, embedder=EMB)
    segs, meta = load_json(other.raw_json)
    assert p.name == "Maria" and "Maria" in {s.speaker for s in segs}
    assert meta["speaker_matches"]["Maria"]["status"] == "confirmed"
    assert len(voices.Registry.load(reg_path).find("Maria").exemplars) == 2             # their voiceprint learned from it

    auto = make_call(tmp_path, pitches=(200, 400), name="auto")
    run_transcription(auto, voices.Registry.load(reg_path))
    assert "Maria" in load_json(auto.raw_json)[1]["speakers"]
    was = pipeline.undo_voice_match(auto, "Maria")
    segs, meta = load_json(auto.raw_json)
    assert was == "Speaker 1" and "Maria" not in {s.speaker for s in segs} and meta["voice_rejections"]["Speaker 1"] == ["v_maria"]
    with pytest.raises(voices.VoiceError):
        pipeline.undo_voice_match(auto, "Maria")


def test_voices_registered_later_can_be_applied_to_an_older_recording(tmp_path):
    reg_path = tmp_path / "voices.json"
    old = make_call(tmp_path, name="old")
    run_transcription(old, voices.Registry())
    pipeline.rename_speakers(old, {"Speaker 2": "Juan"})
    pipeline.remember_voice(old, "Juan", registry_path=reg_path, embedder=EMB)           # learned from this very recording
    with voices.edit(reg_path) as reg:
        reg.learn("Maria", vp(200), 10.0)
    matches = pipeline.recognize_session(old, reg_path, S, EMB)
    segs, meta = load_json(old.raw_json)
    assert matches["Speaker 1"].name == "Maria" and {s.speaker for s in segs} == {"Maria", "Juan"}


def test_changes_reach_both_the_raw_and_the_cleaned_transcript(tmp_path):
    reg = voices.Registry([person("Maria", 200)])
    session = make_call(tmp_path)
    run_transcription(session, voices.Registry())
    segs, meta = load_json(session.raw_json)
    save_json(session.final_json, segs, {**meta, "ollama_model": "m", "segments_refined": 1, "segments_kept_raw": 0})
    session.final_md.write_text("x")
    reg_path = tmp_path / "voices.json"
    reg.save(reg_path)
    pipeline.recognize_session(session, reg_path, S, EMB)
    for path in (session.raw_json, session.final_json):
        assert "Maria" in {s.speaker for s in load_json(path)[0]}
    assert "Maria:" in session.final_md.read_text()


def test_renaming_a_suggested_speaker_drops_the_suggestion_but_keeps_automatic_matches(tmp_path):
    reg = voices.Registry([person("Maria", 200), person("Karen", 208)])
    session = make_call(tmp_path, pitches=(203, 400))
    run_transcription(session, reg)
    pipeline.rename_speakers(session, {"Speaker 1": "María García"})
    assert "speaker_matches" not in load_json(session.raw_json)[1] or "Speaker 1" not in load_json(session.raw_json)[1]["speaker_matches"]
    auto = make_call(tmp_path, pitches=(200, 400), name="a2")
    run_transcription(auto, voices.Registry([person("Maria", 200)]))
    pipeline.rename_speakers(auto, {"Maria": "Mari"})
    assert load_json(auto.raw_json)[1]["speaker_matches"]["Mari"]["status"] == "auto"      # still known to be an automatic match


def test_a_rejected_person_still_counts_as_a_competitor():
    """If Maria is ruled out but sounds nearly identical, Karen must not become an automatic match."""
    people = [person("Maria", 200), person("Karen", 208)]
    m = voices.assign({"Speaker 1": vp(203)}, people, S, rejected={"Speaker 1": ["v_maria"]})
    assert m["Speaker 1"].name == "Karen" and m["Speaker 1"].status == "suggested"
    far = voices.assign({"Speaker 1": vp(203)}, [person("Maria", 200), person("Karen", 300)], S, rejected={"Speaker 1": ["v_maria"]})
    assert far == {}                                                                      # nobody else resembles them at all


def print_of(*segments_hz):
    """A speaker print built from turns of (pitch, seconds): the blend plus each turn, like the real thing."""
    turns = [(EMB.embed(tone(hz, 3.0)), float(sec)) for hz, sec in segments_hz]
    mean = np.mean([v for v, _ in turns], axis=0)
    return voices.Print(mean / np.linalg.norm(mean), sum(sec for _, sec in turns), turns)


def test_a_steady_voice_is_named_automatically():
    m = voices.assign({"Speaker 1": print_of((200, 4), (201, 4), (199, 4))}, [person("Maria", 200)], S)
    assert m["Speaker 1"].status == "auto" and m["Speaker 1"].consistency == 1.0


def test_one_speaker_that_is_really_two_similar_people_is_never_named_automatically():
    """Speaker separation sometimes lumps two similar voices together. Half the turns are Maria, half are someone else
    who sounds a lot like her: the blend scores well, but the turns individually do not."""
    merged = print_of((200, 4), (212, 4), (200, 4), (212, 4))
    people = [person("Maria", 200)]
    assert float(merged.vec @ people[0].centroid()) >= S.speaker_auto_threshold          # the average alone WOULD have passed
    m = voices.assign({"Speaker 1": merged}, people, S)
    assert m["Speaker 1"].status == "suggested" and m["Speaker 1"].consistency == pytest.approx(0.5)


def test_the_consistency_requirement_is_configurable():
    merged = print_of((200, 4), (212, 4), (200, 4), (212, 4))
    lenient = settings.Settings(speaker_min_consistency=0.4)
    assert voices.assign({"Speaker 1": merged}, [person("Maria", 200)], lenient)["Speaker 1"].status == "auto"
    assert settings.load(__import__("pathlib").Path("/nonexistent")).speaker_min_consistency == 0.75


def test_consistency_is_recorded_for_the_interface(tmp_path):
    m = voices.assign({"Speaker 1": print_of((200, 4), (212, 4))}, [person("Maria", 200)], S)["Speaker 1"]
    assert m.to_meta()["consistency"] == 0.5


def test_voice_scores_report_the_real_decision_for_tuning(tmp_path):
    """`a2t speakers match` must show what the app would actually do, including the consistency safeguard."""
    reg_path = tmp_path / "v.json"
    with voices.edit(reg_path) as reg:
        reg.people = [person("Maria", 200), person("Juan", 300)]
    session = Session.create(tmp_path, "tune")
    gap = np.zeros(int(1.5 * SR), dtype=np.float32)                              # pauses keep the turns separate
    audio = np.concatenate([np.concatenate([tone(hz, 4), gap]) for hz in (200, 212, 200, 212, 300, 300)])
    sf.write(session.dir / "system.wav", audio, SR)
    session.meta["tracks"]["system"] = {"file": "system.wav", "offset": 0.0, "peak": 0.5}
    session.save_meta()
    segs = [Segment(i * 5.5, i * 5.5 + 4.0, "x", "Speaker 1" if i < 4 else "Speaker 2") for i in range(6)]
    save_json(session.raw_json, segs, {"title": "T", "tracks": ["system"], "speakers": ["Speaker 1", "Speaker 2"]})
    session.raw_md.write_text("x")
    info = pipeline.voice_scores(session, reg_path, S, EMB)
    assert info["Speaker 1"]["match"].status == "suggested" and info["Speaker 1"]["consistency"] == pytest.approx(0.5)   # turns differ
    assert info["Speaker 2"]["match"].status == "auto" and info["Speaker 2"]["match"].name == "Juan"
    assert info["Speaker 1"]["ranked"][0][0] == "Maria"
    assert "Speaker 1" in {s.speaker for s in load_json(session.raw_json)[0]}                                          # changed nothing
