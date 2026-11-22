import pytest

from audio_to_text import dictionary as dic
from audio_to_text.dictionary import Dictionary, add_entry, describe_hits, remove_entry
from audio_to_text.transcript import Segment

TEXT = """# project terms
calc: KalC
cow sea, kowsy: KowC
Kobie
"""


def fix(d, text):
    return d.apply(text)[0]


def test_parse_entries_terms_and_comments():
    d = Dictionary.parse(TEXT)
    assert [(e.heard, e.correct) for e in d.entries] == [(("calc",), "KalC"), (("cow sea", "kowsy"), "KowC")]
    assert d.terms == ["Kobie"] and d.issues == []
    assert d.glossary() == ["KalC", "KowC", "Kobie"]


def test_replaces_whole_words_case_insensitively_with_exact_spelling():
    d = Dictionary.parse("calc: KalC")
    assert fix(d, "The calc is slow. Calc, CALC and calc's results.") == "The KalC is slow. KalC, KalC and KalC's results."
    assert fix(d, "We calculate and use a calculator, not a calcium one.") == "We calculate and use a calculator, not a calcium one."
    assert fix(d, "(calc) calc-based calc.") == "(KalC) KalC-based KalC."


def test_multi_word_phrases_variants_and_longest_match_first():
    d = Dictionary.parse("cow sea, kowsy: KowC\ncow: Cow\ncow sea tool: KowC Tool")
    assert fix(d, "the Cow \n Sea team and kowsy") == "the KowC team and KowC"   # flexible whitespace inside a phrase
    assert fix(d, "use the cow sea tool, then cow") == "use the KowC Tool, then Cow"  # longest phrase wins


def test_unicode_and_symbols():
    d = Dictionary.parse("cesar: César\nc sharp: C#")
    assert fix(d, "Dijo Cesar que c sharp es mejor.") == "Dijo César que C# es mejor."


def test_later_lines_win_and_issues_are_reported():
    d = Dictionary.parse("calc: KalC\ncalc: Kalk\nx: Y\nbroken:\n: nothing")
    assert fix(d, "calc") == "Kalk"
    msgs = [(i.line, i.error) for i in d.issues]
    assert (2, False) in msgs  # duplicate → warning
    assert (3, False) in msgs  # very short → warning
    assert (4, True) in msgs and (5, True) in msgs  # missing sides → errors
    assert len(d.errors) == 2


def test_hits_only_count_real_changes():
    d = Dictionary.parse("kalc: KalC")
    _, hits = d.apply("KalC is fine, kalc is not, KALC neither")
    assert dict(hits) == {("kalc", "KalC"): 2}
    assert describe_hits(hits) == "kalc → KalC ×2"


def test_apply_segments_fixes_text_and_pre_cleanup_text():
    d = Dictionary.parse("calc: KalC")
    segs = [Segment(0, 1, "the calc works", "A", raw_text="the calc works uh"), Segment(1, 2, "nothing here", "B")]
    hits = d.apply_segments(segs)
    assert segs[0].text == "the KalC works" and segs[0].raw_text == "the KalC works uh"
    assert segs[1].text == "nothing here" and sum(hits.values()) == 1


def test_empty_dictionary_is_a_no_op():
    d = Dictionary.parse("")
    assert not d and fix(d, "calc stays") == "calc stays"


def test_add_update_and_remove_keep_comments():
    text = add_entry(TEXT, ["calc"], "Kalc")           # same variants → updates the line in place
    assert "calc: Kalc" in text and "# project terms" in text and text.count("calc:") == 1
    text = add_entry(text, ["new thing", "newthing"], "NewThing")
    assert text.rstrip().endswith("new thing, newthing: NewThing")
    text, changed = remove_entry(text, "newthing")      # drops one variant, keeps the line
    assert changed and "new thing: NewThing" in text
    text, changed = remove_entry(text, "new thing")     # last variant → line removed
    assert changed and "NewThing" not in text
    assert remove_entry(text, "does not exist")[1] is False
    with pytest.raises(ValueError):
        add_entry(text, [], "x")


def test_save_and_load_roundtrip(tmp_path, monkeypatch):
    path = tmp_path / "cfg" / "dictionary.txt"
    assert Dictionary.load(path).entries == []            # missing file is fine
    dic.save(TEXT, path)
    assert [e.correct for e in Dictionary.load(path).entries] == ["KalC", "KowC"]
    monkeypatch.setenv("A2T_DICTIONARY", str(path))
    assert dic.default_path() == path
