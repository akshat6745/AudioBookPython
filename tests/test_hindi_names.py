"""Hindi books: names are found in the text as printed (मन्थराको, श्रीरामके),
and one name is never found inside another."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "ai_eval")]
os.environ.setdefault("SUPABASE_URL", "http://test")
os.environ.setdefault("SUPABASE_KEY", "test")
os.environ.setdefault("JWT_SECRET", "test-secret")

import check_summaries as C  # noqa: E402
import sonnet_edit as E  # noqa: E402
from app.services.ai import insights as I  # noqa: E402

TEXT = ["मन्थराको देखकर कैकेयीसे श्रीरामके विषयमें नारदजीने कहा—", "‘अङ्गद और हनुमान् वहाँ हैं।’", "राजाने कहा"]


def test_names_are_found_with_endings_honorifics_and_either_spelling():
    words = I.text_words(TEXT)
    for name in ("मन्थरा", "मंथरा", "कैकेयी", "राम", "श्रीराम", "नारद", "नारदजी", "अंगद", "हनुमान", "राजा राम"):
        assert I.alias_grounded(name, words), name
    for name in ("सीता", "भरत", "परशुराम"):
        assert not I.grounded(name, words), name
    assert I.guard_speaker("मन्थरा", words, set()) == "मन्थरा"
    assert I.name_in_text("महर्षि भरत", words) == ""
    assert I.title_here("राजा", words) and not I.title_here("रानी", words)


def test_a_name_ending_like_a_case_ending_stays_whole():
    words = I.text_words(["जानकीको बुलाया। वाल्मीकिने गाया।"])
    assert I.alias_grounded("जानकी", words) and I.alias_grounded("वाल्मीकि", words)


def test_rama_is_not_parashurama():
    cast = [{"name": "परशुराम", "aliases": []}]
    assert I.canonical_speaker("राम", cast) == "राम"
    assert I.canonical_speaker("दशरथ", [{"name": "राजा दशरथ", "aliases": []}]) == "राजा दशरथ"


def test_english_names_are_unchanged():
    words = I.text_words(["Mr. Mason came. “Well,” said Jane."])
    assert words == {"mr", "mason", "came", "well", "said", "jane"}
    assert I.name_in_text("Bertha Mason", words) == "Mason"


def test_reference_list_gives_epithets_one_name():
    lines = "राम (रघुनन्दन, वीर): नायक\nलक्ष्मण (सुमित्राकुमार, वीर): भाई\nवीर सिंह: कोई"
    assert E.list_names(lines) == {"रघुनन्दन": "राम", "सुमित्राकुमार": "लक्ष्मण"}


def test_hindi_quotes_inside_narration_and_sentences():
    assert E.inside(["उसने कहा, ‘चलो’", "‘ठीक है’", "वह गया।", "मुझे बताओ’"]) == [0, 3]
    assert E.inside(["He said ‘tut’.", "“Yes.”"]) == []
    assert C.sentences("राम गये। सीता रोयीं! वे लौटे।") == ["राम गये।", "सीता रोयीं!", "वे लौटे।"]


def test_a_line_only_the_second_reader_named_is_asked_about():
    paras = ["राजाने कहा—‘जाओ’", "He called it a “tale”."]
    a, b = {"speakers": {}}, {"speakers": {"0": "दशरथ", "1": "Tom"}}
    assert E.doubtful(a, b, paras, {}) == {0: ["दशरथ"]}


def test_a_paragraph_that_lost_its_opening_mark_stays_in_the_speech():
    paras = ["‘राजन्! सुनिये।", "यह उचित नहीं है।", "‘आप सोचिये।’", "वे चुप रहे।", "‘अच्छा।’"]
    assert E.carry_on({"0": "राम", "2": "राम", "4": "राम"}, paras) == {"1": "राम"}
    assert E.carry_on({"0": "राम", "2": "सीता"}, paras) == {}


def test_a_teller_keeps_the_voice_of_the_people_quoted_in_the_story():
    paras = ["‘मुनिने मुझसे कहा—।", "‘‘राजन्! तुमने क्या किया?’", "‘मैं डर गया।’", "‘आप सोइये।’", "वे सो गये।"]
    sp = {"0": "दशरथ", "1": "मुनि", "2": "दशरथ", "3": "कौसल्या"}
    assert E.one_teller(sp, paras) == {"1": "दशरथ"}


def test_a_quotation_closed_inside_an_open_speech_does_not_end_it():
    paras = ["‘उन्होंने कहा—‘भरत! सुनो।’ फिर लक्ष्मण बोले—‘क्यों?", "‘राजाने ठीक नहीं किया।", "‘महाराज! सीता चुप थीं।’"]
    sp = {"0": "सुमन्त्र", "1": "लक्ष्मण", "2": "सुमन्त्र"}
    assert E.one_teller(sp, paras) == {"1": "सुमन्त्र"}
    # a speech that closed, then narration: the next speaker is somebody else
    assert E.one_teller({"0": "राम", "1": "सीता"}, ["‘चलो’ कहकर राम रुके। सीता बोलीं—।", "‘मैं आती हूँ।’"]) == {}
