import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts" / "ai_eval"))
import sonnet_edit as S  # noqa: E402

PARAS = ["CHAPTER I", "“No,” said Ann.", "“Yes,” he said.", "She went home that night."]


def rec(speakers, events=()):
    return {"speakers": speakers, "events": [list(e) for e in events], "characters": []}


def test_only_lines_the_two_reads_disagree_on_are_asked():
    a, b = rec({"1": "Ann", "2": "Bob"}), rec({"1": "Ann", "2": "Carl"})
    assert S.doubtful(a, b, PARAS, {}) == {2: ["Bob", "Carl"]}
    assert S.doubtful(rec({"1": "Ann"}), b, PARAS, {}) == {2: ["Carl"]}
    assert S.doubtful(a, a, PARAS, {}) == {}


def test_another_name_for_the_same_person_is_not_a_disagreement():
    a = {1: rec({str(i): "the king" for i in range(4)})}
    b = {1: rec({str(i): "Capet" for i in range(4)})}
    assert S.pair_names(a, b, [1]) == {"Capet": "the king"}


def test_packet_marks_doubtful_lines_and_skips_the_rest():
    paras = PARAS[:3] + ["Nothing much happened at all here."] * 20 + PARAS[3:]
    text, doubt = S.packet(1, rec({"1": "Ann", "2": "Bob"}, [(1, "Ann refuses")]),
                           rec({"1": "Ann", "2": "Carl"}), paras, {})
    assert "[2? Bob / Carl]" in text and "[1 Ann]" in text and list(doubt) == [2]
    assert text.count("Nothing much") < 6


def test_joined_names_reach_the_cast_too():
    r = {"speakers": {"1": "Capet", "2": "Huck"}, "characters": [
        {"name": "the king", "aliases": [], "facts": ["a"]},
        {"name": "Capet", "aliases": ["Looy"], "facts": ["b"]}, {"name": "Huck", "aliases": []}]}
    S.join_people(r, {"Capet": "the king"})
    assert r["speakers"] == {"1": "the king", "2": "Huck"}
    assert [c["name"] for c in r["characters"]] == ["the king", "Huck"]
    assert r["characters"][0]["aliases"] == ["Capet", "Looy"] and r["characters"][0]["facts"] == ["a", "b"]


def test_sections_cut_off_or_naming_someone_too_early_are_redone():
    known = {w.lower() for w in "Miss Manette met Lorry at Dover in the inn".split()}
    r = {"sections": [{"end": 3, "summary": "Then Lucie met Lorry at Dover."},
                      {"end": 6, "summary": "Lorry met Miss Manette."}, {"end": 9, "summary": "He hands Lorry a…"}]}
    got = S.redo_sections(r, known)
    assert list(got) == [1, 3] and "Lucie" in got[1][1] and got[3][1] == "cut off"


def test_a_speaker_missing_from_the_cast_gets_the_earlier_row():
    recs = {1: {"speakers": {}, "characters": [{"name": "Lorry", "role": "banker", "aliases": ["L"], "facts": ["x"]}]},
            2: {"speakers": {"4": "Lorry", "5": "a ghost"}, "characters": []}}
    S.fill_cast(recs)
    assert recs[2]["characters"] == [{"name": "Lorry", "role": "banker", "aliases": [], "facts": []}]
