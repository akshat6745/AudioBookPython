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


def test_a_name_the_book_gives_later_is_held_back():
    text = {1: ["“Sit,” said Miss Manette. Then the rain came."], 2: ["So Miss Lucie Manette sat, and Rain fell."]}
    later = S.later_names(text)
    assert later == {1: {"Lucie"}, 2: set()}
    people = [["Miss Manette", "Lucie Manette", "Lucie"]]
    assert S.hold_back("Lucie Manette sat. Lucie wept.", later[1], people) == "Miss Manette sat. Miss Manette wept."
    assert S.hold_back("Lucie sat.", later[2], people) == "Lucie sat."


def test_first_mention_shows_the_words_around_the_name():
    p = "word " * 60 + "came Miss Pross, the wild red woman, strong of hand, " + "word " * 60
    assert S.first_mentions({"characters": [{"name": "Miss Pross"}]}, ["x", p], set()) == {1: "Miss Pross"}
    assert "Miss Pross, the wild red woman" in S.around(p, "Miss Pross", 30)


def test_a_speaker_missing_from_the_cast_gets_the_earlier_row():
    recs = {1: {"speakers": {}, "characters": [{"name": "Lorry", "role": "banker", "aliases": ["L"], "facts": ["x"]}]},
            2: {"speakers": {"4": "Lorry", "5": "a ghost"}, "characters": []}}
    S.fill_cast(recs)
    assert recs[2]["characters"] == [{"name": "Lorry", "role": "banker", "aliases": [], "facts": []}]


def test_a_bracket_slip_is_mended_not_paid_for_again():
    assert S.parse('{"same":[],"c":[[3,"One [a] two.",[],[]],[4,"Three.",[],[]]}')["c"][1][0] == 4


def test_a_settled_name_gives_way_only_to_one_the_book_uses():
    text = "Lucie smiled. " * 6 + "I am Ernest Defarge. " + "Speak, Jacques! " * 6 + "It struck five."
    settled = {"Miss Manette", "Monsieur Defarge", "the mender of roads"}
    keep = lambda *g: S.keep_settled(list(g), settled, text, {"Jacques One", "Lucie Manette"})[0]
    assert keep("Lucie Manette", "Miss Manette") == "Lucie Manette"
    assert keep("Ernest Defarge", "Monsieur Defarge") == "Monsieur Defarge"
    assert keep("Jacques Five", "the mender of roads") == "the mender of roads"


def test_people_the_second_read_keeps_apart_are_not_paired():
    a = {1: {"speakers": {str(i): "Defarge" for i in range(9)} | {str(i): "Mr. Lorry" for i in range(9, 14)}}}
    b = {1: {"speakers": {str(i): "the gaoler" if i < 4 else "the postmaster" if i < 8 else "Defarge" for i in range(9)}
             | {str(i): "Jarvis Lorry" for i in range(9, 14)}}}
    names = S.pair_names(a, b, [1])
    assert names.get("Jarvis Lorry") == "Mr. Lorry"
    assert "the gaoler" not in names and "the postmaster" not in names
    assert set(S.doubtful(a[1], b[1], ["“Yes,” he said."] * 14, names)) == set(range(8))


def test_a_quote_inside_narration_is_asked_only_when_the_reads_disagree():
    paras = ["He cried, “Down!”", "The sign said “Bank”."]
    a = {"speakers": {"0": "Defarge", "1": "Defarge"}}
    assert S.doubtful(a, {"speakers": {"0": "the crowd"}}, paras, {}) == {0: ["Defarge", "the crowd"]}


def test_people_note_keeps_only_names_the_book_uses():
    note, names = S.people_note("Miss Darcy (Georgiana Darcy, Gigi): Mr. Darcy's sister\nMr. Bennet: father\n",
                                "Georgiana Darcy and Mr. Bennet and Miss Darcy")
    assert "Miss Darcy (Georgiana Darcy): Mr. Darcy's sister" in note and "Gigi" not in note
    assert names == {"Miss Darcy", "Mr. Bennet"}


def test_husband_and_wife_are_not_one_person():
    a = {1: {"speakers": {str(i): "Citizeness Defarge" for i in range(5)}}}
    b = {1: {"speakers": {str(i): "Monsieur Defarge" for i in range(5)}}}
    assert S.pair_names(a, b, [1]) == {}
    assert S.clash("Mr. Bennet", "Mrs. Bennet") and not S.clash("Mr. Darcy", "Fitzwilliam Darcy")
    a[1]["characters"] = [{"name": "Defarge"}, {"name": "Citizeness Defarge"}]
    b[1]["speakers"] = {str(i): "Defarge" for i in range(5)}
    assert S.pair_names(a, b, [1]) == {}


def test_same_speaker_twice_running_is_asked():
    p = ["“One.”", "“Two.”", "“Three,” she added.", "“A letter,", "“goes on.”"]
    assert S.twice_running({str(i): "Ann" for i in range(5)}, p) == [1, 3]
