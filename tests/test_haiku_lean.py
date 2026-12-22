"""haiku_lean (the Haiku-only lean eval mode): output conversion back to the
production structures, and the storyline (thread) logic. No model calls: the
runtime is a scripted fake.

Run: python -m pytest tests/test_haiku_lean.py
"""
import asyncio
import io
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "ai_eval"))
import haiku_lean as L  # noqa: E402

try:  # the eval copy of insights.py is identical; use it so no app imports are needed
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "ai_eval", "kaggle"))
    os.environ.setdefault("EVAL_INPUT_ROOT", os.path.join(
        os.path.dirname(__file__), "..", "downloads", "ai_eval", "qwen4ar", "input"))
    import run_eval as R  # noqa: E402
    I = R.load_insights()
except Exception:  # pragma: no cover
    from app.services.ai import insights as I  # noqa: E402


# ── output conversion ────────────────────────────────────────────────────────

CAST = [{"name": "Elizabeth Bennet", "aliases": ["Lizzy"]}, {"name": "Mr. Darcy", "aliases": []},
        {"name": "Lady Catherine De Bourgh", "aliases": ["Lady Catherine"]}]


def test_parse_json_text_fences_and_prose():
    assert L.parse_json_text('```json\n{"s": [[1, 2]]}\n```') == {"s": [[1, 2]]}
    assert L.parse_json_text('Here it is: {"a": 1} done') == {"a": 1}
    with pytest.raises(ValueError):
        L.parse_json_text('{"s": [[1, 2]')   # truncated
    with pytest.raises(ValueError):
        L.parse_json_text("no json")


def test_rows_to_speakers_numbers_names_and_tone():
    out, bad = L.rows_to_speakers(
        [[3, 1], [4, 2, "angry 3 shout"], [5, "Mrs. Bennet"], [6, "3"], [7, 9], [8, True],
         [9], "x", [10, None]], CAST)
    assert bad == 5   # out of range, bool, too short, not a row, no speaker
    assert out == {"speakers": [
        {"p": 3, "name": "Elizabeth Bennet", "tone": "neutral"},
        {"p": 4, "name": "Mr. Darcy", "tone": "angry 3 shout"},
        {"p": 5, "name": "Mrs. Bennet", "tone": "neutral"},
        {"p": 6, "name": "Lady Catherine De Bourgh", "tone": "neutral"}]}


def test_compact_speakers_match_production_after_validation():
    """The same answer in both formats gives the same speakers and delivery."""
    prod = {"speakers": [{"p": 3, "name": "Elizabeth Bennet", "tone": "neutral"},
                         {"p": 4, "name": "Mr. Darcy", "tone": "fear 2 whisper"},
                         {"p": 99, "name": "Mr. Darcy", "tone": "neutral"}]}
    compact, _ = L.rows_to_speakers([[3, 1], [4, 2, "fear 2 whisper"], [99, 2]], CAST)
    d1, d2 = {}, {}
    a = I.validate_speakers(prod, {3, 4}, d1)
    b = I.validate_speakers(compact, {3, 4}, d2)
    assert a == b == {3: "Elizabeth Bennet", 4: "Mr. Darcy"}
    assert d1 == d2 == {3: {"emotion": "neutral", "intensity": 1, "volume": "normal"},
                        4: {"emotion": "fear", "intensity": 2, "volume": "whisper"}}


def test_cast_number_keeps_one_name_for_variants():
    """A cast number resolves to the canonical name, so 'Lady Catherine' and
    'Lady Catherine De Bourgh' can't split into two voices."""
    out, _ = L.rows_to_speakers([[1, 3], [2, "Lady Catherine"]], CAST)
    names = {it["name"] for it in out["speakers"]}
    assert "Lady Catherine De Bourgh" in names
    assert {I.canonical_speaker(n, CAST) for n in names} == {"Lady Catherine De Bourgh"}


def test_story_from_compact_validates_to_production_structure():
    entry = {"k": 1, "story": True, "summary": "Jim met Ben Gunn.",
             "sections": ["Jim ran.", "He met Ben Gunn."], "moods": ["sea", "bogus"],
             "cast": [["Ben Gunn", ["the man of the island"], "marooned pirate",
                       "wild old voice", "male", "old", ["was marooned by Flint"]],
                      ["Jim Hawkins", [], "narrator"],          # short row: padded
                      "junk", [42]]}
    st = I.validate_story(L.story_from_compact(entry), 2)
    assert st["summary"] == "Jim met Ben Gunn."
    assert st["sections"] == ["Jim ran.", "He met Ben Gunn."]
    assert st["mood_tags"] == ["sea"]
    assert st["story"] is True
    ben, jim = st["characters"]
    assert ben == {"name": "Ben Gunn", "aliases": ["the man of the island"],
                   "role": "marooned pirate", "voice_hint": "wild old voice",
                   "facts": ["was marooned by Flint"], "gender": "male", "age": "old"}
    assert jim["name"] == "Jim Hawkins" and jim["facts"] == [] and "gender" not in jim


def test_story_from_compact_wrong_section_count_gives_none():
    st = I.validate_story(L.story_from_compact(
        {"summary": "x", "sections": ["a"], "moods": [], "cast": []}), 2)
    assert st["sections"] is None


def test_numbered_cast_this_unit_first_then_named_known_characters():
    merged = [{"name": f"Old{'abcde'[i]}", "aliases": []} for i in range(5)] + \
        [{"name": "Szeth", "aliases": ["Truthless"]}, {"name": "New", "aliases": ["N"]}]
    words = I.text_words(["Oldb met the Truthless."])
    nc = L.numbered_cast(merged, {"new"}, words, I.grounded)
    assert [c["name"] for c in nc] == ["New", "Oldb", "Szeth"]
    assert L.numbered_cast_line(nc).startswith("Numbered cast: 1 New (also N); 2 Oldb")


def test_pack_units():
    assert L.pack_units([None] * 6, [3000, 3000, 2000, 9500, 100, 100], 9000, 6) == \
        [[0, 1, 2], [3], [4, 5]]
    assert L.pack_units([None] * 4, [10] * 4, 9000, 2) == [[0, 1], [2, 3]]


# ── threads ──────────────────────────────────────────────────────────────────

NW = I._name_words


def test_norm_label_and_same_pov():
    assert L.norm_label(" Kaladin / Present ") == "kaladin/present"
    assert L.norm_label("Kaladin") == "kaladin/present"
    assert L.norm_label("Kal/FLASHBACK") == "kal/flashback"
    assert L.norm_label("Szeth/someday") == "szeth/present"
    assert L.same_pov("Shallan Davar/present", "Shallan/present", NW)
    assert not L.same_pov("Kaladin/present", "Shallan/present", NW)


def T(i, label, last, note=""):
    return L.Thread(i, label, last, note)


def test_resolve_continue_relabel_revive_new():
    threads = {"T1": T("T1", "Kaladin/present", 12), "T2": T("T2", "Shallan/present", 11),
               "T3": T("T3", "Szeth/past", 8)}
    shown = {"T1", "T2"}
    assert L.resolve_thread(threads, shown, "T1", "Kaladin/present", NW) == \
        ("T1", "Kaladin/present", "continued")
    # A listed id whose POV disagrees with the model's own label: the label decides.
    assert L.resolve_thread(threads, shown, "T1", "Shallan/present", NW)[:2] == \
        ("T2", "Shallan/present")
    # An aged-out thread comes back by its label.
    assert L.resolve_thread(threads, shown, "new", "Szeth / past", NW) == \
        ("T3", "Szeth/past", "revived")
    # Same POV, other timeline: a different storyline.
    assert L.resolve_thread(threads, shown, "new", "Kaladin/flashback", NW) == \
        ("T4", "Kaladin/flashback", "new")
    # An id that wasn't shown can't be picked blindly.
    assert L.resolve_thread(threads, shown, "T3", "", NW) == ("T4", "unknown/present", "new")
    assert L.resolve_thread({}, set(), "T9", "Jim Hawkins/present", NW)[0] == "T1"


def rec(ch, ok=True, tid=None, label="", note="", story=True):
    return {"chapter": ch, "ok": ok, "story": story, "thread_id": tid,
            "thread_label": label, "thread_note": note}


def test_fold_threads_in_order_and_fresh():
    order = [1, 2, 3, 4, 5]
    records = {1: rec(1, tid="T1", label="Kaladin/present", note="a"),
               2: rec(2, story=False),                       # front matter: counts as done
               3: rec(3, tid="T2", label="Shallan/present", note="b"),
               4: rec(4, tid="T1", label="Kaladin/present", note="c")}
    threads, fresh = L.fold_threads(records, order, 5)
    assert threads["T1"].last == 4 and threads["T1"].note == "c"
    assert threads["T2"].last == 3
    assert fresh == {"T1", "T2"}
    assert [t.id for t in L.shown_threads(threads, fresh, 1)] == ["T1"]


def test_fold_threads_ignores_later_chapters_spoiler_safe():
    order = [1, 2, 3]
    records = {1: rec(1, tid="T1", label="Jim/present", note="early"),
               3: rec(3, tid="T1", label="Jim/present", note="LATER SECRET")}
    threads, fresh = L.fold_threads(records, order, 2)
    assert threads["T1"].note == "early" and threads["T1"].last == 1


def test_fold_threads_gap_or_failure_makes_thread_stale():
    order = [1, 2, 3, 4]
    # Out of order: chapter 2 not analysed yet when 4 runs.
    records = {1: rec(1, tid="T1", label="Jim/present", note="n1"),
               3: rec(3, tid="T2", label="Livesey/present", note="n3")}
    threads, fresh = L.fold_threads(records, order, 4)
    assert fresh == {"T2"}            # T1 may have moved on in chapter 2
    # A failed chapter in between is the same as a missing one.
    records[2] = rec(2, ok=False)
    _, fresh = L.fold_threads(records, order, 4)
    assert fresh == {"T2"}
    block = L.threads_block(L.shown_threads(threads, fresh), fresh, lambda c: f"ch {c}")
    assert "n3" in block and "n1" not in block and "not analysed yet" in block


def test_check_note_drops_ungrounded_names():
    words = I.text_words(["Jim and the doctor hid in the stockade near the cove."])
    keep = "Jim and Dr. Livesey are in the stockade; Livesey spoke last."
    assert L.check_note(keep, words, ["Dr. Livesey"], I.fact_grounded, NW) == keep
    # 'Silver' is in neither the text nor the cast: a carried-over error.
    assert L.check_note("Jim is with Silver at the stockade.", words, ["Dr. Livesey"],
                        I.fact_grounded, NW) == ""
    assert len(L.check_note("Jim " * 400, words, [], I.fact_grounded, NW)) <= L.NOTE_CHARS


def test_make_tail():
    paras = ["He came in.", "“Hello,” said Jim.", "“Go away,” said Silver.", "The door shut."]
    tail = L.make_tail(paras, {1: "Jim", 2: "Long John Silver"}, [1, 2])
    assert tail == ["Jim: “Hello,” said Jim.", "Long John Silver: “Go away,” said Silver.",
                    "(narration) The door shut."]
    assert L.make_tail(paras[:3], {}, [1, 2])[-1].startswith("?: ")


# ── whole runs against a scripted runtime ────────────────────────────────────

def chapter(n, paras):
    return {"book": "b", "chapter": n, "chapter_title": f"C{n}", "paragraphs": paras, "italic": []}


FILL = " ".join(["The sea was grey and the wind blew over the island all day."] * 12) + \
    " Long John Silver and Jim Hawkins watched."
CH1 = [FILL, "“Where is the map?” asked Jim.", "“In the chest,” said Silver.",
       "Silver closed the lid."]
CH2 = [FILL + " Livesey walked to the stockade.", "“Hold the fort,” said Livesey."]
CH3 = ["“And then?” Jim pressed him.", "“Then we sail,” said Silver.", FILL]


class Scripted:
    """Answers by what the prompt asks; records every turn. `labels` gives
    each chapter's storyline by a word of its text."""

    def __init__(self, fail_story_for=()):
        self.turns = []
        self.fail = set(fail_story_for)

    async def turn(self, system, user, session=None, resume=False, schema=None, effort=None,
                   tag=""):
        self.turns.append({"tag": tag, "user": user, "session": session, "resume": resume,
                           "effort": effort, "schema": schema is not None})
        if "Give the story analysis" in user:
            blocks = user.split("=== Chapter ")[1:] or [user]
            entries = []
            for k, b in enumerate(blocks, 1):
                if any(w in b for w in self.fail):
                    continue
                pov = "Livesey" if "Livesey walked" in b else "Jim Hawkins"
                entries.append({"k": k, "story": True, "summary": f"Summary {k}.",
                                "sections": [], "moods": ["sea"],
                                "cast": [["Jim Hawkins", ["Jim"], "boy", "", "male", "young", []],
                                         ["Long John Silver", ["Silver"], "cook", "", "male",
                                          "adult", []],
                                         ["Livesey", [], "doctor", "", "male", "adult", []]],
                                "thread": "new", "label": f"{pov}/present",
                                "note": f"{pov} at the stockade."})
            return {"chapters": entries}
        if "Who speaks in paragraphs: " in user:
            nums = [int(x) for x in user.rsplit("paragraphs: ", 1)[1].split(", ")]
        else:
            nums = [int(x) for x in re.findall(r"(?m)^\[(\d+)\] ", user)]
        cast = next(line for line in user.split("\n\n") if line.startswith("Known cast"))
        silver = next(x.split(" (also")[0] for x in cast[len("Known cast: "):].split("; ")
                      if "Silver" in x)
        rows = [[g, silver] if g % 2 == 0 else [g, "Jim"] for g in nums]
        return {"s": rows}


def run(chapters, lean, rt):
    sink = io.StringIO()
    asyncio.run(L.LeanRun(I, rt, json.loads(json.dumps(chapters)), sink, lean).run())
    return {r["chapter"]: r for r in map(json.loads, sink.getvalue().splitlines())}


def test_lean_run_threads_tail_and_production_shape():
    rt = Scripted()
    lean = L.Lean(pack=False, threads=True)
    out = run([chapter(1, CH1), chapter(2, CH2), chapter(3, CH3)], lean, rt)
    assert [out[c]["thread_label"] for c in (1, 2, 3)] == \
        ["Jim Hawkins/present", "Livesey/present", "Jim Hawkins/present"]
    assert out[1]["thread_id"] == out[3]["thread_id"] != out[2]["thread_id"]
    assert out[3]["thread_how"] == "continued" or out[3]["thread_how"] == "matched"
    # Chapter 3 opens mid-conversation: its speaker turn carries chapter 1's tail
    # (same storyline), not chapter 2's.
    sp3 = [t for t in rt.turns if t["tag"] == "speakers" and "And then?" not in t["user"]
           and "Who speaks" in t["user"]][-1]["user"]
    assert "the end of ch 1" in sp3 and "Long John Silver: “In the chest,”" in sp3
    assert "Hold the fort" not in sp3
    assert out[3]["tail_from"] == 1
    # Production record shape: speakers keyed by str paragraph, delivery dicts.
    assert out[1]["speakers"] == {"1": "Jim Hawkins", "2": "Long John Silver"}
    assert out[1]["delivery"]["1"] == {"emotion": "neutral", "intensity": 1, "volume": "normal"}
    assert out[3]["speaker_lines_missing"] == 0
    # One session per chapter: story turn, then a resumed speaker turn; effort low.
    s1 = [t for t in rt.turns if t["session"] == rt.turns[0]["session"]]
    assert [t["resume"] for t in s1] == [False, True]
    assert all(t["effort"] == "low" and not t["schema"] for t in rt.turns)


def test_lean_run_failed_chapter_does_not_block_and_goes_stale():
    rt = Scripted(fail_story_for={"Livesey walked"})
    out = run([chapter(1, CH1), chapter(2, CH2), chapter(3, CH3)], L.Lean(pack=False, threads=True), rt)
    assert out[2]["ok"] is False
    assert out[3]["ok"] is True
    # Chapter 2 failed, so chapter 1's storyline is stale for chapter 3: label
    # only, no note and no tail.
    st3 = [t for t in rt.turns if t["tag"] == "story" and "And then?" in t["user"]][0]["user"]
    assert "not analysed yet" in st3 and "Jim Hawkins at the stockade." not in st3
    assert out[3]["tail_from"] is None


def test_lean_run_pack_left_out_chapter_runs_alone():
    class Drop(Scripted):
        dropped = False

        async def turn(self, system, user, **kw):
            res = await super().turn(system, user, **kw)
            if "Give the story analysis" in user and "=== Chapter" in user and not Drop.dropped:
                Drop.dropped = True
                res["chapters"] = res["chapters"][:1]
            return res
    rt = Drop()
    out = run([chapter(1, CH1), chapter(2, CH2)], L.Lean(threads=True), rt)
    assert out[1]["ok"] and out[2]["ok"]
    stories = [t for t in rt.turns if t["tag"] == "story"]
    assert len(stories) == 2 and "=== Chapter 2 ===" in stories[0]["user"]
    # Paragraph numbers are global in the pack and map back per chapter.
    assert out[1]["speakers"] == {"1": "Jim Hawkins", "2": "Long John Silver"}


def test_lean_run_switches_off_to_production_calls():
    rt = Scripted()
    lean = L.Lean(session=False, prompt_json=True, compact=True, effort_low=False, pack=False)
    out = run([chapter(1, CH1)], lean, rt)
    assert all(t["session"] is None and t["effort"] == "medium" for t in rt.turns)
    sp = [t for t in rt.turns if t["tag"] == "speakers"][0]["user"]
    assert "[1] “Where is the map?”" in sp          # text sent again without a session
    assert "thread_id" not in out[1]
    assert L.Lean(prompt_json=False).effective().compact is False


def test_lean_run_cli_error_in_speakers_never_hangs_the_storyline():
    class Boom(Scripted):
        async def turn(self, system, user, **kw):
            if "Who speaks" in user and "Known cast" in user and not any(
                    t["tag"] == "speakers" for t in self.turns):
                self.turns.append({"tag": "speakers", "user": user, **kw})
                raise RuntimeError("claude CLI: usage limit")
            return await super().turn(system, user, **kw)
    out = asyncio.run(asyncio.wait_for(asyncio.to_thread(
        run, [chapter(1, CH1), chapter(2, CH2), chapter(3, CH3)], L.Lean(pack=False, threads=True), Boom()),
        timeout=10))
    assert out[1]["speaker_parts_failed"] == 1 and out[1]["speakers"] == {}
    assert out[3]["ok"] and out[3]["speakers"]


def test_cast_line_no_cap_8_aliases_in_text_first():
    kal = {"name": "Kaladin", "aliases": ["Kal", "Lordling", "Captain", "Bridgeleader",
                                          "Stormblessed", "Highmarshal", "Windrunner",
                                          "Kaladin Stormblessed"]}
    words = I.text_words(["“Stormblessed!” they shouted. Kaladin Stormblessed raised a hand."])
    line = L.cast_line([kal], words, I.grounded, I.alias_grounded)
    shown = line.split("(also ")[1].rstrip(")").split(", ")
    assert len(shown) == 8 and shown[:2] == ["Stormblessed", "Kaladin Stormblessed"]
    # 200 known characters: only the ones this text names are sent, however
    # long ago they appeared; production's line keeps the first 60 known.
    cast = [{"name": "Ex" + "abcdefghij"[i // 20] + "klmnopqrstuvwxyzabcd"[i % 20], "aliases": []}
            for i in range(200)] + [
        {"name": "Szeth", "aliases": ["Truthless"]}]
    words = I.text_words(["The Truthless walked in. Exhp bowed."])
    assert L.cast_line(cast, words, I.grounded, I.alias_grounded) == \
        "Known cast: Exhp; Szeth (also Truthless)"
    assert "Szeth" not in I._cast_line(cast)
    assert L.cast_line(cast, I.text_words(["Nobody."]), I.grounded, I.alias_grounded) == \
        "Known cast: (none named in this text)"
    # A full name the text uses only in part still counts (the guard's rule).
    assert "Kaladin" in L.cast_line([{"name": "Kaladin Stormblessed", "aliases": []}],
                                    I.text_words(["Kaladin ran."]), I.grounded, I.alias_grounded)


def test_front_matter_entry_may_have_empty_summary():
    assert L.validate_entry(I, {"story": False, "summary": "", "characters": []}, 0)["story"] is False
    with pytest.raises(I.InvalidOutput):
        L.validate_entry(I, {"story": True, "summary": "", "characters": [], "mood_tags": []}, 0)


def test_usage_delta_from_cumulative_resume_totals():
    first = {"cost": 0.0051, "input": 14645, "cache_read": 1783, "cache_write": 14381, "output": 1400}
    second = {"cost": 0.007, "input": 14647, "cache_read": 17232, "cache_write": 16889, "output": 3958}
    d = L.usage_delta(first, second)
    assert d["output"] == 2558 and d["input"] == 2 and abs(d["cost"] - 0.0019) < 1e-9
    assert L.usage_delta(None, first) == first


def test_prompt_asks_names_not_numbers_and_skips_epigraphs_and_unnamed():
    sp = L.system_prompt(I, L.Lean())
    assert '[<paragraph>, "<name>"]' in sp and "cast number" not in sp
    assert "epigraph" in sp and "the talkative slave" in sp


def test_pack_with_one_bad_entry_reruns_only_that_chapter():
    class Bad(Scripted):
        async def turn(self, system, user, **kw):
            res = await super().turn(system, user, **kw)
            if "=== Chapter 2 ===" in user:
                res["chapters"][1]["summary"] = ""      # invalid story entry
            return res
    rt = Bad()
    out = run([chapter(1, CH1), chapter(2, CH2)], L.Lean(threads=True), rt)
    assert out[1]["ok"] and out[2]["ok"]
    stories = [t for t in rt.turns if t["tag"].startswith("story")]
    assert len(stories) == 2          # the pack once, then chapter 2 alone: no retry turn


def test_seeded_run_continues_storyline_and_cast_without_rerunning():
    rt1 = Scripted()
    first = run([chapter(1, CH1), chapter(2, CH2)], L.Lean(pack=False, threads=True), rt1)
    rt2 = Scripted()
    sink = io.StringIO()
    chs = json.loads(json.dumps([chapter(1, CH1), chapter(2, CH2), chapter(3, CH3)]))
    asyncio.run(L.LeanRun(I, rt2, chs, sink, L.Lean(pack=False, threads=True), seed=first).run())
    out = {r["chapter"]: r for r in map(json.loads, sink.getvalue().splitlines())}
    assert list(out) == [3]                      # only the new chapter is run and written
    story = [t for t in rt2.turns if t["tag"] == "story"]
    assert len(story) == 1
    u = story[0]["user"]
    assert "Jim Hawkins" in u.split("The chapter.")[0]            # known cast loaded
    assert "T1 Jim Hawkins/present" in u and "Livesey/present" in u   # storylines loaded
    assert "Jim Hawkins at the stockade." in u                    # fresh note of chapter 1
    assert out[3]["tail_from"] == 1                               # tail from the seeded chapter
    assert "Long John Silver: “In the chest,”" in [t for t in rt2.turns
                                                   if t["tag"] == "speakers"][0]["user"]


def test_resolve_new_label_matches_thread_by_pov_name_and_timeline():
    threads = {"T1": T("T1", "Watson/present", 12), "T2": T("T2", "Kaladin Stormblessed/present", 9),
               "T3": T("T3", "Kaladin Stormblessed/flashback", 8)}
    # The model wrote a fuller name for the same narrator: same storyline.
    assert L.resolve_thread(threads, {"T1"}, "new", "John H. Watson/present", NW)[::2] == \
        ("T1", "matched")
    assert L.resolve_thread(threads, {"T1", "T2"}, "new", "Kaladin/flashback", NW)[0] == "T3"
    # Another POV, or the same POV in another timeline, stays a new storyline.
    assert L.resolve_thread(threads, set(), "new", "Dalinar Kholin/present", NW)[0] == "T4"
    assert L.resolve_thread(threads, set(), "new", "Watson/flashback", NW)[0] == "T4"


def test_prompt_rules_for_completeness_labels_captions_and_names():
    sp = L.system_prompt(I, L.Lean(threads=True))
    assert "list every named person" in sp and "never the word 'Narrator'" in sp
    assert "'Omniscient'" in sp and "[Copyright" in sp and "not a nickname or alias" in sp
    assert L.Lean().think_off is True and L.Lean(think_off=False).effective().think_off is False


def test_single_chapter_entry_accepted_whatever_k_the_model_writes():
    class WrongK(Scripted):
        async def turn(self, system, user, **kw):
            res = await super().turn(system, user, **kw)
            if "Give the story analysis" in user:
                for e in res["chapters"]:
                    e["k"] = 14          # the model copied the chapter number from the title
            return res
    rt = WrongK()
    out = run([chapter(1, CH1)], L.Lean(pack=False, threads=True), rt)
    assert out[1]["ok"] and len([t for t in rt.turns if t["tag"].startswith("story")]) == 1


def test_defaults_are_the_measured_best_settings():
    d = L.Lean()
    assert (d.session, d.big, d.prompt_json, d.compact, d.effort_low, d.think_off, d.pack) == \
        (True,) * 7
    assert d.threads is False and d.prev_summary is False
    assert d.events and d.reask


class Sloppy(Scripted):
    """Writes a summary over the word cap and leaves out one spoken line."""

    async def turn(self, system, user, session=None, **k):
        if "is too long" in user:
            self.turns.append({"tag": k.get("tag"), "user": user, "session": session,
                               "resume": k.get("resume"), "effort": k.get("effort"), "schema": False})
            return {"chapters": [{"k": 1, "summary": "Silver has the map and the boat sails."}]}
        out = await super().turn(system, user, session=session, **k)
        if "chapters" in out:
            out["chapters"][0]["summary"] = "word " * 95
            out["chapters"][0]["events"] = [[1, "Jim asks for the map"]]
        elif "left out" not in user:
            out["s"] = out["s"][:1]
        return out


def test_long_summary_is_shortened_and_skipped_lines_are_asked_again():
    rt = Sloppy()
    # the scripted runtime reads the paragraph numbers from "Who speaks in paragraphs: "
    ask = L.LeanRun.call

    async def call(self, unit, user, schema, validate, tag):
        if "left out" in user:
            nums = user.rsplit(": ", 1)[1]
            user = f"left out\n\n{CAST_LINE}\n\nWho speaks in paragraphs: {nums}"
        return await ask(self, unit, user, schema, validate, tag)
    L.LeanRun.call = call
    try:
        out = run([chapter(1, CH1)], L.Lean(), rt)
    finally:
        L.LeanRun.call = ask
    assert out[1]["summary"] == "Silver has the map and the boat sails."
    assert out[1]["events"] == [[1, "Jim asks for the map"]]
    assert out[1]["speakers"] == {"1": "Jim Hawkins", "2": "Long John Silver"}
    assert out[1]["speaker_lines_missing"] == 0


CAST_LINE = "Known cast: Jim Hawkins (also Jim); Long John Silver (also Silver)"


def test_summary_check_keeps_good_fixes_bad_and_flags_what_fails_twice():
    import check_summaries as C

    class Checker:
        invalid_exc = ValueError

        async def turn(self, system, user, **k):
            out = []
            for i, block in enumerate(user.split("=== Chapter ")[1:], 1):
                s = block.split("to check ---\n")[1]
                bad = "BAD" in s
                out.append({"k": i, "problems": [{"kind": "wrong", "p": 1, "why": "x"}] if bad else [],
                            "summary": ("STILL BAD" if "TWICE" in s else "Better.") if bad else ""})
            return {"chapters": out}

    chs = [{"book": "b", "chapter": n, "summary": s, "paragraphs": ["text"]}
           for n, s in ((1, "Fine."), (2, "BAD"), (3, "BAD TWICE"))]
    got = asyncio.run(C.check(Checker(), chs, "low"))
    assert [(got["b", n]["status"], got["b", n]["summary"]) for n in (1, 2, 3)] == \
        [("ok", "Fine."), ("fixed", "Better."), ("flagged", "BAD TWICE")]
    with pytest.raises(ValueError):
        C.parse({"chapters": [{"k": 1, "problems": []}]}, chs)   # two chapters unanswered


class SmallChecker:
    """Haiku's two questions: objections to each claim, then the editor's verdicts."""
    invalid_exc = ValueError

    def __init__(self, stubborn=False):
        self.stubborn, self.asked = stubborn, []

    async def turn(self, system, user, **k):
        self.asked.append(k["tag"])
        if k["tag"] == "claims":
            told = user.split("to check ---\n")[1]
            wrong = "rides" in told or self.stubborn
            return {"events": [[1, "Jim runs beside the horse"]],
                    "claims": [["Jim goes to the squire", 1, "ran with", "wrong" if wrong else "ok"]],
                    "missing": [["a hat falls off", 0]]}
        n = 1 if self.stubborn else 2
        if "(wrong)" not in user:
            return {"verdicts": [[1, "drop", "a detail"]], "edits": []}
        return {"verdicts": [[1, "fix", "he runs"], [2, "drop", "a detail"]][:2],
                "edits": [[n, "Jim runs beside Mr. Dance." if n == 2 else f"Try {len(self.asked)}."]]}


def test_haiku_check_replaces_only_the_faulty_sentence():
    import check_summaries as C
    ch = {"book": "b", "chapter": 1, "paragraphs": ["A hat fell.", "Jim ran with the stirrup."]}
    was = "Mr. Dance sets off. Jim rides with Mr. Dance. They reach the hall."
    rt = SmallChecker()
    got = asyncio.run(C.check_small(rt, [{**ch, "summary": was}], "medium"))["b", 1]
    assert got["summary"] == "Mr. Dance sets off. Jim runs beside Mr. Dance. They reach the hall."
    assert got["status"] == "fixed" and got["was"] == was and len(got["problems"]) == 1
    assert rt.asked == ["claims", "edit", "claims"]   # a rewrite is not tested for missing details

    ok = asyncio.run(C.check_small(SmallChecker(), [{**ch, "summary": "Jim runs. They arrive."}], "medium"))
    assert ok["b", 1]["status"] == "ok" and ok["b", 1]["summary"] == "Jim runs. They arrive."
    bad = asyncio.run(C.check_small(SmallChecker(True), [{**ch, "summary": was}], "medium"))["b", 1]
    assert bad["status"] == "flagged" and bad["was"] == was


def test_a_reply_with_a_wrong_bracket_is_mended_not_paid_for_again():
    good = {"chapters": [{"k": 1, "cast": [["Ann", [], ["a [b] \"c\""]], ["Bob", [], []]]},
                         {"k": 2, "cast": [["Cy", [], []]]}]}
    text = json.dumps(good, separators=(",", ":"))
    first = text.index(',{"k":2')
    assert L.parse_json_text(text) == good
    for bad in (text[:first - 2] + text[first - 1:],          # the cast list never closed
                text[:first] + "]}" + text[first:],           # closed twice
                text.replace(']],["Bob"', ']]],["Bob"')):     # closed before its last row
        assert bad != text and L.parse_json_text(bad) == good
    # cut off: only the complete chapter counts, the run asks for the other again
    assert [c["k"] for c in L.parse_json_text(text[:-25])["chapters"]] == [1]
