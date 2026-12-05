"""Alias snowball in the carried-forward cast (Dreadgod run: Ozriel took
'Dross', Lindon took 'Charity', Suriel absorbed Yerin, Malice, Reigan Shen...).
Characters merge by name only, never through shared aliases or chains."""
from app.services.ai.insights import (
    MAX_ALIASES, alias_grounded, merge_characters, text_words,
)


def ch(*chars):
    return [{"name": n, "aliases": list(a), "role": "", "voice_hint": "", "facts": []}
            for n, *a in chars]


def by_name(cast):
    return {c["name"]: c for c in cast}


# Four chapters, each one model output, as known_cast merges them.
CHAPTERS = [
    ch(("Ozriel", "the Reaper"), ("Dross",), ("Lindon", "Sage of Twin Stars")),
    # The model wrongly gives Ozriel the alias 'Dross' (Dross is separate).
    ch(("Ozriel", "the Reaper", "Dross"), ("Charity", "Aunt Charity", "Sage of the Silver Heart")),
    # Lindon is wrongly given Charity's title; Yerin and Suriel share 'the Phoenix'.
    ch(("Lindon", "Sage of the Silver Heart"), ("Yerin", "the Phoenix"), ("Dross",)),
    ch(("Suriel", "the Phoenix"), ("Charity",), ("Yerin",), ("Dross",), ("Ozriel",)),
]


def test_no_snowball_across_chapters():
    cast = by_name(merge_characters(CHAPTERS))
    assert {"Ozriel", "Dross", "Lindon", "Charity", "Yerin", "Suriel"} <= set(cast)
    assert "Dross" not in cast["Ozriel"]["aliases"]          # alias equal to another character
    assert "the Reaper" in cast["Ozriel"]["aliases"]
    assert not {"Charity", "Aunt Charity"} & set(cast["Lindon"]["aliases"])
    assert "Yerin" not in cast["Suriel"]["aliases"]


def test_snowball_does_not_grow_when_the_cast_is_carried_forward():
    """Like analyse_story: each chapter merges the known cast with its output,
    then known_cast merges the stored rows for the next chapter."""
    rows = []
    for chapter in CHAPTERS:
        cast = merge_characters(rows)
        rows.append(merge_characters([cast, chapter])[:len(chapter) + len(cast)])
    final = by_name(merge_characters(rows))
    for name, c in final.items():
        others = set(final) - {name}
        assert not others & set(c["aliases"]), (name, c["aliases"])


def test_merges_are_not_transitive():
    """A declares B, B declares C: C must not join A through B."""
    cast = by_name(merge_characters([ch(("Kelsier", "the Survivor")),
                                     ch(("the Survivor", "Lord Ruler's foe", "Marsh")),
                                     ch(("Marsh",))]))
    assert "Marsh" in cast and "Marsh" not in cast["Kelsier"]["aliases"]


def test_real_aliases_still_merge():
    cast = merge_characters([ch(("Kelsier", "the Survivor")), ch(("the Survivor",)),
                             ch(("Kell", "Kelsier"))])
    assert [c["name"] for c in cast] == ["Kelsier"]
    assert {"the Survivor", "Kell"} <= set(cast[0]["aliases"])


def test_separately_listed_characters_never_merge():
    """Same chapter lists both: they are different people, whatever an alias says."""
    cast = by_name(merge_characters([ch(("Ozriel", "Dross"), ("Dross",))]))
    assert set(cast) == {"Ozriel", "Dross"} and cast["Ozriel"]["aliases"] == []


def test_alias_cap_and_grounding():
    many = ch(("Yerin", *[f"Title{i}" for i in range(20)]))
    assert len(merge_characters([many])[0]["aliases"]) == MAX_ALIASES
    words = text_words(["Aunt Charity smiled at the Sage."])
    assert alias_grounded("Aunt Charity", words)
    assert not alias_grounded("the Phoenix", words)
    assert not alias_grounded("the", words)


def test_a_title_two_characters_claim_is_dropped_from_both():
    cast = by_name(merge_characters([ch(("Lindon", "Sage of the Silver Heart", "Void Sage"),
                                        ("Charity", "Sage of the Silver Heart"))]))
    assert cast["Lindon"]["aliases"] == ["Void Sage"] and cast["Charity"]["aliases"] == []
