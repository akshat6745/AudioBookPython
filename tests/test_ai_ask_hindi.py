"""Ask on Hindi books: questions stay distinct, printed endings don't hide a
word from search, and characters are found by the name people type."""
import sqlite3

from app.services.ai import ask


def test_hindi_questions_have_their_own_saved_answers():
    pos = ask.Position(5, 3)
    keys = {ask.cache_key("b", pos, q) for q in ("मन्थरा कौन है?", "रावण कौन है?", "राम कहाँ गए?")}
    assert len(keys) == 3
    assert ask.normalise("Who is Kelsier?") == "who is kelsier"
    assert ask.normalise("मन्थरा कौन है?") == ask.normalise(" मन्थरा  कौन है ")


def test_search_finds_words_with_endings_and_not_lookalikes():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(x, tokenize='porter')")
    lines = ["मन्थराको देखकर", "श्रीरामके वनवासकी बात", "वीर मैं आया", "रावणने कहा", "हनुमान्जीने कहा"]
    db.executemany("INSERT INTO t VALUES (?)", [(ask.index_text(x),) for x in lines])

    def find(q):
        return [lines[r[0] - 1] for r in db.execute("SELECT rowid FROM t WHERE t MATCH ?", [ask.fts_query(q)])]
    assert find("राम कौन हैं?") == [lines[1]]
    assert find("वनवास क्यों हुआ?") == [lines[1]]
    assert find("मन्थरा ने क्या किया?") == [lines[0]]
    assert find("हनुमान") == [lines[4]]


def test_english_text_and_keywords_are_unchanged():
    assert ask.index_text("Kelsier's earring") == "Kelsier's earring"
    assert ask.keywords("What is Kelsier's plan?") == ["kelsier", "plan"]


def test_names_and_glossary_in_hindi():
    cast = [{"name": "राजा दशरथ", "aliases": [], "role": "अयोध्या के राजा", "facts": ["राम के पिता हैं।"], "first_chapter": 6},
            {"name": "राजा जनक", "aliases": [], "role": "मिथिला के राजा", "facts": ["सीता के पिता हैं।"], "first_chapter": 55}]
    assert [c["name"] for c in ask.named_in("राजा दशरथकी मृत्यु कैसे हुई?", cast)] == ["राजा दशरथ"]
    hit = ask.glossary("दशरथ कौन हैं?", cast)
    assert hit and hit.answer == "राजा दशरथ: अयोध्या के राजा। राम के पिता हैं।"
    assert ask.glossary("राम का भाई कौन है?", cast) is None


def test_kinds_of_question_in_hindi():
    assert ask.is_big_picture("अब तक की कहानी बताओ")
    assert ask.is_just_happened("अभी क्या हुआ?")
    assert not ask.is_big_picture("रावण कौन है?")
