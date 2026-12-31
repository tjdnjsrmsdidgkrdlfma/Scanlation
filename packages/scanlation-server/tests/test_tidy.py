"""Tidying Korean translations: what is dropped, and what has to survive."""
from __future__ import annotations

from app.tidy import tidy, tidy_text


def test_gloss_the_page_does_not_have_is_dropped():
    assert tidy_text("今日モンハンやる？", "오늘 몬헌(몬스터 헌터) 할 거지?") == "오늘 몬헌 할 거지?"
    assert tidy_text("オトコノコ", "오토코노코 (여장남자)") == "오토코노코"


def test_brackets_the_page_has_survive():
    assert tidy_text("胃腸（いちょう）の日", "위장(胃腸)의 날") == "위장(胃腸)의 날"
    assert tidy_text("すごい笑", "대단하네 (웃음)") == "대단하네 (웃음)"


def test_gloss_explaining_untranslated_japanese_survives():
    assert tidy_text("じっくり混ぜる", "じっくり(천천히) 섞는다") == "じっくり(천천히) 섞는다"
    assert tidy_text("くるの", "くる (온다) 는 거") == "くる (온다) 는 거"


def test_sound_marks_are_dropped():
    assert tidy_text("えー？", "에ー?") == "에?"
    assert tidy_text("うるさい…っ！", "시끄러워…っ!") == "시끄러워…!"
    assert tidy_text("まさか・・・ッ", "설마・・・ッ") == "설마・・・"
    assert tidy_text("待ってー違う", "잠깐ー아니야") == "잠깐 아니야"


def test_marks_inside_a_japanese_word_survive():
    for text in ("3っさく工房", "グローバルローンチ", "ハッピー"):
        assert tidy_text(text, text) == text


def test_text_that_is_only_marks_is_not_blanked():
    assert tidy_text("ーーー", "ーーー") == "ーーー"
    assert tidy_text("ふふ", "(웃음)") == "(웃음)"


def test_only_korean_is_touched_and_the_input_is_not_mutated():
    items = [{"bounds": [0, 0, 1, 1], "source": "えー", "destination": "에ー"}]
    assert tidy(items, "en") == items
    assert tidy(items, "ko") == [{"bounds": [0, 0, 1, 1], "source": "えー", "destination": "에"}]
    assert items[0]["destination"] == "에ー"


TESTS = [
    test_gloss_the_page_does_not_have_is_dropped,
    test_brackets_the_page_has_survive,
    test_gloss_explaining_untranslated_japanese_survives,
    test_sound_marks_are_dropped,
    test_marks_inside_a_japanese_word_survive,
    test_text_that_is_only_marks_is_not_blanked,
    test_only_korean_is_touched_and_the_input_is_not_mutated,
]

if __name__ == "__main__":
    import sys

    from tests.helpers import run

    sys.exit(run(TESTS, "test_tidy"))
