"""Tidy Korean translations on their way out to the client.

The translator adds glosses the page doesn't have (``도게자(무릎 꿇고 빌기)``) and
copies Japanese sound marks Korean doesn't write (``좋아…っ``, ``에ー?``). The cache
keeps what the translator said; every response, cached or fresh, goes through here.
"""
from __future__ import annotations

import re

from .pipeline import ResultItem

# Japanese letters, minus the middle dot ``・`` that sits among the katakana.
_JA = "ぁ-ゖゝゞァ-ヺー-ヿ々一-鿿"
# The long-vowel mark (a recognizer also reads a dash as one) and the small tsu. Next
# to other Japanese letters they belong to a word left untranslated, and stay.
_SOUND_MARK = re.compile(rf"(?<![{_JA}])[ーっッ]+(?![{_JA}])")
_MARK_BETWEEN_WORDS = re.compile(r"(?<=[가-힣])[ーっッ]+(?=[가-힣])")
# A gloss right after Japanese letters is that word's only translation, and stays.
_GLOSS = re.compile(rf"(?<![{_JA}])(?<![{_JA}]\s)\s*[(（][^()（）]*[)）]")
# Brackets the page has itself. 笑 is written bare in Japanese and as (웃음) in Korean.
_SOURCE_BRACKET = re.compile("[(（笑]")


def tidy_text(source: str, destination: str) -> str:
    text = _MARK_BETWEEN_WORDS.sub(" ", destination)
    text = _SOUND_MARK.sub("", text)
    if not _SOURCE_BRACKET.search(source):
        text = _GLOSS.sub("", text)
    return text.strip() or destination  # nothing but marks: better as it was than blank


def tidy(items: list[ResultItem], dst: str) -> list[ResultItem]:
    if dst != "ko":
        return items
    return [{**item, "destination": tidy_text(item["source"], item["destination"])} for item in items]
