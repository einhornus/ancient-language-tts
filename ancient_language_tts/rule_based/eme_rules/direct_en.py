"""Early Modern English spelling → modern English respelling, in one pass.

The spelling analysis of `ipa.analyze` (lexical sets, syllables, verse)
gives each word's 1600 sounds; `respell_en.spell_word` compares them with
the word's modern spelling and replaces only the letters of changed sounds
(`respelling/en.txt`). No IPA line is built or parsed.
"""

from __future__ import annotations

from .ipa import Word, analyze
from .respell_en import join, spell_word


def to_english(text: str) -> str:
    """Respell Early Modern English `text` for a modern English voice."""
    pieces: list[tuple[str, bool | None]] = []
    for item in analyze(text):
        if isinstance(item, Word):
            pieces.append((spell_word(item.src, item.syllables()), item.cap))
        else:
            pieces.append((item, None))
    return join(pieces)
