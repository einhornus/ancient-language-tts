"""Proto-Indo-European spelling → Ukrainian respelling, from the spelling.

Reads each word's phonemes, syllables and accent from the spelling
(`analysis`), writes that one word's phones (`ipa.word_ipa`) and spells
them in Ukrainian letters (`respell_uk.spell_word`), following
`respelling/uk.txt`. Each word keeps the case of its first letter in the
source. The result is the same as `respell_uk.respell(ipa.to_ipa(text), text=text)`.
"""

from __future__ import annotations

from .analysis import analyze, tokenize
from .ipa import word_ipa
from .respell_uk import render, spell_word


def to_ukrainian(text: str) -> str:
    """Respell Proto-Indo-European `text` in Ukrainian."""
    items: list[tuple[str, str]] = []
    capitals: list[bool] = []
    for kind, raw in tokenize(text):
        if kind == "pause":
            items.append(("p", raw))
            continue
        word = analyze(raw)
        if not word.syllables:
            continue
        spelled = spell_word(word_ipa(word))
        if spelled:
            items.append(("w", spelled))
            capitals.append(raw.lstrip("*-'’\"")[:1].isupper())
    return render(items, capitals)
