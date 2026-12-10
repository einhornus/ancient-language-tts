"""Middle English IPA → Modern English respelling, by rule.

Implements `data/enm/respelling/en.txt`.
"""

from __future__ import annotations

from ._common import Item, Word, flat, parse_ipa, render, with_capitals

_VOWEL = {
    "a": "ah", "aː": "ah", "ɛ": "eh", "ɛː": "eh", "eː": "ey", "ɪ": "ih", "iː": "ee",
    "ɔ": "aw", "ɔː": "aw", "oː": "oh", "ʊ": "uh", "uː": "oo", "ə": "uh",
    "æi": "eye", "au": "ow", "ɔu": "oh", "iu": "yoo", "ɛu": "ew", "ɔi": "oy",
    "i": "ee", "u": "oo", "æ": "a",
}
_CONS = {
    "j": "y", "θ": "th", "ð": "th", "ʃ": "sh", "tʃ": "ch", "dʒ": "j",
    "x": "kh", "ç": "kh", "ʍ": "hw", "ʒ": "zh",
}


def respell(ipa: str, text: str | None = None) -> str:
    """Respell a Middle English IPA line for an English reader.

    With `text`, the Middle English spelling of that line, each word keeps
    the capital (or not) of its word in the original.
    """
    return spell_items(with_capitals(parse_ipa(ipa), text))


def spell_items(items: list[Item]) -> str:
    return render(items, spell_word)


def spell_word(word: Word) -> str:
    phones = flat(word)
    out: list[str] = []
    for k, (ph, si) in enumerate(phones):
        if ph in _VOWEL:
            out.append(_VOWEL[ph])
        elif ph == "ŋ":
            nxt = phones[k + 1] if k + 1 < len(phones) else None
            # ŋg in one syllable is ng; ŋ.g is ngg; ŋk is nk.
            if nxt and ((nxt[0] == "g" and nxt[1] == si) or nxt[0] == "k"):
                out.append("n")
            else:
                out.append("ng")
        else:
            out.append(_CONS.get(ph, ph))
    return "".join(out)
