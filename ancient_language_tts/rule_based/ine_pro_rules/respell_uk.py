"""Proto-Indo-European IPA → Ukrainian respelling, by rule.

Implements `data/ine-pro/respelling/uk.txt`: Cyrillic letters, a combining
acute (U+0301) after the vowel letter of the stressed syllable, х for /χ/,
г for /ɣʷ/, nothing for /ʔ/, ґ for every /g/, the palatovelars written as
plain к ґ, и for /ə/ and before a syllabic resonant, в for /w/ and /u̯/,
й for /i̯/, and /j/ folded into я є ю ї (’ after a consonant letter).
"""

from __future__ import annotations

import re
import unicodedata

ACUTE = "́"
PAUSES = ",!?."

_TOKENS = (
    "gʲʱ", "gʷʱ", "kʲ", "gʲ", "kʷ", "gʷ", "bʱ", "dʱ", "gʱ", "ɣʷ",
    "aː", "eː", "iː", "oː", "uː", "i̯", "u̯",
    "r̩", "l̩", "m̩", "n̩",
    "a", "e", "i", "o", "u", "ə",
    "p", "b", "t", "d", "k", "g", "s", "z", "m", "n", "ŋ", "l", "r", "j", "w",
    "ʔ", "χ", "ˈ", ".",
)
_TOKEN_RE = re.compile("|".join(
    re.escape(unicodedata.normalize("NFD", t)) for t in sorted(_TOKENS, key=len, reverse=True)))

# Vowels: length is dropped; /ə/ is и.
_VOWELS = {
    "a": "а", "aː": "а", "e": "е", "eː": "е", "i": "і", "iː": "і",
    "o": "о", "oː": "о", "u": "у", "uː": "у", "ə": "и",
}
# /j/ + vowel, as one iotated letter (or й + о).
_IOTATED = {"а": "я", "е": "є", "у": "ю", "і": "ї", "о": "йо", "и": "йи"}
_RESONANT = {"r̩": "р", "l̩": "л", "m̩": "м", "n̩": "н"}
_CONSONANTS = {
    "p": "п", "b": "б", "t": "т", "d": "д", "k": "к", "g": "ґ", "s": "с", "z": "з",
    "m": "м", "n": "н", "ŋ": "н", "l": "л", "r": "р", "w": "в",
    "kʷ": "кв", "gʷ": "ґв", "gʷʱ": "ґв", "bʱ": "б", "dʱ": "д", "gʱ": "ґ",
    "kʲ": "к", "gʲ": "ґ", "gʲʱ": "ґ",
    "χ": "х", "ɣʷ": "г", "ʔ": "",
    "i̯": "й", "u̯": "в",
}
_NUCLEI = frozenset(_VOWELS) | frozenset(_RESONANT)
_CYR_VOWELS = frozenset("аеиіоуяєюї")


def respell(ipa: str, text: str | None = None) -> str:
    """Respell a Proto-Indo-European IPA line in Ukrainian spelling.

    With `text`, the source spelling of the line, each word keeps the case
    of its first letter there (uk.txt: keep the capitalization of the
    original). Without it, or when the words cannot be paired, a line that
    is a sentence starts with a capital and so does the word after . ! ?
    """
    items: list[tuple[str, str]] = []  # ("w", spelled) / ("p", mark)
    for raw in unicodedata.normalize("NFC", ipa.strip()).split():
        core = raw.rstrip(PAUSES)
        if core:
            spelled = spell_word(core)
            if spelled:
                items.append(("w", spelled))
        for mark in raw[len(core):]:
            items.append(("p", mark))
    capitals = source_capitals(text, sum(1 for k, _ in items if k == "w")) if text else None
    return render(items, capitals)


def source_capitals(text: str, count: int) -> list[bool] | None:
    """For each word of `text`, whether it starts with a capital; None if
    `text` does not have `count` words."""
    from .analysis import analyze, tokenize

    caps = [raw.lstrip("*-'’\"")[:1].isupper()
            for kind, raw in tokenize(text) if kind == "word" and analyze(raw).syllables]
    return caps if len(caps) == count else None


def render(items: list[tuple[str, str]], capitals: list[bool] | None) -> str:
    """Join words and pauses, capitalizing by `capitals` or by sentence."""
    sentence = any(k == "p" and v in ".!?" for k, v in items)
    out: list[str] = []
    start = sentence
    n = 0
    for kind, value in items:
        if kind == "p":
            if out and out[-1] == " ":
                out.pop()
            out += [value, " "]
            if value in ".!?":
                start = sentence
            continue
        cap = capitals[n] if capitals is not None else start
        n += 1
        start = False
        if cap:
            value = value[0].upper() + value[1:]
        out += [value, " "]
    return unicodedata.normalize("NFC", "".join(out).strip())


def spell_word(ipa_word: str) -> str:
    """One IPA word (with ˈ and .) in Ukrainian letters."""
    phones: list[tuple[str, int]] = []  # (token, syllable index)
    syllable = 0
    stress: int | None = None
    for tok in _TOKEN_RE.findall(unicodedata.normalize("NFD", ipa_word)):
        tok = unicodedata.normalize("NFC", tok)
        if tok == ".":
            syllable += 1
        elif tok == "ˈ":
            if phones:
                syllable += 1
            stress = syllable
        else:
            phones.append((tok, syllable))
    # The stress mark goes on the first nucleus of the stressed syllable.
    marked = next((k for k, (tok, syl) in enumerate(phones)
                   if syl == stress and tok in _NUCLEI), -1)

    out: list[str] = []
    for k, (tok, _syl) in enumerate(phones):
        nxt = phones[k + 1][0] if k + 1 < len(phones) else ""
        acute = ACUTE if k == marked else ""
        if tok in _VOWELS:
            letter = _VOWELS[tok]
            if out and out[-1] == "\0j":  # /j/ + vowel
                out.pop()
                after_consonant = _consonant_letter("".join(out))
                if after_consonant and letter == "о":
                    out.append("ьйо")
                elif after_consonant:
                    out.append("’" + _IOTATED[letter])
                else:
                    out.append(_IOTATED[letter])
            else:
                out.append(letter)
            out.append(acute)
        elif tok in _RESONANT:
            out += ["и", acute, _RESONANT[tok]]
        elif tok == "j":
            out.append("\0j" if nxt in _VOWELS else "й")
        else:
            out.append(_CONSONANTS[tok])
    return "".join(x for x in out if x)


def _consonant_letter(piece: str) -> bool:
    """True when the last written letter of `piece` is a consonant."""
    letters = [c for c in piece if c.isalpha()]
    return bool(letters) and letters[-1] not in _CYR_VOWELS
