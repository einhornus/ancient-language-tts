"""Middle English IPA → Modern Dutch respelling, by rule.

Implements `data/enm/respelling/nl.txt`.
"""

from __future__ import annotations

from ._common import VOWELS, Item, Word, flat, parse_ipa, render, with_capitals

_LONG = {"ɛː": "ê", "ɔː": "ô", "iː": "ie", "uː": "oe"}
_SHORT = {"a": "a", "ɛ": "e", "ɪ": "i", "ɔ": "o", "ʊ": "oe", "i": "ie", "u": "oe", "æ": "e"}
_CONS = {
    "θ": "th", "ð": "dh", "x": "ch", "ç": "ch", "ʍ": "hw",
    "ʃ": "sj", "ʒ": "zj", "tʃ": "tsj", "dʒ": "dzj",
}
# Spellings that may be doubled to close a short vowel (th → tth, dh → ddh).
_DOUBLE_OK = frozenset("bdfgklmnprstvz") | {"sj", "th", "dh", "zj"}
# A Dutch syllable can begin with these + l/r.
_ONSET_FIRST = frozenset("pbtdkgfv")
_ACUTE = {"a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú"}
_VOWEL_LETTERS = frozenset("aeiouáéíóúêôëè")
_EI = ("ei", "éí")
# Short vowels that must stand in a closed Dutch syllable when stressed.
_CLOSE = ("a", "ɛ", "ɪ", "ɔ")


def respell(ipa: str, text: str | None = None) -> str:
    """Respell a Middle English IPA line for a Dutch reader.

    With `text`, the Middle English spelling of that line, each word keeps
    the capital (or not) of its word in the original.
    """
    return spell_items(with_capitals(parse_ipa(ipa), text))


def spell_items(items: list[Item]) -> str:
    return render(items, spell_word)


def spell_word(word: Word) -> str:
    sylls = word.syllables
    phones = flat(word)
    stress = word.stress_index()
    accent = stress is not None and stress > 0
    last_of = {}
    for k, (_ph, si) in enumerate(phones):
        last_of[si] = k
    out: list[str] = []
    double_next = False
    for k, (ph, si) in enumerate(phones):
        prv = phones[k - 1] if k else None
        nxt = phones[k + 1] if k + 1 < len(phones) else None
        if ph in VOWELS:
            open_ = last_of[si] == k
            more = si + 1 < len(sylls)
            vowel_next = nxt is not None and nxt[0] in VOWELS
            stressed = sylls[si].stressed
            sp = _vowel(ph, open_, more, vowel_next, out)
            if ph == "ɛ" and (
                (accent and si == stress)
                or (nxt is not None and nxt[0] == "r" and nxt[1] == si)
            ):
                sp = "è"
            if ph in _CLOSE and more and (stressed or (ph == "ɛ" and open_)):
                double_next = _needs_double(sylls, si, open_, stressed)
            if accent and si == stress:
                sp = _acute(sp)
            # Hiatus: /i/ or /iː/ before a full vowel is ie + j.
            if ph in ("i", "iː") and vowel_next and nxt[0] != "ə":
                sp += "j"
            out.append(sp)
            continue
        if ph == "ŋ":
            same_g = nxt is not None and nxt[0] == "g" and nxt[1] == si
            sp = "n" if same_g or (nxt is not None and nxt[0] == "k") else "ng"
        else:
            sp = _CONS.get(ph, ph)
        if nxt is not None and nxt[0] == ph and nxt[1] != si and len(sp) > 1:
            sp = sp[0]  # a geminate digraph doubles its first letter: θ.θ → tth
            double_next = False
        if double_next:
            if sp in _DOUBLE_OK:
                sp = sp[0] + sp
            double_next = False
        out.append(sp)
    return "".join(out)


def _vowel(ph: str, open_: bool, more: bool, vowel_next: bool, out: list[str]) -> str:
    if ph == "aː":
        return "aa"
    if ph == "eː":
        return "e" if open_ and more else "ee"
    if ph == "oː":
        return "o" if open_ else "oo"
    if ph in _LONG:
        return _LONG[ph]
    if ph in _SHORT:
        return _SHORT[ph]
    if ph == "ə":
        # After w, j, or ei (a glide), as in Dutch eieren: no diaeresis.
        if out and out[-1] and out[-1][-1] in _VOWEL_LETTERS and not out[-1].endswith(_EI):
            return "ë"
        return "e"
    if ph == "æi":
        return "ei"
    if ph == "au":
        return "auw" if vowel_next else "au"
    if ph == "ɔu":
        return "ouw" if vowel_next else "ou"
    if ph == "iu":
        return "ieuw"
    if ph == "ɛu":
        return "eeuw"
    if ph == "ɔi":
        return "oj" if vowel_next else "oi"
    return ""


def _needs_double(sylls, si: int, open_: bool, stressed: bool) -> bool:
    """Close a short vowel's Dutch syllable by doubling the next consonant."""
    onset = sylls[si + 1].phones
    if not onset or onset[0] in VOWELS:
        return False
    if open_:
        return True
    if not stressed:
        return False
    phones = sylls[si].phones
    vi = max(i for i, p in enumerate(phones) if p in VOWELS)
    coda = phones[vi + 1:]
    return (
        len(coda) == 1
        and coda[0] != onset[0]
        and coda[0] in _ONSET_FIRST
        and onset[0] in ("l", "r")
    )


def _acute(sp: str) -> str:
    if sp.endswith(("ieuw", "eeuw")):
        base, glide = sp[:-2], sp[-2:]
    elif sp in ("auw", "ouw"):
        base, glide = sp[:-1], "w"
    elif sp == "oj":
        base, glide = "o", "j"
    else:
        base, glide = sp, ""
    return "".join(_ACUTE.get(ch, ch) for ch in base) + glide
