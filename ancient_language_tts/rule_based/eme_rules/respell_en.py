"""Early Modern English IPA → modern English respelling, by rule.

Implements `data/eme/respelling/en.txt`. The respelling starts from the
modern spelling of each word: every sound the spec lists under "Keep" keeps
its letters, and only the letters of a changed sound are replaced (love
/ˈlʊv/ → loov, day /ˈdɛː/ → deh). To know which letters spell which sound,
the modern spelling is aligned with the IPA (`align`).

`respell(ipa, text=...)` pairs the IPA words with the words of the source
text; `direct_en` passes the source word and the rule IPA of each word to
`spell_word` directly. A word with no source spelling (or an apostrophe
word, which the spec spells from its IPA) is spelled from the IPA alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import _lexicon as L
from .ipa import VOWELS, _normalize

_TOKENS = sorted(VOWELS | {
    "tʃ", "dʒ", "p", "b", "t", "d", "k", "g", "f", "v", "θ", "ð", "s", "z",
    "ʃ", "ʒ", "m", "n", "ŋ", "l", "r", "j", "w", "ʍ", "h",
}, key=len, reverse=True)
_TOKEN_RE = re.compile("|".join(re.escape(t) for t in _TOKENS))
_PAUSES = ",.!?"
_SOURCE_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ'’]+")

Syllables = list[tuple[bool, list[str]]]  # [(stressed, phones)]


# --------------------------------------------------------------------------
# Lines


def respell(ipa: str, text: str | None = None) -> str:
    """Respell an Early Modern English IPA line in modern English letters.

    `text` is the source spelling of the line: the respelling keeps its
    letters where the sound has not changed, and its capitals (spec).
    """
    items: list[tuple] = []
    for raw in ipa.strip().split():
        word = raw.rstrip(_PAUSES)
        if word:
            items.append(("w", _syllables(word)))
        items += [("p", mark) for mark in raw[len(word):]]
    words = [syl for kind, syl in items if kind == "w"]
    sources = _pair(_source_words(text), words) if text else [None] * len(words)
    pieces: list[tuple[str, bool | None]] = []
    k = 0
    for kind, value in items:
        if kind == "p":
            pieces.append((value, None))
            continue
        src = sources[k]
        k += 1
        pieces.append((spell_word(src, value), None if src is None else _capital(src)))
    return join(pieces)


def _syllables(word: str) -> Syllables:
    out: Syllables = []
    stress = False
    for part in re.split("([ˈ.])", word):
        if part in ("ˈ", "."):
            stress = part == "ˈ"
            continue
        if part:
            out.append((stress, _TOKEN_RE.findall(part)))
            stress = False
    return out


def _capital(word: str) -> bool:
    """Whether the word's first letter is a capital ('Havoc → True)."""
    letters = [c for c in word if c.isalpha()]
    return bool(letters) and letters[0].isupper()


def _source_words(text: str) -> list[str]:
    out = []
    for tok in _SOURCE_WORD.findall(text):
        key, _ = _normalize(tok)
        if key.strip("'"):
            out.append(tok)
    return out


def _pair(sources: list[str], words: list[Syllables]) -> list[str | None]:
    """Each IPA word's source word; None where the source has none."""
    if len(sources) == len(words):
        return list(sources)
    n, m = len(sources), len(words)
    skip = 4.0
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            c = cost[i][j]
            if c == inf:
                continue
            if i < n and c + skip < cost[i + 1][j]:
                cost[i + 1][j], back[i + 1][j] = c + skip, (i, j)
            if j < m and c + skip < cost[i][j + 1]:
                cost[i][j + 1], back[i][j + 1] = c + skip, (i, j)
            if i < n and j < m:
                key = re.sub("[^a-z]", "", _normalize(sources[i])[0])
                phones = [p for _s, syl in words[j] for p in syl]
                segs = align(key, phones) if key else None
                pair = 2 * skip if segs is None else min(_last_cost, 2 * skip - 0.1)
                if c + pair < cost[i + 1][j + 1]:
                    cost[i + 1][j + 1], back[i + 1][j + 1] = c + pair, (i, j)
    out: list[str | None] = [None] * m
    i, j = n, m
    while back[i][j] is not None:
        pi, pj = back[i][j]  # type: ignore[misc]
        if pi == i - 1 and pj == j - 1:
            out[pj] = sources[pi]
        i, j = pi, pj
    return out


def join(pieces: list[tuple[str, bool | None]]) -> str:
    """Join words and pause marks.

    A word with a known source capital (True/False) keeps it; a word with
    none (None) is capitalized at the start of a sentence.
    """
    out: list[str] = []
    start = True
    for piece, cap in pieces:
        if piece in _PAUSES:
            if out and out[-1] == " ":
                out.pop()
            out += [piece, " "]
            start = piece in ".!?"
            continue
        if not piece:
            continue
        if cap is None:
            cap = start
        piece = piece[0].upper() + piece[1:] if cap else piece
        start = False
        out += [piece, " "]
    return "".join(out).strip()


# --------------------------------------------------------------------------
# Aligning the modern spelling with the IPA

_CONS: dict[str, list[tuple[tuple[str, ...], float]]] = {
    "tch": [(("tʃ",), 0)], "sch": [(("s", "k"), 0), (("ʃ",), 0.2)],
    "ch": [(("tʃ",), 0), (("k",), 0.1), (("ʃ",), 0.2)], "sh": [(("ʃ",), 0)],
    "th": [(("θ",), 0), (("ð",), 0), (("t",), 0.3)], "ph": [(("f",), 0)],
    "wh": [(("ʍ",), 0), (("h",), 0), (("w",), 0.1)],
    "gh": [(("f",), 0), (("g",), 0), ((), 0)], "ck": [(("k",), 0)],
    "dg": [(("dʒ",), 0)], "qu": [(("k", "w"), 0), (("k",), 0.2)],
    "gu": [(("g",), 0.3), (("g", "w"), 0.3)],
    "ng": [(("ŋ",), 0), (("ŋ", "g"), 0), (("n",), 0.2), (("n", "dʒ"), 0), (("n", "g"), 0.2)],
    "nk": [(("ŋ", "k"), 0), (("n", "k"), 0.2)],
    "gn": [(("g", "n"), 0.1), (("n",), 0.1)], "kn": [(("k", "n"), 0), (("n",), 0.1)],
    "wr": [(("w", "r"), 0), (("r",), 0.1)], "mb": [(("m",), 0.1)], "mn": [(("m",), 0.1)],
    "bt": [(("t",), 0.1)], "rh": [(("r",), 0)], "ps": [(("s",), 0.3)],
    "x": [(("k", "s"), 0), (("g", "z"), 0), (("z",), 0.1), (("k", "ʃ"), 0.2)],
    "sc": [(("s",), 0.2), (("s", "k"), 0.1)], "xc": [(("k", "s"), 0.1)],
    "c": [(("k",), 0), (("s",), 0), (("ʃ",), 0.2)],
    "g": [(("g",), 0), (("dʒ",), 0), (("ʒ",), 0.2)], "j": [(("dʒ",), 0)],
    "q": [(("k",), 0)],
    "s": [(("s",), 0), (("z",), 0), (("ʃ",), 0.2), (("ʒ",), 0.2), ((), 1.0)],
    "t": [(("t",), 0), (("s",), 0.1), (("tʃ",), 0.2), (("ʃ",), 0.2), (("θ",), 0.3)],
    "d": [(("d",), 0), (("t",), 0.1), (("dʒ",), 0.2)],
    "z": [(("z",), 0), (("s",), 0.1)], "y": [(("j",), 0)],
    "h": [(("h",), 0), ((), 0.3)], "l": [(("l",), 0), ((), 0.5)],
    "w": [(("w",), 0)], "b": [(("b",), 0), ((), 0.8)], "p": [(("p",), 0), ((), 0.8)],
    "f": [(("f",), 0), (("v",), 0.2)], "k": [(("k",), 0)], "m": [(("m",), 0)],
    "n": [(("n",), 0), (("ŋ",), 0.1)], "r": [(("r",), 0)], "v": [(("v",), 0)],
}
_VOWEL_LETTERS = "aeiouy"
_VOWEL_DIGRAPHS = frozenset("""ee ea ei ey ai ay oa oo ou ow oi oy au aw ew eu ue
    ui ie oe uy ae eau ieu iew eou iou eye aye""".split())
_last_cost = 0.0


@dataclass
class Seg:
    letters: str
    phones: list[str]
    start: int  # index of the first phone
    double: bool = False  # a doubled consonant letter (summer, suffer)

    @property
    def vowel(self) -> str:
        v = [p for p in self.phones if p in VOWELS]
        return v[0] if len(v) == 1 else ""

    @property
    def silent(self) -> bool:
        return not self.phones


def _options(word: str, i: int) -> list[tuple[int, tuple[str, ...], float, bool]]:
    """(letters used, phones, cost, doubled) for the letters at i."""
    out: list[tuple[int, tuple[str, ...], float, bool]] = []
    c = word[i]
    if c in _VOWEL_LETTERS and not (c == "y" and i == 0):
        group = 1
        while (i + group < len(word) and group < 3
               and (word[i + group] in _VOWEL_LETTERS
                    or (word[i + group] == "w" and word[i + group - 1] in "aeo"))):
            group += 1
        for k in range(1, group + 1):
            g = word[i:i + k]
            cost = 0.0 if k == 1 or g in _VOWEL_DIGRAPHS else 0.3
            for v in VOWELS:
                out.append((k, (v,), cost, False))
            if k == 2:
                for v1 in VOWELS:
                    for v2 in VOWELS:
                        out.append((k, (v1, v2), 0.6, False))
                if word[i] in "iey":
                    for v in VOWELS:
                        out.append((k, ("j", v), 0.4, False))
        if c in "iey":
            out.append((1, ("j",), 0.3, False))
        if c == "u":
            out.append((1, ("w",), 0.6, False))
            out.append((1, ("j", "ɪu"), 0.8, False))
        if c == "o":
            out.append((1, ("w", "ʊ"), 0.8, False))
        out.append((1, (), 0.3 if c == "e" else 1.5, False))
        if c == "y":
            out.append((1, ("j",), 0.3, False))
    if c not in _VOWEL_LETTERS or c == "y":
        for length in (3, 2, 1):
            chunk = word[i:i + length]
            if len(chunk) == length and chunk in _CONS:
                for phones, cost in _CONS[chunk]:
                    out.append((length, phones, cost, False))
        if i + 1 < len(word) and word[i + 1] == c and c not in _VOWEL_LETTERS + "wh":
            for phones, cost in _CONS.get(c, []):
                if phones:
                    out.append((2, phones, cost, True))
            if c == "c":
                out.append((2, ("k", "s"), 0.1, True))
    return out


def align(word: str, phones: list[str]) -> list[Seg] | None:
    """Split `word` into letter groups, each spelling some of `phones`."""
    global _last_cost
    n, m = len(word), len(phones)
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            c = cost[i][j]
            if c == inf:
                continue
            # A vowel phone with no letter: the [ə] of noble [ˈnoː.bəl].
            if j < m and phones[j] in VOWELS and c + 1.2 < cost[i][j + 1]:
                cost[i][j + 1], back[i][j + 1] = c + 1.2, (i, j, 0, False)
            if i == n:
                continue
            for length, ph, oc, dbl in _options(word, i):
                k = len(ph)
                if tuple(phones[j:j + k]) != ph:
                    continue
                if c + oc < cost[i + length][j + k]:
                    cost[i + length][j + k] = c + oc
                    back[i + length][j + k] = (i, j, length, dbl)
    if cost[n][m] == inf:
        _last_cost = inf
        return None
    _last_cost = cost[n][m]
    segs: list[Seg] = []
    i, j = n, m
    while (i, j) != (0, 0):
        pi, pj, length, dbl = back[i][j]  # type: ignore[misc]
        segs.append(Seg(word[pi:i], phones[pj:j], pj, dbl))
        i, j = pi, pj
    segs.reverse()
    return segs


# --------------------------------------------------------------------------
# One word

_DOUBLE = {
    "b": "bb", "d": "dd", "f": "ff", "g": "gg", "k": "ck", "l": "ll", "m": "mm",
    "n": "nn", "p": "pp", "r": "rr", "s": "ss", "t": "tt", "v": "vv", "z": "zz",
    "dʒ": "dj", "tʃ": "tch", "θ": "th", "ð": "th", "ʃ": "sh", "ʒ": "zh",
}
_PLAIN = {
    "b": "b", "d": "d", "f": "f", "g": "g", "k": "k", "l": "l", "m": "m",
    "n": "n", "p": "p", "r": "r", "s": "s", "t": "t", "v": "v", "z": "z",
    "dʒ": "j", "tʃ": "ch", "θ": "th", "ð": "th", "ʃ": "sh", "ʒ": "zh",
    "ŋ": "ng", "h": "h", "w": "w", "ʍ": "wh", "j": "y",
}
_SHORT = {"a": "a", "ɛ": "e", "ɪ": "i", "ɔ": "o", "ʊ": "oo", "ə": "u"}
_NURSE = {"ɛ": "air", "ɪ": "ihr", "ʊ": "uhr"}


def spell_word(src: str | None, syllables: Syllables) -> str:
    """Respell one word: `src` is its source spelling, `syllables` its IPA."""
    phones = [p for _s, syl in syllables for p in syl]
    if not phones:
        return ""
    if src is None:
        return _phonetic(syllables)
    key = _normalize(src)[0]
    if key not in L.LEX:
        key = key.strip("'")  # 'Havoc!': quotation marks, not lost syllables
    if re.fullmatch(r"[a-z]+('s|s')", key):
        key = key.replace("'", "")  # summer's → soomers: drop the apostrophe
    if "'" in key.strip("'") or key.startswith("'") or key.endswith("'"):
        return _phonetic(syllables)  # heav'n → hevn: spelled from its IPA
    if key == "to" and phones == ["t", "ə"]:
        return "ta"
    if key == "of" and phones == ["ɔ", "v"]:
        return "ov"
    segs = align(key, phones)
    if segs is None:
        return _phonetic(syllables)
    return _Word(key, segs, syllables).spell()


class _Word:
    def __init__(self, key: str, segs: list[Seg], syllables: Syllables) -> None:
        self.key = key
        self.segs = segs
        self.phones = [p for _s, syl in syllables for p in syl]
        self.syl: list[int] = []
        self.stress: list[bool] = []
        for index, (stressed, syl) in enumerate(syllables):
            self.syl += [index] * len(syl)
            self.stress += [stressed] * len(syl)
        self.out: list[str | None] = [None] * len(segs)  # None: keep the letters
        self.respelled = False

    # ---- helpers

    def seg_at(self, phone: int) -> int:
        for k, s in enumerate(self.segs):
            if s.start <= phone < s.start + len(s.phones):
                return k
        return -1

    def next_sounding(self, k: int) -> int:
        k += 1
        while k < len(self.segs) and self.segs[k].silent:
            k += 1
        return k

    def is_final_suffix(self, k: int) -> bool:
        """Segs from k on are only a final -s, -es, -d, -ed (or silent)."""
        rest = "".join(s.letters for s in self.segs[k:])
        sounding = [s for s in self.segs[k:] if not s.silent]
        return (not sounding or rest in ("s", "es", "d", "ed", "'s", "st", "th", "eth")
                and all(not s.vowel for s in sounding))

    def set(self, k: int, text: str) -> None:
        self.out[k] = text
        self.respelled = True

    def drop_magic_e(self, k: int, keep_soft: bool) -> None:
        """Drop a silent e after the consonants that follow vowel seg k."""
        j = k + 1
        cons: list[int] = []
        while j < len(self.segs) and not self.segs[j].silent and not self.segs[j].vowel:
            cons.append(j)
            j += 1
        if not cons or j >= len(self.segs):
            return
        e = self.segs[j]
        if (e.letters == "u" and e.silent and j + 1 < len(self.segs)
                and self.segs[j + 1].letters == "e" and self.segs[j + 1].silent
                and self.is_final_suffix(j + 2)):
            self.set(j, "")  # plague → pleg, tongue → toong
            self.set(j + 1, "")
            return
        if e.letters != "e" or not e.silent:
            return
        if not self.is_final_suffix(j + 1):
            # lovely: the e before a consonant suffix goes too
            nxt = self.segs[j + 1] if j + 1 < len(self.segs) else None
            if nxt is None or nxt.vowel:
                return
        last = self.segs[cons[-1]]
        if (keep_soft and self.out[cons[-1]] is None and last.letters in ("c", "g", "dg")
                and last.phones in (["s"], ["dʒ"])):
            return  # juice → jeeooce: ce, ge keep their sound
        if len(cons) > 1 and last.letters in ("l", "r"):
            return  # noble, humble: the e of -le is not magic
        self.set(j, "")
        if last.letters == "gu" and self.is_final_suffix(j + 1) and self.out[cons[-1]] is None:
            self.set(cons[-1], "g")  # plague → pleg

    # ---- spelling

    def spell(self) -> str:
        segs = self.segs
        self._glides()
        for k, s in enumerate(segs):
            v = s.vowel
            if not v:
                continue
            p = s.start + s.phones.index(v)
            self._vowel(k, s, v, p)
        self._endings()
        self._consonants()
        out = []
        for k, s in enumerate(segs):
            text = s.letters if self.out[k] is None else self.out[k]
            if self.out[k] and s.vowel and s.phones[0] in ("w", "j"):
                text = _PLAIN[s.phones[0]] + text  # one /wʊn/ → woon
            out.append(text)
        return "".join(out)

    def _coda_r(self, p: int) -> bool:
        return (p + 1 < len(self.phones) and self.phones[p + 1] == "r"
                and self.syl[p + 1] == self.syl[p])

    def _vowel(self, k: int, s: Seg, v: str, p: int) -> None:
        if self.out[k] is not None:
            return
        letters = s.letters
        stressed = self.stress[p]
        prev = self.phones[p - 1] if p > 0 else ""
        if v in ("ɛː", "eː"):
            if not self._coda_r(p):
                self._face(k, p)
        elif v == "oː":
            if not self._coda_r(p):
                self.set(k, "aw")
                self.drop_magic_e(k, keep_soft=True)
        elif v in _NURSE and stressed and self._coda_r(p):
            r = self.seg_at(p + 1)
            if r == k:  # one group spells the vowel and r
                self.set(k, _NURSE[v])
            else:
                self.set(k, _NURSE[v])
                self.set(r, "")
            nxt = r + 1
            if nxt < len(self.segs) and self.segs[nxt].letters == "e" and self.segs[nxt].silent:
                self.set(nxt, "")  # were → wair
        elif v == "ʊ":
            self._strut(k, s, p, stressed)
        elif v == "əɪ" and letters in ("oi", "oy"):
            self._oi(k, p)
        elif v == "əɪ" and letters in ("y", "ie") and k == len(self.segs) - 1 and len(set(self.syl)) > 1:
            self.set(k, "ye")  # memory in rhyme with die → memorye
        elif v == "əɪ" and self.key in ("wind", "winds") and letters == "i":
            self.set(k, "y")  # wind in rhyme with kind → wynd
        elif v == "ɪu":
            if letters == "ou":
                self.set(k, "ew")  # your /jɪur/ → yewr
            elif prev in ("r", "l", "dʒ", "s", "z", "ʃ", "tʃ") or (
                    prev in ("t", "d") and not stressed):
                self.set(k, "eeoo")  # true → treeoo, fortune → forteeoon
                self.drop_magic_e(k, keep_soft=True)
        elif v == "a" and letters == "e":
            self.set(k, "a")  # clerk /ˈklark/ → clark, merchant → marchant
        elif v == "a" and stressed and letters == "a" and prev in ("w", "ʍ"):
            nxt = self.phones[p + 1] if p + 1 < len(self.phones) else ""
            if nxt not in ("k", "g", "ŋ"):
                self.set(k, "ah")  # what → whaht, was → wahz, quality → quahlity

    def _face(self, k: int, p: int) -> None:
        """FACE and MEAT: eh at the end of a word, e elsewhere (spec)."""
        segs = self.segs
        rest = segs[k + 1:]
        if all(s.silent for s in rest):
            self.set(k, "eh")
            for j in range(k + 1, len(segs)):
                self.set(j, "")
            return
        j = self.next_sounding(k)
        c = segs[j]
        if c.vowel or c.phones[:1] == ["j"]:
            self.set(k, "eh")  # saying → sehin: the syllable ends in the vowel
            self._drop_silent_between(k, j)
            return
        self.set(k, "e")
        if len(c.phones) != 1:
            return
        if self.out[j] is not None:
            self._drop_silent_between(k, j)
            return
        cp = c.phones[0]
        self._drop_silent_between(k, j)
        if self.syl[c.start] != self.syl[p]:
            # Before a vowel or a consonant that starts the next syllable:
            # double it, so the e stays short and stressed (able → ebble).
            if self._sj_glide(j):
                return
            self.set(j, _DOUBLE.get(cp, c.letters))
            self.drop_magic_e(k, keep_soft=False)
            return
        # Closed syllable: e alone; a final s, f, l is doubled (face → fess).
        rest = "".join(x.letters for x in segs[j + 1:])
        final = rest in ("", "e", "s", "es")
        if final and cp in ("s", "f", "l"):
            self.set(j, _DOUBLE[cp])
        if rest in ("ed", "d") and cp == "s" and c.letters == "c":
            self.set(j, "s")  # raced → rest
        if (final or rest in ("ed", "d")) and cp == "dʒ" and c.letters == "g":
            self.set(j, "dge")
        self.drop_magic_e(k, keep_soft=True)

    def _drop_silent_between(self, k: int, j: int) -> None:
        for x in range(k + 1, j):
            if self.segs[x].silent:
                self.set(x, "")  # weigh, straight: the gh goes with the vowel

    def _strut(self, k: int, s: Seg, p: int, stressed: bool) -> None:
        letters = s.letters
        if letters == "oo":
            if self.key.startswith(L.OO_CUP):
                self.set(k, "ew")  # blood → blewd
            return
        if self.key.startswith(L.FOOT_TODAY):
            return  # put, full, could, woman: /ʊ/ today too
        if letters == "u" or (letters in ("o", "ou", "oe") and stressed
                              and self.key not in ("you", "to", "into", "unto", "do")):
            self.set(k, "oo")
            j = self.next_sounding(k)
            self._drop_silent_between(k, j)
            if j < len(self.segs) and self.segs[j].double and self.out[j] is None:
                self.set(j, _PLAIN.get(self.segs[j].phones[0], self.segs[j].letters[0]))
            self.drop_magic_e(k, keep_soft=True)
            # troubles → troobels: -ble after oo is written -bel
            rest = [x for x in range(j + 1, len(self.segs)) if self.segs[x].letters]
            if (len(rest) >= 2 and self.segs[rest[0]].letters == "l"
                    and self.segs[rest[1]].letters == "e" and self.segs[rest[1]].silent
                    and self.is_final_suffix(rest[1] + 1)):
                self.set(rest[0], "")
                self.set(rest[1], "el")

    def _oi(self, k: int, p: int) -> None:
        """oi with /əɪ/: the PRICE spelling, i with a final e, or y (spec)."""
        segs = self.segs
        j = self.next_sounding(k)
        if j < len(segs) and not segs[j].vowel and self.syl[segs[j].start] != self.syl[p]:
            self.set(k, "y")  # poison → pyzen
            return
        self.set(k, "i")
        if j < len(segs) and len(segs[j].phones) == 1 and not segs[j].vowel:
            after = j + 1
            if after >= len(segs) or (self.is_final_suffix(after) and segs[after].letters != "e"):
                self.set(j, (self.out[j] or segs[j].letters) + "e")  # join → jine, loins → lines

    # ---- -tion, glides

    def _sj_glide(self, j: int) -> bool:
        """Seg j is a consonant that a -tion or glide rule spells."""
        return self.out[j] is not None

    def _glides(self) -> None:
        segs = self.segs
        for k in range(1, len(segs) - 1):
            g = segs[k]
            c = segs[k - 1]
            if len(c.phones) != 1 or c.vowel:
                continue
            cp = c.phones[0]
            nk = self.next_vowel_seg(k)
            if nk is None:
                continue
            nv = segs[nk]
            if g.phones == ["ɪ"] and g.letters in ("i", "e") and cp in ("s", "z") \
                    and not self.stress[g.start] and nk == k + 1:
                # -tion, -sion, -cious with /sɪ.ə/: see or zee, y, the vowel
                self.set(k - 1, self._sz(k - 1, cp))
                self.set(k, "eey")
                self._after_glide(nk)
            elif g.phones == ["j"] and cp in ("s", "z", "r", "l") and nk == k + 1:
                if cp in ("s", "z"):
                    self.set(k - 1, self._sz(k - 1, cp))
                self.set(k, "y")
                self._after_glide(nk)
            elif g.phones == ["j"] and cp in ("t", "d") and nk == k + 1:
                self.set(k, "ee")  # question → questeeun
                self._after_glide(nk)
            elif len(g.phones) == 2 and g.phones[0] == "j" and cp in ("s", "z", "r", "l", "t", "d"):
                # one letter group spells the glide and the vowel (ia, io)
                v = g.phones[1]
                glide = "ee" if cp in ("t", "d") else "y"
                if cp in ("s", "z"):
                    self.set(k - 1, self._sz(k - 1, cp))
                self.set(k, glide + self._glide_vowel(g.letters[1:], v))

    def next_vowel_seg(self, k: int) -> int | None:
        for j in range(k + 1, len(self.segs)):
            if self.segs[j].vowel:
                return j
            if not self.segs[j].silent:
                return None
        return None

    def _sz(self, k: int, cp: str) -> str:
        after_vowel = k > 0 and (self.segs[k - 1].vowel != "" or
                                 (self.segs[k - 1].silent and k > 1 and self.segs[k - 2].vowel != ""))
        return (cp * 2) if after_vowel else cp

    def _glide_vowel(self, letters: str, v: str) -> str:
        if v == "ə":
            return "e" if letters.startswith("e") else "u"
        if v == "oː":
            return "aw"
        if v == "ɛ":
            return "e"
        return letters

    def _after_glide(self, k: int) -> None:
        s = self.segs[k]
        self.set(k, self._glide_vowel(s.letters, s.vowel))

    # ---- endings and consonants

    def _endings(self) -> None:
        segs = self.segs
        n = len(segs)
        for k, s in enumerate(segs):
            nxt = segs[k + 1] if k + 1 < n else None
            # -ing with /ɪn/: drop the g (darling → darlin)
            if s.letters == "ng" and s.phones == ["n"] and k > 0 and segs[k - 1].letters.endswith("i"):
                self.out[k] = "n"
            # -ed with /ɪd/ where today's word has no syllable: id
            if (s.letters == "e" and s.phones == ["ɪ"] and nxt is not None and nxt.letters == "d"
                    and k + 2 == n and k > 0 and segs[k - 1].phones[-1:] not in (["t"], ["d"])):
                self.out[k] = "i"
            # -ture /tər/ → ter; -sure /zər/ → zer
            if (s.letters == "u" and s.phones == ["ə"] and k > 0 and nxt is not None
                    and nxt.letters == "r" and k + 2 < n and segs[k + 2].letters == "e"
                    and segs[k + 2].silent and self.is_final_suffix(k + 3)):
                c = segs[k - 1]
                if c.phones in (["t"], ["z"], ["s"]) and c.letters in ("t", "s", "ss"):
                    self.set(k, "e")
                    self.set(k + 2, "")
                    if c.phones != ["t"] and self.out[k - 1] is None:
                        pv = segs[k - 2] if k > 1 else None
                        if pv is not None and pv.vowel in _SHORT:
                            self.set(k - 1, c.phones[0] * 2)  # pleasure → plezzer
                            self.set(k - 2, _SHORT[pv.vowel])
                        else:
                            self.set(k - 1, c.phones[0])
        # kn /kn/ → cn: the voice says the k
        if segs and segs[0].letters == "kn" and segs[0].phones == ["k", "n"]:
            self.out[0] = "cn"
        # an h silent in a French loan, where today's word says it
        if segs and segs[0].letters == "h" and segs[0].silent and not self.key.startswith(L.SILENT_H_TODAY):
            self.out[0] = ""
        # palm /pam/: no l
        for k, s in enumerate(segs):
            if (s.letters == "l" and s.silent and k + 1 < n and segs[k + 1].phones == ["m"]
                    and k > 0 and segs[k - 1].letters == "a"):
                self.set(k, "")
        if segs and segs[0].letters == "ps" and segs[0].phones == ["s"]:
            self.out[0] = "s"  # psalm → sam

    def _consonants(self) -> None:
        """Letters of unchanged sounds that read wrongly next to a respelled vowel."""
        if not self.respelled:
            return
        segs = self.segs
        n = len(segs)
        for k, s in enumerate(segs):
            if self.out[k] is not None:
                continue
            nxt = segs[k + 1] if k + 1 < n else None
            if s.letters == "c" and s.phones == ["s"] and nxt is not None and nxt.letters[:1] in ("i", "y"):
                self.out[k] = "s"  # mercy → mairsy
            elif s.letters == "c" and s.phones == ["k"] and nxt is not None \
                    and (self.out[k + 1] or "").startswith("s"):
                self.out[k] = "k"  # destruction → destrookseeyun
            elif s.letters == "cc" and s.phones == ["k"]:
                self.out[k] = "k"  # occasion → okezzeeyun
            elif s.letters == "ch" and s.phones == ["k"]:
                self.out[k] = "c"  # Christian → Cristeeun
            elif s.letters == "gh" and s.phones == ["f"]:
                self.out[k] = "f"  # rough → roof
            elif s.letters == "gh" and s.silent:
                self.out[k] = ""
            elif s.letters == "s" and s.phones == ["z"]:
                suffix = k == n - 1 and k > 0 and (
                    not segs[k - 1].vowel or len(segs[k - 1].letters) > 1
                    or segs[k - 1].letters == "e")
                if not suffix:
                    self.out[k] = "z"  # was → wahz, please → plez, reason → rezzen
            elif s.letters == "d" and s.phones == ["t"] and k + 1 == n and k > 0 \
                    and segs[k - 1].letters == "e" and segs[k - 1].silent:
                self.out[k] = "t"  # increased → increst
            elif (s.letters == "e" and s.silent and nxt is not None and nxt.letters == "d"
                  and k + 2 == n and not (k > 0 and (self.out[k - 1] or segs[k - 1].letters)[-1:] in "cg")
                  and not (k > 0 and (self.out[k - 1] or "").endswith("dge"))):
                self.out[k] = ""  # strained → strend, increased → increst
                if nxt.phones == ["t"]:
                    self.out[k + 1] = "t"
            elif s.letters == "e" and s.silent and k + 1 == n and k > 0 \
                    and segs[k - 1].letters == "s" and segs[k - 1].phones == ["z"]:
                self.out[k] = ""  # please → plez
            elif s.phones == ["ə"] and s.letters == "o" and k + 2 >= n and nxt is not None \
                    and nxt.phones == ["n"]:
                self.out[k] = "e"  # reason → rezzen, poison → pyzen
            elif s.phones == ["ə"] and s.letters.endswith("ou"):
                self.out[k] = "u"  # outrageous → outredjus
            elif s.letters == "e" and s.silent and k > 0 and nxt is not None and nxt.vowel \
                    and self.out[k - 1] is not None:
                self.out[k] = ""  # outrageous: the e after the respelled g


# --------------------------------------------------------------------------
# From the IPA alone (apostrophe words: heav'n → hevn)

_PHONETIC = {
    "iː": "ee", "eː": "e", "ɛː": "e", "ɛ": "e", "ɪ": "i", "ə": "u", "a": "a",
    "ɔ": "o", "ɔː": "aw", "oː": "aw", "uː": "oo", "ʊ": "oo", "əɪ": "i",
    "əʊ": "ow", "ɔɪ": "oy", "ɪu": "ew",
}


# Weak forms with no source spelling (spec: the, a, an; to is ta, of is ov).
_WEAK = {"ðə": "the", "ə": "a", "ən": "an", "tə": "ta", "ɔv": "ov", "and": "and"}


def _phonetic(syllables: Syllables) -> str:
    phones = [p for _s, syl in syllables for p in syl]
    if "".join(phones) in _WEAK:
        return _WEAK["".join(phones)]
    out: list[str] = []
    for i, p in enumerate(phones):
        nxt = phones[i + 1] if i + 1 < len(phones) else ""
        last = i == len(phones) - 1
        if p in ("ɛː", "eː") and last:
            out.append("eh")
        elif p == "oː" and nxt == "r":
            out.append("o")
        elif p == "ə" and nxt in ("r", "l", "n") and i + 2 >= len(phones):
            out.append("e")
        elif p == "əɪ" and last:
            out.append("y")
        elif p in _PHONETIC:
            out.append(_PHONETIC[p])
        else:
            out.append(_PLAIN.get(p, p))
    word = "".join(out)
    if phones[-2:] == ["oː", "r"]:
        word += "e"  # o'er → ore
    return word
