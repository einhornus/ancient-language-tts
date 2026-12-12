"""Phonetic rules, IPA examples, and respelling rules, shipped as text files.

`data/<code>/phonology.txt` is the system-prompt section for the IPA call.
`data/<code>/examples.txt` is the to-IPA examples included in that prompt.
`data/<modern>/phonology.txt` is how that language's spelling is read aloud.
`data/<ancient>/respelling/<modern>.txt` is how that ancient phonology maps
onto that spelling. `data/<ancient>/respelling/<modern>.examples.txt` shows
that mapping as the original text, then the IPA, then the respelling. The
pair file is what makes the second call depend on both languages.
`data/<code>/texts.json` is the sample texts, written in our spelling
standard: the examples of the normalization call. Those texts and the
sentences of `examples.txt` are the examples of the translation call.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import languages
from .errors import UnsupportedPairError

_ROOT = Path(__file__).resolve().parent
_DATA = _ROOT / "data"
_CACHE: dict[Path, str] = {}


def _read(relative: str) -> str:
    path = _DATA / relative
    if not path.is_file():
        raise ValueError(f"missing rules file data/{relative}")
    cached = _CACHE.get(path)
    if cached is None:
        cached = path.read_text(encoding="utf-8").strip()
        _CACHE[path] = cached
    return cached


def phonology(source: str) -> str:
    """The phonetic rules for one ancient language."""
    language = languages.ancient(source)
    return _read(f"{language.code}/phonology.txt")


def examples(source: str) -> str:
    """Worked to-IPA lines for one ancient language."""
    language = languages.ancient(source)
    return _read(f"{language.code}/examples.txt")


def orthography(target: str) -> str:
    """How one modern language's spelling is read by a voice."""
    language = languages.modern(target)
    return _read(f"{language.code}/phonology.txt")


def targets(language: str) -> list[str]:
    """Voice language codes that have a pair file for `language`."""
    folder = _DATA / languages.ancient(language).code / "respelling"
    found: list[str] = []
    if folder.is_dir():
        for path in sorted(folder.glob("*.txt")):
            if path.name.endswith(".examples.txt"):
                continue
            found.append(path.stem)
    return found


def pair(language: str, voice_language: str) -> str:
    """The respelling rules for one ancient language read by one modern voice.

    Raises `UnsupportedPairError` when the pair has no bundled rules.
    """
    ancient = languages.ancient(language)
    modern = languages.modern(voice_language)
    relative = f"{ancient.code}/respelling/{modern.code}.txt"
    path = _DATA / relative
    if not path.is_file():
        have = ", ".join(targets(ancient.code)) or "(none)"
        raise UnsupportedPairError(
            f"no respelling rules for {ancient.code} → {modern.code}. "
            f"Bundled targets for {ancient.code}: {have}."
        )
    return _read(relative)


def pair_examples(language: str, voice_language: str) -> str:
    """Worked original, IPA, and respelling lines for one language pair.

    Empty when that pair has rules and no examples file.
    """
    ancient = languages.ancient(language)
    modern = languages.modern(voice_language)
    relative = f"{ancient.code}/respelling/{modern.code}.examples.txt"
    if not (_DATA / relative).is_file():
        return ""
    return _read(relative)


def standard_texts(source: str) -> list[str]:
    """The sample texts of one ancient language, `data/<code>/texts.json`.

    They are written in our academic standard, so they show the spelling,
    the marks, and the notation a normalized text uses.
    """
    language = languages.ancient(source)
    data = json.loads(_read(f"{language.code}/texts.json"))
    if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
        raise ValueError(f"data/{language.code}/texts.json is not a list of strings")
    return [item.strip() for item in data if item.strip()]


def translation_examples(source: str) -> list[str]:
    """The sentences of one ancient language that serve as translation examples.

    The sample texts (`texts.json`), then each sentence of the to-IPA
    examples (`examples.txt`) of three words or more that the texts do not
    already hold. All are written in our spelling standard. Reconstructed
    single words (with a leading asterisk) are left out: a translation is
    running text, which carries no asterisks.
    """
    language = languages.ancient(source)
    found = list(standard_texts(language.code))
    for line in examples(language.code).splitlines():
        original = line.split(" → ", 1)[0].strip()
        if " → " not in line or "*" in original or len(original.split()) < 3:
            continue
        if original not in found:
            found.append(original)
    return found
