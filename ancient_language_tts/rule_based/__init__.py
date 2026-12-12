"""Deterministic IPA and respelling, one engine per ancient language.

Every ancient language has an engine with three conversions (see `base`):
text → IPA, text → respelling, IPA → respelling, each implementing
`data/<code>/phonology.txt` and `data/<code>/respelling/<voice_language>.txt`.
LLM-based steps live under `ancient_language_tts.llm`.

Each engine works on written IPA lines internally. The functions here are
the boundary: `to_ipa` returns a list of IPA tokens (see `ipa_tokens`),
and `respell_ipa` takes one.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence

from .. import ipa_tokens, languages
from ..errors import UnsupportedPairError
from . import ang, eme, enm, gem_pro, grc, ine_pro, lat_ecc, sla_pro
from .base import Convert, RuleEngine

_ENGINES: dict[str, RuleEngine] = {
    module.ENGINE.language: module.ENGINE
    for module in (lat_ecc, grc, eme, enm, ang, gem_pro, ine_pro, sla_pro)
}


def engine(language: str) -> RuleEngine:
    """The rule engine for one ancient language."""
    code = languages.ancient(language).code
    try:
        return _ENGINES[code]
    except KeyError:
        have = ", ".join(sorted(_ENGINES))
        raise ValueError(f"no rule engine for {code}. Engines: {have}.") from None


def available() -> list[tuple[str, str]]:
    """Every `(language, voice_language)` pair a rule engine can respell."""
    return sorted(
        (code, target) for code, item in _ENGINES.items() for target in item.voice_languages()
    )


def has(language: str, voice_language: str) -> bool:
    """True when `language` has rule-based respelling into `voice_language`."""
    return languages.modern(voice_language).code in engine(language).voice_languages()


def to_ipa(text: str, language: str) -> list[str]:
    """Rule-based IPA tokens for `text`. Does not depend on a voice language."""
    return ipa_tokens.parse(engine(language).to_ipa(text), language)


def respell(text: str, language: str, voice_language: str) -> str:
    """Rule-based respelling of the source spelling, with no IPA step."""
    return _pick(engine(language), "respell", voice_language)(text)


def respell_ipa(
    ipa: Sequence[str], language: str, voice_language: str, text: str | None = None
) -> str:
    """Rule-based respelling of an IPA token list.

    `text`, the source spelling of that IPA, is passed on to a respeller that
    takes it (for the capitals of the original); the others ignore it.
    """
    line = ipa_tokens.render(ipa_tokens.ensure(ipa, language))
    convert = _pick(engine(language), "respell_ipa", voice_language)
    if text and "text" in inspect.signature(convert).parameters:
        return convert(line, text=text)
    return convert(line)


def _pick(item: RuleEngine, kind: str, voice_language: str) -> Convert:
    code = languages.modern(voice_language).code
    table = getattr(item, kind)
    try:
        return table[code]
    except KeyError:
        have = ", ".join(sorted(table)) or "(none)"
        raise UnsupportedPairError(
            f"no rule-based {kind} for {item.language} → {code}. "
            f"Targets for {item.language}: {have}."
        ) from None


__all__ = [
    "RuleEngine",
    "available",
    "engine",
    "has",
    "respell",
    "respell_ipa",
    "to_ipa",
]
