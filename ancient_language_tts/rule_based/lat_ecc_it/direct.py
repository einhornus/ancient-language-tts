"""Ecclesiastical Latin spelling → Italian respelling.

The spelling goes through the same rules as the two-step path,
`respelling.respell(ipa.to_ipa(text))`, so both paths always agree, except
that capitals follow the source text, which the IPA does not carry.
"""

from __future__ import annotations

from .ipa import to_ipa
from .respelling import respell


def to_italian(text: str) -> str:
    """Respell Ecclesiastical Latin `text` as Italian."""
    return respell(to_ipa(text), text=text)
