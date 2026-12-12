"""What one language's rule engine provides.

Each ancient language has three deterministic conversions:

    to_ipa(text)          source spelling → IPA. Depends on the source only.
    respell[voice_language](text)     source spelling → modern spelling, no IPA step.
    respell_ipa[voice_language](ipa)  IPA → modern spelling.

The last two depend on the voice language, so they are keyed by its code.
Here IPA is a written line (a string). `rule_based.to_ipa` and
`rule_based.respell_ipa` turn it into, and back from, a token list.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

Convert = Callable[[str], str]


@dataclass(frozen=True)
class RuleEngine:
    language: str
    to_ipa: Convert
    respell: Mapping[str, Convert] = field(default_factory=dict)
    respell_ipa: Mapping[str, Convert] = field(default_factory=dict)

    def voice_languages(self) -> list[str]:
        """Voice languages this engine can respell into (from text or IPA)."""
        return sorted(set(self.respell) | set(self.respell_ipa))
