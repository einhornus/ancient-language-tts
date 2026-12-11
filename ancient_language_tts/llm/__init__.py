"""LLM-based translation, normalization, IPA transcription, and respelling."""

from .client import ask, require_key
from .ipa import improve_ipa, score_ipa, to_ipa
from .normalization import improve_normalization, normalize, score_normalization
from .respelling import improve_respelling, respell, score_respelling
from .translation import improve_translation, score_translation, translate

__all__ = [
    "ask",
    "improve_ipa",
    "improve_normalization",
    "improve_respelling",
    "improve_translation",
    "normalize",
    "require_key",
    "respell",
    "score_ipa",
    "score_normalization",
    "score_respelling",
    "score_translation",
    "to_ipa",
    "translate",
]
