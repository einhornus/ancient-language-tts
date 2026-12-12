"""Text-to-speech for ancient languages, through a modern voice.

Bring your own keys: OpenRouter for the LLM calls, ElevenLabs for the speech.

    import ancient_language_tts as alt

    reading = alt.say("Arma virumque cano", "lat-ecc")   # read by an Italian voice
    print(reading.ipa, reading.respelling)
    reading.save("out/arma.mp3")

Each step is also a function of its own:

    text = alt.translate("I sing of war and of a man", "lat-ecc", written_in="en")
    text = alt.normalize("Arma uirumque cano", "lat-ecc")      # "Arma virumque canō"
    ipa = alt.to_ipa(text, "lat-ecc")                          # Transcription
    line = alt.respell_ipa(ipa, "lat-ecc", "it")               # or alt.respell(text, ...)
    audio = alt.speak(line, "it", output="out/lat-ecc.mp3")

`Pipeline` keeps a language, a voice language, and settings for repeated
calls, and `configure` sets defaults for the whole process:

    latin = alt.Pipeline("lat-ecc", "it", tier="low", effort="basic")
    latin.say("Arma virumque cano")

The *language* is the ancient language, the *voice language* the modern
language the voice reads in, and the *voice* an ElevenLabs voice id.
`method` is "llm" (the same text → IPA → respelling pipeline for every
language) or "rules" (the deterministic engine in `rule_based`). Scoring
and improving single lines lives in `alt.llm`.
"""

from . import chunks, ipa_tokens, llm, rule_based
from .api import (
    METHODS,
    PROMPT_STEPS,
    Method,
    PromptStep,
    normalize,
    prompt,
    respell,
    respell_ipa,
    say,
    speak,
    to_ipa,
    translate,
)
from .chunks import Chunk
from .config import EFFORTS, TIER_MODELS, TIERS, Effort, Settings, Tier, configure, using
from .config import current as current_settings
from .errors import TTSError, UnknownLanguageError, UnsupportedPairError
from .ipa_tokens import IpaParseError
from .languages import ANCIENT as LANGUAGES
from .languages import MODERN as VOICE_LANGUAGES
from .languages import AncientLanguage, ModernLanguage
from .languages import ancient as language
from .languages import modern as voice_language
from .pipeline import Pipeline
from .results import Audio, Reading, Transcription

__version__ = "0.3.0"

__all__ = [
    "AncientLanguage",
    "Audio",
    "Chunk",
    "EFFORTS",
    "Effort",
    "IpaParseError",
    "LANGUAGES",
    "METHODS",
    "Method",
    "ModernLanguage",
    "PROMPT_STEPS",
    "Pipeline",
    "PromptStep",
    "Reading",
    "Settings",
    "TIERS",
    "TIER_MODELS",
    "TTSError",
    "Tier",
    "Transcription",
    "UnknownLanguageError",
    "UnsupportedPairError",
    "VOICE_LANGUAGES",
    "chunks",
    "configure",
    "current_settings",
    "ipa_tokens",
    "language",
    "llm",
    "normalize",
    "prompt",
    "respell",
    "respell_ipa",
    "rule_based",
    "say",
    "speak",
    "to_ipa",
    "translate",
    "using",
    "voice_language",
]
