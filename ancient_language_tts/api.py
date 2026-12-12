"""The public pipeline, one function per step, and `say` for all of them.

    reading = say("φίλος ἐστίν.", "grc")        # IPA, respelling, audio in one call
    reading.save("out/grc.mp3")

    text = translate("In the beginning was the Word", "grc", written_in="en")  # LLM only
    text = normalize(text, "grc", tier="low")    # into our spelling standard (LLM only)
    ipa = to_ipa(text, "grc", tier="low")        # Transcription; str(ipa) is the IPA line
    line = respell_ipa(ipa, "grc", "el")         # IPA → Modern Greek spelling
    line = respell(text, "grc", "el", method="rules")  # or from the spelling in one go
    audio = speak(line, "el", output="out/grc.mp3")

The *language* is the ancient language of the passage (a code such as
"grc" or a name such as "Koine Greek"). The *voice language* is the
modern language the voice reads the respelling in; left out, it is the
language's `default_voice_language`. The *voice* is an ElevenLabs voice id.

`method` is `"llm"` or `"rules"`.

- `"llm"` is the same pipeline for every language: text → IPA → respelling.
  Each step uses the models of `tier` as `effort` says (see `llm.ensemble`):
  "ultra" (default), "high", "medium", "low", or "basic".
- `"rules"` uses the language's deterministic engine (`rule_based`). It
  makes no OpenRouter call and ignores `tier` and `effort`.

IPA is a list of tokens: the phonemes of `data/<code>/phonemes.json` and
the special tokens of `ipa_tokens` (stress, syllable dot, space, line
break, punctuation). `to_ipa` returns it as a `Transcription`: one
`{"text": piece, "ipa": tokens}` chunk per piece the passage was cut into,
with `.tokens` and `str()` for the whole line. `respell_ipa` takes a
`Transcription`, a bare token list, or a written IPA line.

Every keyword in `**settings` is a setting of `config` (keys, models,
cache, ...). One left out comes from `using`, then `configure`, then the
environment or `.env`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from . import chunks, config, ipa_tokens, languages, rule_based, rules, tts
from . import llm as llm_steps
from .config import Effort, Tier
from .languages import AncientLanguage, ModernLanguage
from .llm import ipa as llm_ipa
from .llm import normalization as llm_normalization
from .llm import respelling as llm_respelling
from .results import Audio, Reading, Transcription

log = logging.getLogger("ancient_language_tts")

Method = Literal["llm", "rules"]
METHODS: tuple[str, ...] = ("llm", "rules")

PromptStep = Literal["ipa", "respell", "normalize"]
PROMPT_STEPS: tuple[str, ...] = ("ipa", "respell", "normalize")


def translate(
    text: str,
    language: str,
    *,
    written_in: str | None = None,
    tier: Tier | None = None,
    effort: Effort | None = None,
    **settings: Any,
) -> str:
    """Transcreate `text`, written in a modern language, into the ancient `language`.

    `written_in` names the passage's language: a code such as "en" or any
    name such as "German". Left out, the model identifies it. The result
    reads as native text of that time, in our spelling standard, ready for
    `to_ipa`. LLM only: the models of `tier` work as `effort` says.
    """
    code = languages.ancient(language).code
    return llm_steps.translate(
        text.strip(), code, written_in=written_in, tier=tier, effort=effort, **settings
    )


def normalize(
    text: str,
    language: str,
    *,
    tier: Tier | None = None,
    effort: Effort | None = None,
    **settings: Any,
) -> str:
    """Rewrite `text`, written in the ancient `language`, into our spelling standard.

    The passage may follow another edition's convention (no macrons, an
    older handbook notation, a transliteration). The result is the same
    words in the spelling and marks of our examples, ready for `to_ipa`.
    LLM only: the models of `tier` work as `effort` says.
    """
    code = languages.ancient(language).code
    return llm_steps.normalize(text.strip(), code, tier=tier, effort=effort, **settings)


def to_ipa(
    text: str,
    language: str,
    *,
    method: Method = "llm",
    tier: Tier | None = None,
    effort: Effort | None = None,
    **settings: Any,
) -> Transcription:
    """Transcribe `text`, written in the ancient `language`, into IPA.

    Returns a `Transcription`: the chunks `[{"text": piece, "ipa": tokens}, ...]`.
    A long passage is split on sentence boundaries (`max_chars`), one chunk
    per piece; a short one is a single chunk. Does not depend on a voice
    language. With `method="llm"` the models of `tier` transcribe each piece.
    """
    code = languages.ancient(language).code
    if _method(method) == "rules":
        with config.scope(**settings):
            parts = _pieces(text.strip())
        return Transcription(
            [{"text": part, "ipa": rule_based.to_ipa(part, code)} for part in parts], code
        )
    pieces = llm_steps.to_ipa(text.strip(), code, tier=tier, effort=effort, **settings)
    return Transcription(pieces, code)


def respell(
    text: str,
    language: str,
    voice_language: str | None = None,
    *,
    method: Method = "llm",
    tier: Tier | None = None,
    effort: Effort | None = None,
    **settings: Any,
) -> str:
    """Respell `text` (ancient spelling) into the spelling of `voice_language`.

    With `method="rules"` the engine's direct text → respelling rules run,
    with no IPA step. With `method="llm"` the text is transcribed to IPA,
    then that IPA is respelled: the same LLM pipeline for every language.
    A long passage is handled piece by piece and the pieces are joined.
    """
    ancient = languages.ancient(language)
    modern = _voice_language(ancient, voice_language)
    cleaned = text.strip()
    if _method(method) == "rules":
        return rule_based.respell(cleaned, ancient.code, modern.code)
    rules.pair(ancient.code, modern.code)  # fail before paying for the IPA
    with config.scope(**settings):
        lines: list[str] = []
        for part in _pieces(cleaned):
            pieces = llm_steps.to_ipa(part, ancient.code, tier=tier, effort=effort)
            lines.append(llm_steps.respell(pieces, ancient.code, modern.code, tier=tier, effort=effort))
        return " ".join(lines)


def respell_ipa(
    ipa: Sequence[chunks.Chunk] | Sequence[str] | str,
    language: str,
    voice_language: str | None = None,
    *,
    method: Method = "llm",
    tier: Tier | None = None,
    effort: Effort | None = None,
    **settings: Any,
) -> str:
    """Respell IPA of the ancient `language` into the spelling of `voice_language`.

    `ipa` is the `Transcription` `to_ipa` returns: each chunk is respelled
    with its own text, which the LLM uses for word boundaries only; a rule
    engine may use it for the capitals of the original. A bare token list is
    also taken: it is cut on sentence boundaries and respelled without text.
    So is a written IPA line, which is read with `ipa_tokens.parse` first.
    """
    ancient = languages.ancient(language)
    modern = _voice_language(ancient, voice_language)
    with config.scope(**settings):
        pieces = _chunks(ipa, ancient.code)
    for piece in pieces:
        piece["ipa"] = ipa_tokens.ensure(piece["ipa"], ancient.code)
    if _method(method) == "rules":
        return rule_based.respell_ipa(chunks.join_ipa(pieces), ancient.code, modern.code,
                                      text=chunks.join_text(pieces) or None)
    return llm_steps.respell(
        pieces,
        ancient.code,
        modern.code,
        tier=tier,
        effort=effort,
        **settings,
    )


def speak(
    text: str,
    voice_language: str,
    *,
    voice: str | None = None,
    seed: int | None = None,
    output: str | Path | None = None,
    **settings: Any,
) -> Audio:
    """Read `text`, already respelled, aloud with an ElevenLabs voice of `voice_language`.

    `voice` is an ElevenLabs voice id; it defaults to the `voice` setting
    (`ELEVENLABS_VOICE_ID`), then the language's bundled voice. Returns the
    `Audio` and writes it to `output` when set. `seed` asks for a repeatable take.
    """
    modern = languages.modern(voice_language)
    with config.scope(**settings) as resolved:
        data = tts.synthesize(text.strip(), modern.code, output, voice=voice, seed=seed)
        return Audio(data, resolved.output_format)


def say(
    text: str,
    language: str,
    voice_language: str | None = None,
    *,
    method: Method = "llm",
    voice: str | None = None,
    seed: int | None = None,
    output: str | Path | None = None,
    tier: Tier | None = None,
    effort: Effort | None = None,
    **settings: Any,
) -> Reading:
    """Read `text`, written in the ancient `language`, aloud: IPA, respelling, then speech.

    Returns a `Reading` with the `ipa`, the `respelling`, and the `audio`,
    and writes the audio to `output` when set. With `method="llm"` this is
    `to_ipa`, then `respell_ipa` of that IPA (the same calls `respell`
    makes), then `speak`. With `method="rules"` the IPA comes from the rule
    engine and the respelling from its direct rules, as `respell` gives it.
    """
    ancient = languages.ancient(language)
    modern = _voice_language(ancient, voice_language)
    llm = _method(method) == "llm"
    if llm:
        rules.pair(ancient.code, modern.code)  # fail before paying for the IPA
    with config.scope(**settings):
        ipa = to_ipa(text, ancient.code, method=method, tier=tier, effort=effort)
        if llm:
            line = respell_ipa(ipa, ancient.code, modern.code, method=method, tier=tier, effort=effort)
        else:
            line = respell(text, ancient.code, modern.code, method=method)
        audio = speak(line, modern.code, voice=voice, seed=seed, output=output)
    return Reading(
        text=text.strip(),
        language=ancient.code,
        voice_language=modern.code,
        method=method,
        ipa=ipa,
        respelling=line,
        audio=audio,
    )


def prompt(step: PromptStep, language: str, voice_language: str | None = None) -> str:
    """The system prompt of one LLM step, as the model receives it.

    `step` is "ipa" (the phonetic rules and examples of `language`),
    "respell" (the pair rules into `voice_language`), or "normalize".
    """
    ancient = languages.ancient(language)
    if step == "ipa":
        return llm_ipa.system_prompt(ancient.code)
    if step == "respell":
        return llm_respelling.system_prompt(ancient.code, _voice_language(ancient, voice_language).code)
    if step == "normalize":
        return llm_normalization.system_prompt(ancient.code)
    raise ValueError(f"unknown step {step!r}. Steps: {', '.join(PROMPT_STEPS)}")


def _voice_language(ancient: AncientLanguage, voice_language: str | None) -> ModernLanguage:
    return languages.modern(voice_language or ancient.default_voice_language)


def _method(method: str) -> str:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}. Methods: {', '.join(METHODS)}")
    return method


def _chunks(ipa: Any, language: str) -> list[chunks.Chunk]:
    """The chunks of `ipa`: a chunk list as it is, a token list or a written line cut into chunks."""
    if isinstance(ipa, str):
        ipa = ipa_tokens.parse(ipa, language)
    items = list(ipa)
    if items and all(isinstance(item, str) for item in items):
        pieces, _ = chunks.from_ipa(items)
        return pieces or [{"text": "", "ipa": items}]
    return chunks.ensure(items)


def _pieces(text: str) -> list[str]:
    parts = chunks.split(text) or [text]
    if len(parts) > 1:
        log.info(
            "splitting %s characters into %s pieces (IPA limit %s)",
            len(text),
            len(parts),
            config.current().max_chars,
        )
    return parts
