"""The public pipeline, one function per step, and `say` for all of them.

    reading = say("φίλος ἐστίν.", "grc")        # IPA, respelling, audio in one call
    reading.save("out/grc.mp3")

    text = translate("In the beginning was the Word", "grc", written_in="en")  # LLM only
    text = normalize(text, "grc", tier="low")    # into our spelling standard (LLM only)
    ipa = to_ipa(text, "grc", tier="low")        # Transcription; str(ipa) is the IPA line
    line = respell_ipa(ipa, "grc", "el")         # IPA → Modern Greek spelling
    line = respell(text, "grc", "el", method="rules")  # or from the spelling in one go
    audio = speak(line, "el", output="out/grc.mp3")
    report = check(ipa, audio)                   # what the recognizer hears; needs [check]
    voices("grc")                                # the voices chosen for Koine, the default first

`say(..., attempts_count=3)` speaks three takes, checks each, and keeps
the one closest to the IPA.

The *language* is the ancient language of the passage (a code such as
"grc" or a name such as "Koine Greek"). The *voice language* is the
modern language the voice reads the respelling in; left out, it is the
language's `default_voice_language`. The *voice* is an ElevenLabs voice id;
left out, `say` uses the first of the language's `voices` in that voice
language (after the `voice` setting, `ELEVENLABS_VOICE_ID`).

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

import importlib.util
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from . import chunks, config, ipa_tokens, languages, rule_based, rules, tts, voice_lists
from . import llm as llm_steps
from .config import Effort, Tier
from .languages import AncientLanguage, ModernLanguage
from .llm import ipa as llm_ipa
from .llm import normalization as llm_normalization
from .llm import respelling as llm_respelling
from .results import Audio, PhoneticReport, Reading, Take, Transcription
from .voice_lists import Voice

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
    `speak` does not know the ancient language, so it never picks one of
    its `voices`; `say` and `Pipeline.speak` do.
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
    attempts_count: int | None = None,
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

    With `attempts_count=n`, the respelling is spoken `n` times, with the
    ElevenLabs seeds `seed`, `seed + 1`, ... (`seed` left out: 0, 1, ...),
    each take is heard back and checked against the IPA (`check`), and the
    take with the lowest mismatch is kept (the earliest on a tie). The
    `Reading` then also has that take's `report` and every take in
    `takes`. Left as None, nothing is checked and the phoneme recognizer
    is never loaded.

    `voice` left out, the `voice` setting (`ELEVENLABS_VOICE_ID`) reads it,
    then the first of `voices(language, voice_language)`, then the voice
    language's bundled voice.
    """
    ancient = languages.ancient(language)
    modern = _voice_language(ancient, voice_language)
    llm = _method(method) == "llm"
    attempts = _attempts(attempts_count)
    if attempts is not None:
        _require_hearing()  # fail before paying for anything
    if llm:
        rules.pair(ancient.code, modern.code)  # fail before paying for the IPA
    with config.scope(**settings):
        voice = _voice(ancient, modern, voice)
        ipa = to_ipa(text, ancient.code, method=method, tier=tier, effort=effort)
        if llm:
            line = respell_ipa(ipa, ancient.code, modern.code, method=method, tier=tier, effort=effort)
        else:
            line = respell(text, ancient.code, modern.code, method=method)
        if attempts is None:
            audio = speak(line, modern.code, voice=voice, seed=seed, output=output)
            report, takes = None, ()
        else:
            takes = _takes(line, modern.code, ipa, ancient.code, attempts, voice=voice, seed=seed)
            best = min(takes, key=lambda take: take.report.mismatch)
            audio, report = best.audio, best.report
            if output is not None:
                log.info("wrote %s", audio.save(output))
    return Reading(
        text=text.strip(),
        language=ancient.code,
        voice_language=modern.code,
        method=method,
        ipa=ipa,
        respelling=line,
        audio=audio,
        report=report,
        takes=tuple(takes),
    )


def voices(language: str, voice_language: str | None = None) -> list[Voice]:
    """The ElevenLabs voices chosen for the ancient `language`, in the list's order.

    Each `Voice` has its `id` (pass it as `voice=`), `name`, `gender`, the
    `voice_language` it reads in, and its `mismatch`: its mean mismatch in
    the language's test (0 is perfect), with the other metrics beside it.
    The order is the list's own, chosen by ear, not the mismatch. With `voice_language`, only the voices
    that read in it. The first voice for a voice language is the one `say`
    uses when no voice is given. An empty list means the voice language's
    bundled voice reads it.
    """
    return voice_lists.voices(language, voice_language)


def check(
    ipa: Sequence[chunks.Chunk] | Sequence[str] | str,
    audio: str | Path | bytes | Any,
    language: str | None = None,
    *,
    pause_ms: int | None = None,
) -> PhoneticReport:
    """Hear `audio` with the local phoneme recognizer and compare it with `ipa`.

    `ipa` is what the audio should say: a `Transcription` (which knows its
    language), a list of chunks, a bare token list, or a written IPA line.
    `audio` is a file path, encoded bytes (an `Audio` from `speak`), or a
    16 kHz numpy waveform. `language` is the ancient language of the IPA;
    it may be left out for a `Transcription`. A silence of `pause_ms`
    (default 300) or longer is a space in the heard line.

    Needs the optional dependencies: pip install 'ancient-language-tts[check]'.
    The recognizer's weights download on first use.
    """
    code = language if language is not None else getattr(ipa, "language", None)
    if code is None:
        raise TypeError("check needs `language` unless `ipa` is a Transcription")
    code = languages.ancient(code).code
    hearing = _require_hearing()
    if pause_ms is None:
        pause_ms = hearing.PAUSE_MS
    if isinstance(ipa, str):
        expected: Sequence[str] | str = ipa.strip()
        line = expected
    else:
        items = list(ipa)
        expected = chunks.join_ipa(chunks.ensure(items)) if items and isinstance(items[0], dict) else items
        line = ipa_tokens.render(expected)
    frames = hearing.recognize_phonemes(audio, language=code)
    comparison = hearing.compare(expected, frames, code)
    heard = comparison.frames  # collapsed, modifiers attached: what was aligned
    return PhoneticReport(
        language=code,
        expected=line,
        heard=ipa_tokens.render(comparison.heard_tokens(pause_ms)),
        mismatch=comparison.mismatch,
        penalty=comparison.penalty,
        weight=comparison.weight,
        expected_phonemes=len(comparison.expected),
        heard_phonemes=len(heard),
        frames=len(frames),
        confidence=sum(f["confidence"] for f in heard) / len(heard) if heard else None,
        mistakes=tuple(comparison.breakdown()),
        comparison=comparison,
    )


def _takes(
    line: str,
    voice_language: str,
    ipa: Transcription,
    language: str,
    attempts: int,
    *,
    voice: str | None,
    seed: int | None,
) -> list[Take]:
    """Speak `line` `attempts` times with consecutive seeds, and check each take against `ipa`."""
    first = 0 if seed is None else seed
    takes = []
    for number in range(attempts):
        take_seed = (first + number) % (tts.SEED_MAX + 1)
        audio = speak(line, voice_language, voice=voice, seed=take_seed)
        report = check(ipa, audio, language)
        log.info("take %s/%s (seed %s): mismatch %.3f", number + 1, attempts, take_seed, report.mismatch)
        takes.append(Take(seed=take_seed, audio=audio, report=report))
    return takes


def _attempts(attempts_count: int | None) -> int | None:
    if attempts_count is None:
        return None
    if isinstance(attempts_count, bool) or not isinstance(attempts_count, int) or attempts_count < 1:
        raise ValueError(f"attempts_count must be a whole number of at least 1, or None; got {attempts_count!r}")
    return attempts_count


# What the phoneme recognizer imports when it loads (the `check` extra).
_HEARING_MODULES = ("onnxruntime", "torch", "lhotse", "huggingface_hub", "scipy", "soundfile")


def _require_hearing() -> Any:
    """The `hearing` package, or an ImportError naming what to install.

    Only looks the recognizer's dependencies up; the model itself loads on
    the first recognition.
    """
    missing = [name for name in _HEARING_MODULES if importlib.util.find_spec(name) is None]
    if missing:
        raise ImportError(
            f"phonetic checks need {', '.join(missing)}: pip install 'ancient-language-tts[check]'"
        )
    from . import hearing

    return hearing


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


def _voice(ancient: AncientLanguage, modern: ModernLanguage, voice: str | None) -> str | None:
    """The voice to read `ancient` in `modern`: `voice`, else None when the `voice` setting is set
    (`tts` reads it), else the first listed voice of the pair, else None (the bundled voice).

    Call inside `config.scope`, so the `voice` setting is the call's.
    """
    if voice or config.current().voice:
        return voice
    return voice_lists.default_voice(ancient.code, modern.code)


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
