"""Before step 0. A passage in a modern language, transcreated into an ancient one.

`translate` turns a passage written in any modern language into one of our
ancient languages. The aim is transcreation, not word-for-word translation:
the line should read as if a native author of that time had composed it, in
the language's own idiom, word order, and vocabulary. Authenticity comes
first and meaning second: a sentence may be recast, a modern idiom replaced
by a native one, and a modern object or concept rendered by its period
equivalent, as long as every thought, the tone, and the intent survive.
The line comes out in our spelling standard, ready for `to_ipa`.

`effort` decides how hard `translate` works the tier (see `llm.ensemble`),
exactly as for `normalize`, `to_ipa`, and `respell`. At "ultra", the
default, every model of the tier transcreates the passage, scores its own
line, and rewrites it from that assessment. The same model then scores the
rewrite. The rewrite stands only when that score is higher than the score
of the first line. Each standing line is scored by every model still in the
tier, and `translate` returns the line with the highest mean.

The system prompt shows the language by example: the sample texts
(`data/<code>/texts.json`) and the sentences of the to-IPA examples
(`data/<code>/examples.txt`), see `rules.translation_examples`. Each one is
paired with a translation into the passage's modern language, so the
examples read from the modern line to the ancient one, the direction of the
task. Those translations are made once per language pair by the first model
of the tier (the next one, if it fails), in batches, and kept for the
process; the LLM cache keeps them across runs. They are written as natural
modern speech, the way a passage to translate would be, not word for word.

The model reasons about the sense of the passage, then about how a native
author would put it, then about each word form, then writes the line.

`score_translation` judges a transcreation that already exists, on four
criteria in a fixed order: authenticity, grammar (with our spelling),
meaning, and format. `improve_translation` scores a transcreation, then
rewrites it from that assessment.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from .. import chunks, config, languages, rules
from ..config import Effort, Tier
from ..errors import TTSError
from ..languages import AncientLanguage
from . import client as llm
from . import ensemble
from .schemas import ExampleGlosses, TranslatedText, TranslationRevision, TranslationScore

log = logging.getLogger("ancient_language_tts")

# Authenticity is whether a native author of that time could have written
# the line. Grammar covers the forms and our spelling standard. Meaning is
# the passage's thoughts, tone, and intent; liberal phrasing is not a fault.
# Format is the line being only the ancient text. `score` is this weighted
# mean, scaled from 0-100 to 0-1000.
WEIGHTS = {"authenticity": 5.0, "grammar": 4.0, "meaning": 3.0, "format": 2.0}

# Examples are glossed into the modern language this many lines per call.
GLOSS_BATCH = 25

# The language of the examples' glosses when the passage's language is not given.
DEFAULT_GLOSS_LANGUAGE = "English"

# One to eight characters repeated six times or more in a row: a gloss that looped.
_LOOP = re.compile(r"(.{1,8}?)\1{5,}")

# (ancient code, modern language, ancient line) -> that line in the modern language.
_GLOSSES: dict[tuple[str, str, str], str] = {}

Pairs = list[tuple[str, str]]


# Common ISO 639-1 codes a passage may be named by, beyond the voice languages
# of `languages.MODERN`. Any other code or name is passed to the model as given.
_CODES = {
    "ar": "Arabic", "bg": "Bulgarian", "cs": "Czech", "da": "Danish", "de": "German",
    "es": "Spanish", "fi": "Finnish", "fr": "French", "he": "Hebrew", "hi": "Hindi",
    "hr": "Croatian", "hu": "Hungarian", "ja": "Japanese", "ko": "Korean", "lv": "Latvian",
    "no": "Norwegian", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "sk": "Slovak", "sl": "Slovenian", "sr": "Serbian", "sv": "Swedish", "tr": "Turkish",
    "zh": "Chinese",
}


def modern_name(source: str | None) -> str | None:
    """The name of the passage's language: a known code becomes its name, any other name stays."""
    if source is None:
        return None
    cleaned = " ".join(source.split())
    if not cleaned:
        return None
    if cleaned.lower() in _CODES:
        return _CODES[cleaned.lower()]
    try:
        return languages.modern(cleaned).name
    except ValueError:
        return cleaned


def _gloss_language(modern: str | None) -> str:
    return modern or DEFAULT_GLOSS_LANGUAGE


def _passage_language(modern: str | None) -> str:
    return modern or "a modern language"


# --- The examples, glossed into the modern language -------------------------


def gloss_system_prompt(language: AncientLanguage, modern: str) -> str:
    return (
        f"You translate lines of {language.name} ({language.era}) into {modern}.\n"
        f"Write each line the way a fluent native speaker of {modern} would "
        "naturally say the same thing today: idiomatic, not word for word, "
        "in the register of the original (solemn stays solemn, plain stays "
        "plain, verse may stay elevated). Keep every thought, the tone, and "
        f"the intent. Give names in their usual {modern} form.\n"
        f"Each translation will stand beside its original as an example of "
        f"how a {modern} sentence is put in {language.name}, so it must sound "
        f"like ordinary {modern}, not like a translation.\n"
        "Answer with one entry for every numbered line, with its number. No "
        "notes, no quotation marks."
    )


def _sound_gloss(original: str, gloss: str) -> bool:
    """False for a gloss that ran away: far longer than its line, or one short piece repeated."""
    if not gloss or len(gloss) > 3 * len(original) + 80:
        return False
    return _LOOP.search(gloss) is None


def _gloss_batch(batch: list[str], language: AncientLanguage, modern: str) -> dict[str, str]:
    """The sound glosses of one batch. A missing or runaway gloss is left out, for a later batch."""
    numbered = "\n".join(f"{index}. {line}" for index, line in enumerate(batch, start=1))
    result = llm.ask(
        ExampleGlosses,
        gloss_system_prompt(language, modern),
        f"Lines of {language.name}:\n{numbered}",
    )
    found: dict[str, str] = {}
    for gloss in result.glosses:
        if not 1 <= gloss.number <= len(batch):
            continue
        original = batch[gloss.number - 1]
        text = _clean(gloss.text)
        if _sound_gloss(original, text):
            found[original] = text
        else:
            log.info("dropping a gloss of %r: %s", original, text[:120])
    if not found:
        raise TTSError(f"The model translated none of {len(batch)} example lines.")
    return found


def example_pairs(language: str, modern: str, tier: Tier = "high") -> Pairs:
    """Each translation example of `language` with its translation into `modern`.

    Returns `(modern line, ancient line)` pairs. The first model of `tier`
    (or of `models`, when set) translates them. A gloss that is missing or
    ran away is asked again in a later batch; what the first model still
    cannot translate, the next model does. Raises `TTSError` when a line is
    left untranslated by every model.
    """
    language = languages.ancient(language)
    texts = rules.translation_examples(language.code)
    remember = config.current().cache
    glossed: dict[str, str] = {}
    if remember:
        for line in texts:
            known = _GLOSSES.get((language.code, modern, line))
            if known is not None:
                glossed[line] = known
    missing = [line for line in texts if line not in glossed]
    if not missing:
        return [(glossed[line], line) for line in texts]
    names = ensemble.models(tier)
    if not names:
        raise TTSError("No LLM models configured.")
    log.info(
        "translating %s %s examples into %s (%s)",
        len(missing),
        language.code,
        modern,
        names[0],
    )
    # Each round sends the lines still missing, in batches. A line dropped
    # from one batch lands in a different batch the next round, so its
    # retry is a new request rather than the cached answer. Each model gets
    # `ensemble.ATTEMPTS` rounds before the next model takes the rest.
    pending = missing
    for name in names:
        for _ in range(ensemble.ATTEMPTS):
            for start in range(0, len(pending), GLOSS_BATCH):
                batch = pending[start : start + GLOSS_BATCH]
                result = ensemble.try_model(
                    name,
                    lambda batch=batch: _gloss_batch(batch, language, modern),
                    "example translation",
                )
                for line, gloss in (result or {}).items():
                    glossed[line] = gloss
                    if remember:
                        _GLOSSES[(language.code, modern, line)] = gloss
            pending = [line for line in pending if line not in glossed]
            if not pending:
                return [(glossed[line], line) for line in texts]
        log.info("%s left %s examples untranslated; the next model translates them", name, len(pending))
    raise TTSError(
        f"No model could translate {len(pending)} {language.name} examples into {modern} "
        f"({', '.join(names)})."
    )


# --- Shared prompt parts ----------------------------------------------------


def _reconstructed(language: AncientLanguage) -> str:
    if not language.code.endswith("-pro"):
        return ""
    return (
        f"{language.name} is reconstructed. Use securely reconstructed roots "
        "and the language's productive derivation and inflection, as the "
        "standard handbooks do, and the vocabulary the examples use. Where "
        "no root is secure for a modern item, describe it with words that are.\n"
    )


def _transcreation(language: AncientLanguage, modern: str | None) -> str:
    return (
        "Transcreation, not translation: write what a gifted native author "
        "of that time would have written to say the same thing to their own "
        f"people. The text must read as if it had been composed in {language.name}, "
        "never as if it had been translated into it.\n"
        "Authenticity comes first, then meaning. You are free, and expected, to:\n"
        "- recast each sentence in the structure, word order, and rhythm the "
        "language itself prefers;\n"
        "- put each thought in the language's own idiom, formula, proverb, or "
        f"turn of phrase instead of the {_passage_language(modern)} one;\n"
        "- render a modern concept, object, or institution by its nearest "
        "equivalent in that world, or by a native circumlocution;\n"
        "- add or drop a small word, particle, or connective where the "
        "language naturally would;\n"
        "- choose the register, figures of speech, and conventions native "
        "texts use for this kind of content.\n"
        "Keep every thought of the passage, its tone, and its intent. Do not "
        "add a new idea and do not drop one.\n"
        "Never calque: no word-for-word rendering of a modern idiom, no "
        "modern word order where the language would put the words otherwise, "
        "no loan word the language did not have. Prefer the attested "
        "vocabulary of that period, and never invent a word where an "
        "attested one exists. Keep names, adapted to the language the way "
        "its own texts adapt foreign names.\n"
        f"{_reconstructed(language)}"
    )


def line_format(language: AncientLanguage) -> str:
    return (
        "How the line is written\n"
        f"The line is the text in {language.name} only, in our spelling "
        "standard: the letters or script, the transliteration, and every "
        "length mark, accent or tone mark, breathing, and other diacritic "
        "the standard gives each word, the way the examples write them. No "
        "asterisks.\n"
        "Capitals and punctuation the way the examples use them. Keep the "
        "passage's sentence breaks unless the language would join or split "
        "those thoughts differently.\n"
        "No translation, gloss, notes, alternatives, brackets, quotation "
        "marks around the line, or markdown."
    )


def _examples_block(language: AncientLanguage, modern: str | None, pairs: Pairs) -> str:
    gloss = _gloss_language(modern)
    lines = "\n\n".join(f"{gloss}: {modern_line}\n{language.name}: {line}" for modern_line, line in pairs)
    return (
        "Examples\n"
        f"Each pair is a line in {gloss}, then the same thought as "
        f"{language.name} puts it, written in our spelling standard. Read each "
        f"pair from the {gloss} line to the {language.name} line: it shows "
        "how the language says what a modern speaker would say that way. "
        "Learn from them the vocabulary, the idiom, the word order and "
        "sentence rhythm, the connectives and particles, and the spelling "
        "and marks of our standard (letters, script, length marks, accents, "
        "breathings) exactly as written. When the passage says what an "
        "example says, the example's phrasing is the authentic one. Do not "
        "otherwise copy an example's words where the passage does not call "
        "for them.\n\n"
        f"{lines}"
    )


def _header(language: AncientLanguage, modern: str | None) -> str:
    source = modern or "a modern language (identify it)"
    return f"From: {source}\nInto: {language.name} ({language.code}), {language.era}"


def _context(full: str, done: list[str], language: AncientLanguage) -> str:
    """For one piece of a split passage: the whole passage, and the pieces already written."""
    parts = [
        "This passage is one piece of a longer text. Transcreate only this "
        "piece, so that it continues what is already written.",
        f"The whole text, for context only:\n{full}",
    ]
    if done:
        parts.append(f"The pieces before this one, already in {language.name}:\n{' '.join(done)}")
    return "\n\n".join(parts)


def _user_lines(language: AncientLanguage, modern: str | None, context: str, text: str) -> list[str]:
    lines = [_header(language, modern)]
    if context:
        lines.append(context)
    lines.append(f"Passage:\n{text}")
    return lines


# --- Drafting ----------------------------------------------------------------


def system_prompt(language: str, pairs: Pairs, modern: str | None = None) -> str:
    language = languages.ancient(language)
    return (
        f"You are a master author of {language.name} ({language.era}). You "
        f"transcreate passages written in {_passage_language(modern)} into "
        f"{language.name}.\n"
        f"{_transcreation(language, modern)}"
        f"The text field is the text in {language.name} and nothing else.\n\n"
        f"Language: {language.name} ({language.code}), {language.era}\n\n"
        f"{_examples_block(language, modern, pairs)}\n\n"
        "First, reason carefully about these things, in this order. Each "
        "step uses the result of the step before it.\n"
        "1. Sense. What the passage says, thought by thought; its tone, "
        "register, and intent; each modern idiom, concept, or object the "
        "language has no direct word for.\n"
        "2. Idiom. From that sense, how a native author of that time would "
        "put each thought: the native idiom, period equivalent, or "
        "circumlocution for each item of step 1, and the sentence structure, "
        "word order, connectives, and particles the language prefers, as "
        "the examples use them.\n"
        "3. Words. From that idiom, each word of the line, its lemma, and the "
        "exact form the grammar requires, spelled and marked the way the "
        "examples write it.\n"
        "Then write the line from the words of step 3, in this shape.\n\n"
        f"{line_format(language)}"
    )


def user_prompt(text: str, language: AncientLanguage, modern: str | None = None, context: str = "") -> str:
    return "\n\n".join(_user_lines(language, modern, context, text))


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

    `written_in` names the passage's language (a code such as "en", or any name
    such as "German"); when it is None the model identifies it and the
    examples are glossed in English. `effort` decides how the models of
    `tier` are used (see `llm.ensemble`), as for `normalize`. The first
    model of the tier also translates the examples. A passage longer than
    `max_chars` is split on sentence boundaries; each piece is transcreated
    with the whole passage and the pieces already written as context, and
    the pieces are joined in order with a space. When `models` is set, that
    list is the tier. Settings are the settings of `config`; `tier` and
    `effort` left as None come from them (default "high" and "ultra").
    """
    language = languages.ancient(language)
    modern = modern_name(written_in)
    with config.scope(**settings):
        tier, effort = ensemble.choose(tier, effort)
        full = text.strip()
        parts = chunks.split(full)
        if not parts:
            raise ValueError("text is empty")
        llm.require_key()
        pairs = example_pairs(language.code, _gloss_language(modern), tier)
        if len(parts) > 1:
            log.info(
                "splitting %s characters into %s pieces (limit %s)",
                len(full),
                len(parts),
                config.current().max_chars,
            )
        lines: list[str] = []
        for index, part in enumerate(parts, start=1):
            context = ""
            if len(parts) > 1:
                log.info("translating piece %s/%s, %s characters", index, len(parts), len(part))
                context = _context(full, lines, language)
            lines.append(_ensemble(part, language, modern, pairs, context, tier, effort))
        return " ".join(lines)


def _ensemble(
    text: str,
    language: AncientLanguage,
    modern: str | None,
    pairs: Pairs,
    context: str,
    tier: Tier,
    effort: Effort,
) -> str:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("text is empty")
    winner, line, mean = ensemble.run(
        ensemble.models(tier),
        effort,
        draft=lambda name: _draft(cleaned, language, modern, pairs, context, name),
        judge=lambda name, translated: _judge(cleaned, translated, language, modern, pairs, context, name),
        revise=lambda name, translated, assessed: _revise(
            cleaned,
            translated,
            language,
            modern,
            pairs,
            context,
            name,
            assessed["reasoning"],
            assessed["score"],
        )["text"],
        label=language.code,
        noun="translation",
    )
    log.info(
        "%s translated: %s (%s, effort %s, mean %s)",
        language.code,
        line,
        winner,
        effort,
        ensemble.show_mean(mean),
    )
    return line


def _draft(
    text: str,
    language: AncientLanguage,
    modern: str | None,
    pairs: Pairs,
    context: str,
    model: str,
) -> str:
    result = llm.ask(
        TranslatedText,
        system_prompt(language.code, pairs, modern),
        user_prompt(text, language, modern, context),
    )
    line = _clean(result.text)
    if not line:
        raise TTSError("The model returned an empty translation.")
    log.info("%s translation draft: %s (%s)", language.code, line, model)
    return line


# --- Scoring -----------------------------------------------------------------


def score_system_prompt(language: str, pairs: Pairs, modern: str | None = None) -> str:
    language = languages.ancient(language)
    return (
        "Your task is to judge one transcreation of a passage written in "
        f"{_passage_language(modern)} into {language.name}, exactly as written.\n"
        "A transcreation aims at what a native author of that time would "
        "have written to say the same thing: authenticity first, then "
        "meaning. A recast sentence, a native idiom in place of a modern "
        "one, and a period equivalent or circumlocution for a modern item "
        "are what a good line does, not faults. A line that follows the "
        "modern passage word for word is a weak line, even when every form "
        "in it is correct.\n"
        "The examples are what authentic text of the language does. Where "
        "they give a word, a form, or a mark, that is the right one.\n"
        "You are scoring this line. A new line is not your answer.\n\n"
        f"{line_format(language)}\n\n"
        f"Language: {language.name} ({language.code}), {language.era}\n\n"
        f"{_examples_block(language, modern, pairs)}\n\n"
        "Score four criteria, 0-100 each, reasoning about each in this "
        "order. Each step uses the result of the step before it.\n\n"
        "authenticity — would a native author of that time have written "
        "this? Reason: each phrase calqued from the modern passage; each "
        "word that is anachronistic, invented, or a loan the language did "
        "not have, where a native word exists; whether the word order, "
        "sentence structure, connectives, particles, and style are the "
        "language's own, as the examples show them. A sentence only a "
        "modern speaker would build, or an invented or anachronistic word "
        "where a native one exists, drops it below 30.\n\n"
        "grammar — is every form correct and in our standard? Reason: from "
        "that, for each word, the form the grammar requires (case, number, "
        "gender, person, tense, mood, agreement, government), and the "
        "spelling and marks the examples give it. Ungrammatical forms or "
        "another spelling convention drop it below 30.\n\n"
        "meaning — does the line say what the passage says? Reason: from "
        "those forms, each thought of the passage and whether the line "
        "conveys it, with its tone and intent; each thought lost, reversed, "
        "or added. Liberal phrasing is not a fault. A central thought lost "
        "or reversed drops it below 30.\n\n"
        "format — is the line only the ancient text, written the way the "
        "examples write one? Reason: from that, any gloss, note, "
        "alternative, bracket, quotation mark, markdown, asterisk, or modern "
        "word left untranslated; capitals and punctuation. Any of these "
        "drops it below 30.\n\n"
        "First, reason carefully about each criterion. Then score them and "
        "give a one-sentence verdict. Be strict: reserve scores above 80 "
        "for a line you would accept without hesitation."
    )


def score_user_prompt(
    text: str,
    translated: str,
    language: AncientLanguage,
    modern: str | None = None,
    context: str = "",
) -> str:
    lines = _user_lines(language, modern, context, text)
    lines.append(f"Line:\n{translated}")
    lines.append("After your analysis, score this line.")
    return "\n\n".join(lines)


def score_translation(
    text: str,
    translated: str,
    language: str,
    *,
    written_in: str | None = None,
    model: str | None = None,
    **settings: Any,
) -> dict[str, Any]:
    """Score how well `translated` transcreates `text` into the ancient `language`.

    `written_in` names the passage's language, as for `translate`. `model`
    is one OpenRouter id, and it is the only model asked; it also translates
    the examples. Left as None, it is the first model of the tier. Settings are the settings of `config`. The dict has
    `reasoning` and `score`, which runs from 0 to 1000.
    """
    cleaned_text, cleaned = _check(text, translated)
    language = languages.ancient(language)
    modern = modern_name(written_in)
    with config.scope(**settings):
        name = ensemble.first_model(model)
        with config.scope(models=name):
            llm.require_key()
            pairs = example_pairs(language.code, _gloss_language(modern))
            return _judge(cleaned_text, cleaned, language, modern, pairs, "", name)


def _check(text: str, translated: str) -> tuple[str, str]:
    cleaned_text = text.strip()
    cleaned = translated.strip()
    if not cleaned_text:
        raise ValueError("text is empty")
    if not cleaned:
        raise ValueError("translation is empty")
    return cleaned_text, cleaned


def _total(scores: dict[str, int]) -> int:
    """Weighted mean of the 0-100 criteria, scaled to 0-1000."""
    weight = sum(WEIGHTS.values())
    mean = sum(scores[name] * WEIGHTS[name] for name in WEIGHTS) / weight
    return round(mean * 10)


def _reasoning(result: TranslationScore) -> str:
    steps = (
        ("Authenticity", result.authenticity),
        ("Grammar", result.grammar),
        ("Meaning", result.meaning),
        ("Format", result.format),
        ("Verdict", result.verdict),
    )
    return "\n\n".join(f"{title}\n{body.strip()}" for title, body in steps)


def _judge(
    text: str,
    translated: str,
    language: AncientLanguage,
    modern: str | None,
    pairs: Pairs,
    context: str,
    model: str,
) -> dict[str, Any]:
    result = llm.ask(
        TranslationScore,
        score_system_prompt(language.code, pairs, modern),
        score_user_prompt(text, translated, language, modern, context),
    )
    scores = {name: getattr(result, f"{name}_score") for name in WEIGHTS}
    score = _total(scores)
    log.info("%s translation score: %s (%s)", language.code, score, model)
    return {"reasoning": _reasoning(result), "score": score}


# --- Improving ---------------------------------------------------------------


def improve_system_prompt(language: str, pairs: Pairs, modern: str | None = None) -> str:
    language = languages.ancient(language)
    return (
        f"You are a master author of {language.name} ({language.era}). You "
        f"correct a transcreation of a passage written in "
        f"{_passage_language(modern)} into {language.name}.\n"
        "You are given the passage, a transcreation of it, and an assessment "
        "of that transcreation. Rewrite the line so it reads as text a "
        "native author of that time would have written, says what the "
        "passage says, and is grammatical and spelled in our standard. Keep "
        "every part the assessment finds good. Change a part to repair a "
        "mistake that the grammar, the examples, or the passage confirms, or "
        "to replace a calque or a modern structure with the language's own "
        "way of saying it.\n"
        f"{_transcreation(language, modern)}"
        f"The text field is the corrected text in {language.name} and nothing else.\n\n"
        f"Language: {language.name} ({language.code}), {language.era}\n\n"
        f"{_examples_block(language, modern, pairs)}\n\n"
        "First, reason carefully about these things, in this order. Each "
        "step uses the result of the step before it.\n"
        "1. Faults. Take each mistake the assessment names and check it "
        "against the grammar, the examples, and the passage. Keep the parts "
        "the assessment leaves standing.\n"
        "2. Idiom. From those faults, how a native author of that time would "
        "put each thought the faults touch: the native idiom, period "
        "equivalent, or circumlocution, and the structure and word order "
        "the language prefers.\n"
        "3. Words. From that idiom, each word that changes, its lemma, and "
        "the exact form the grammar requires, spelled and marked the way "
        "the examples write it.\n"
        "Then write the line from the words of step 3, in this shape.\n\n"
        f"{line_format(language)}"
    )


def improve_user_prompt(
    text: str,
    translated: str,
    language: AncientLanguage,
    assessment: str,
    score: int,
    modern: str | None = None,
    context: str = "",
) -> str:
    lines = _user_lines(language, modern, context, text)
    lines.append(f"Line:\n{translated}")
    lines.append(f"Assessment ({score} out of 1000):\n{assessment}")
    lines.append("After your analysis, write the corrected line.")
    return "\n\n".join(lines)


def improve_translation(
    text: str,
    translated: str,
    language: str,
    *,
    written_in: str | None = None,
    model: str | None = None,
    **settings: Any,
) -> dict[str, Any]:
    """Rewrite `translated` after scoring it.

    The call scores the line as `score_translation` does. The rewrite sees
    that reasoning, the passage, the original line, and the glossed
    examples. `model` is the only OpenRouter id asked; left as None, it is
    the first model of the tier. The dict has `text`, `reasoning`, `score`,
    and `assessment`.
    """
    cleaned_text, cleaned = _check(text, translated)
    language = languages.ancient(language)
    modern = modern_name(written_in)
    with config.scope(**settings):
        name = ensemble.first_model(model)
        with config.scope(models=name):
            llm.require_key()
            pairs = example_pairs(language.code, _gloss_language(modern))
            scored = _judge(cleaned_text, cleaned, language, modern, pairs, "", name)
            revised = _revise(
                cleaned_text, cleaned, language, modern, pairs, "", name, scored["reasoning"], scored["score"]
            )
    revised["score"] = scored["score"]
    revised["assessment"] = scored["reasoning"]
    return revised


def _revision_reasoning(result: TranslationRevision) -> str:
    steps = (
        ("Faults", result.faults),
        ("Idiom", result.idiom),
        ("Words", result.words),
    )
    return "\n\n".join(f"{title}\n{body.strip()}" for title, body in steps)


def _revise(
    text: str,
    translated: str,
    language: AncientLanguage,
    modern: str | None,
    pairs: Pairs,
    context: str,
    model: str,
    assessment: str,
    score: int,
) -> dict[str, Any]:
    result = llm.ask(
        TranslationRevision,
        improve_system_prompt(language.code, pairs, modern),
        improve_user_prompt(text, translated, language, assessment, score, modern, context),
    )
    corrected = _clean(result.text)
    if not corrected:
        raise TTSError("The model returned an empty correction.")
    log.info("%s translation revised: %s (%s)", language.code, corrected, model)
    return {"text": corrected, "reasoning": _revision_reasoning(result)}


def _clean(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        inner = text[1:-1].strip()
        if inner:
            text = inner
    return " ".join(text.split())
