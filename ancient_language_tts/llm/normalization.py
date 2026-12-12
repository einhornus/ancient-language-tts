"""Step 0. An ancient-language passage in any convention, brought to our standard.

Texts in one ancient language are printed in many conventions: with or
without macrons, polytonic or monotonic or transliterated Greek, older
handbook notations for a reconstruction, accented or bare proto-forms.
Our rules and examples are written for one academic standard per language.
`normalize` rewrites a passage into that standard: the same words, in the
same order, spelled and marked the way our examples write them. Latin gets
its macrons, Proto-Slavic its Serbo-Croatian-style accent marks, Old
English its macrons and dotted ċ ġ, and an older notation its modern
letter.

`effort` decides how hard `normalize` works the tier (see `llm.ensemble`),
exactly as for `to_ipa` and `respell`. At "ultra", the default, every model
of the tier normalizes the passage, scores its own line, and rewrites it
from that assessment. The same model then scores the rewrite. The rewrite
stands only when that score is higher than the score of the first line.
Each standing line is scored by every model still in the tier, and
`normalize` returns the line with the highest mean.

The system prompt shows the standard by example only: the language's
sample texts (`data/<code>/texts.json`), which are written in it. The
phonetic rules are not included. The model is told to learn the standard
from the examples. It reasons about the conventions of the passage, then
about each word that changes, then writes the line.

`score_normalization` judges a normalization that already exists, on three
criteria in a fixed order: spelling, marks, and fidelity to the passage.
`improve_normalization` scores a normalization, then rewrites it from that
assessment.
"""

from __future__ import annotations

import logging
from typing import Any

from .. import chunks, config, languages, rules
from ..config import Effort, Tier
from ..errors import TTSError
from ..languages import AncientLanguage
from . import client as llm
from . import ensemble
from .schemas import NormalizedText, NormalizeRevision, NormalizeScore

log = logging.getLogger("ancient_language_tts")

# Spelling is the letters and notation. Marks are the diacritics the
# standard gives each word. Fidelity is keeping the passage's words: a
# translated or modernized line is worse than an unnormalized one. `score`
# is this weighted mean, scaled from 0-100 to 0-1000.
WEIGHTS = {"spelling": 4.0, "marks": 4.0, "fidelity": 5.0}

LINE_FORMAT = (
    "How the line is written\n"
    "The line is the passage itself, in our standard. The same words in the "
    "same order: do not translate, paraphrase, or modernize, do not replace "
    "a word with its form in a daughter language or another stage of the "
    "language, and do not add or drop a word.\n"
    "Change the spelling and the marks only. Use the letters, the "
    "transliteration, and the notation the examples use. Write every length "
    "mark, accent or tone mark, breathing, and other diacritic the standard "
    "gives the word, the way the examples write it. Where the passage lacks "
    "a mark the standard writes, restore it from the grammar and the "
    "dictionary, as a modern edition of the language does. Where the "
    "passage has a mark the standard does not write, drop it.\n"
    "Keep a leading asterisk exactly where the passage has one. Add none "
    "and drop none.\n"
    "Keep the capitals of the passage, word for word, and its punctuation. "
    "No IPA, no notes, no quotation marks around the line, and no markdown."
)


def _standard_block(code: str) -> str:
    texts = "\n".join(rules.standard_texts(code))
    return (
        "Examples of our standard\n"
        "Each line is written the way our standard writes it. Learn the "
        "standard from them: which letters and which transliteration are "
        "used, how each mark is written and where it goes, which vowels "
        "carry a length mark, and which carry an accent and which accent. A "
        "passage in another convention is rewritten into the convention of "
        "these lines. When the passage presents the same choice, follow the "
        "decision the examples make. The examples show how a word is "
        "spelled, not which word to write: never replace a word of the "
        "passage, its stem, or its ending with a form found in the examples.\n"
        f"{texts}"
    )


def system_prompt(language: str) -> str:
    language = languages.ancient(language)
    return (
        f"You bring a passage of {language.name} into one academic standard of "
        "spelling.\n"
        "The passage may follow another edition's convention, an older "
        "handbook notation, a transliteration, or no marks at all. You "
        "rewrite it so it is spelled and marked exactly the way our "
        "examples are. You do not translate, modernize, or change the "
        "words. The text field is the normalized passage and nothing else.\n\n"
        f"Language: {language.name} ({language.code}), {language.era}\n\n"
        f"{_standard_block(language.code)}\n\n"
        "First, reason carefully about these things, in this order. Each "
        "step uses the result of the step before it.\n"
        "1. Conventions. Name the conventions this passage follows, and for "
        "each one that differs from ours, the form the examples give it.\n"
        "2. Words. From those conventions, take each word whose spelling or "
        "marks change. Give its form in our standard and the marks it "
        "takes, and name the grammatical or dictionary fact that settles "
        "each mark.\n"
        "Then write the line from the words of step 2, in this shape.\n\n"
        f"{LINE_FORMAT}"
    )


def user_prompt(text: str, language: AncientLanguage) -> str:
    return f"Language: {language.name} ({language.code}), {language.era}\n\nPassage:\n{text}"


def normalize(
    text: str,
    language: str,
    *,
    tier: Tier | None = None,
    effort: Effort | None = None,
    **settings: Any,
) -> str:
    """Rewrite `text` into our spelling standard for `language`, keeping the best line of each piece.

    `effort` decides how the models of `tier` are used (see `llm.ensemble`),
    as for `to_ipa`. A passage longer than `max_chars` is split on sentence
    boundaries, each piece is normalized on its own, and the pieces are
    joined in order with a space. When `models` is set, that list is the
    tier. Settings are the settings of `config`; `tier` and `effort` left
    as None come from them (default "high" and "ultra").
    """
    with config.scope(**settings):
        tier, effort = ensemble.choose(tier, effort)
        parts = chunks.split(text)
        if not parts:
            raise ValueError("text is empty")
        if len(parts) > 1:
            log.info(
                "splitting %s characters into %s pieces (limit %s)",
                len(text.strip()),
                len(parts),
                config.current().max_chars,
            )
        lines: list[str] = []
        for index, part in enumerate(parts, start=1):
            if len(parts) > 1:
                log.info("normalizing piece %s/%s, %s characters", index, len(parts), len(part))
            lines.append(_ensemble(part, language, tier, effort))
        return " ".join(lines)


def _ensemble(text: str, source: str, tier: Tier, effort: Effort = "ultra") -> str:
    language = languages.ancient(source)
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("text is empty")
    ensemble.check(effort)
    llm.require_key()
    winner, line, mean = ensemble.run(
        ensemble.models(tier),
        effort,
        draft=lambda name: _draft(cleaned, language, name),
        judge=lambda name, normalized: _judge(cleaned, normalized, language.code, name),
        revise=lambda name, normalized, assessed: _revise(
            cleaned, normalized, language.code, name, assessed["reasoning"], assessed["score"]
        )["text"],
        label=language.code,
        noun="normalization",
    )
    if len(line.split()) != len(cleaned.split()):
        log.warning(
            "%s normalization has %s words, the passage %s: %s",
            language.code,
            len(line.split()),
            len(cleaned.split()),
            line,
        )
    log.info(
        "%s normalized: %s (%s, effort %s, mean %s)",
        language.code,
        line,
        winner,
        effort,
        ensemble.show_mean(mean),
    )
    return line


def _draft(text: str, language: AncientLanguage, model: str) -> str:
    result = llm.ask(NormalizedText, system_prompt(language.code), user_prompt(text, language))
    line = _clean(result.text)
    if not line:
        raise TTSError("The model returned an empty normalization.")
    log.info("%s normalization draft: %s (%s)", language.code, line, model)
    return line


def score_system_prompt(language: str) -> str:
    language = languages.ancient(language)
    return (
        f"Your task is to judge one normalization of a passage of {language.name} "
        "into our academic standard of spelling, exactly as written.\n"
        "The examples are what a correct line does. Where they give a "
        "letter or a mark, that is the right one, even "
        "when another edition's convention disagrees.\n"
        "You are scoring this line. A new line is not your answer.\n\n"
        f"{LINE_FORMAT}\n\n"
        f"Language: {language.name} ({language.code}), {language.era}\n\n"
        f"{_standard_block(language.code)}\n\n"
        "Score three criteria, 0-100 each, reasoning about each in this "
        "order. Each step uses the result of the step before it.\n\n"
        "spelling — are the letters and the notation the ones our standard "
        "writes? Reason: for each word, its letters against the examples; "
        "each variant letter, transliteration, or older notation still in "
        "the line. A line that still follows "
        "another convention drops it below 30.\n\n"
        "marks — does each word carry the diacritics our standard gives it? "
        "Reason: from that spelling, for each word, the length marks, accent "
        "or tone marks, breathings, and other diacritics written, against "
        "the ones the grammar and the dictionary give that word in our "
        "standard. Marks missing or wrong on most words drop it below 30.\n\n"
        "fidelity — is this still the passage? Reason: from those marks, "
        "whether the words are the passage's words in the same order; any "
        "word translated, modernized, replaced by a daughter-language form, "
        "added, or dropped; whether capitals and punctuation are kept; "
        "whether anything other than the passage is present. Any of these "
        "drops it below 30.\n\n"
        "First, reason carefully about each criterion. Then score them and "
        "give a one-sentence verdict. Be strict: reserve scores above 80 "
        "for a line you would accept without hesitation."
    )


def score_user_prompt(text: str, normalized: str, language: AncientLanguage) -> str:
    return (
        f"Language: {language.name} ({language.code}), {language.era}\n\n"
        f"Passage:\n{text}\n\n"
        f"Line:\n{normalized}\n\n"
        "After your analysis, score this line."
    )


def score_normalization(
    text: str, normalized: str, language: str, *, model: str | None = None, **settings: Any
) -> dict[str, Any]:
    """Score how well `normalized` brings `text` into our standard for `language`.

    `model` is one OpenRouter id, and it is the only model asked; left as
    None, it is the first model of the tier. Settings
    are the settings of `config`. The dict has `reasoning` and `score`,
    which runs from 0 to 1000.
    """
    cleaned_text = text.strip()
    cleaned = normalized.strip()
    if not cleaned_text:
        raise ValueError("text is empty")
    if not cleaned:
        raise ValueError("normalized text is empty")
    with config.scope(**settings):
        name = ensemble.first_model(model)
        with config.scope(models=name):
            return _judge(cleaned_text, cleaned, language, name)


def _total(scores: dict[str, int]) -> int:
    """Weighted mean of the 0-100 criteria, scaled to 0-1000."""
    weight = sum(WEIGHTS.values())
    mean = sum(scores[name] * WEIGHTS[name] for name in WEIGHTS) / weight
    return round(mean * 10)


def _reasoning(result: NormalizeScore) -> str:
    steps = (
        ("Spelling", result.spelling),
        ("Marks", result.marks),
        ("Fidelity", result.fidelity),
        ("Verdict", result.verdict),
    )
    return "\n\n".join(f"{title}\n{body.strip()}" for title, body in steps)


def _judge(text: str, normalized: str, lang: str, model: str) -> dict[str, Any]:
    language = languages.ancient(lang)
    result = llm.ask(
        NormalizeScore,
        score_system_prompt(language.code),
        score_user_prompt(text, normalized, language),
    )
    scores = {name: getattr(result, f"{name}_score") for name in WEIGHTS}
    score = _total(scores)
    log.info("%s normalization score: %s (%s)", language.code, score, model)
    return {"reasoning": _reasoning(result), "score": score}


def improve_system_prompt(language: str) -> str:
    language = languages.ancient(language)
    return (
        f"You correct a normalization of a passage of {language.name} into our "
        "academic standard of spelling.\n"
        "You are given the passage, a normalization of it, and an "
        "assessment of that normalization. Rewrite the line so it is "
        "spelled and marked the way our standard writes it and keeps the "
        "passage's words. Keep every part the assessment finds correct. "
        "Change a part only to repair a mistake that the examples, the "
        "grammar, or the passage itself confirms.\n"
        "You do not translate, modernize, or change the words. The text "
        "field is the corrected line and nothing else.\n\n"
        f"Language: {language.name} ({language.code}), {language.era}\n\n"
        f"{_standard_block(language.code)}\n\n"
        "First, reason carefully about these things, in this order. Each "
        "step uses the result of the step before it.\n"
        "1. Faults. Take each mistake the assessment names and check it "
        "against the examples, the grammar, and the passage. Keep the words "
        "the assessment leaves standing.\n"
        "2. Words. From those faults, give each word whose spelling or marks "
        "change, its form in our standard, and the fact that settles each "
        "mark.\n"
        "Then write the line from the words of step 2, in this shape.\n\n"
        f"{LINE_FORMAT}"
    )


def improve_user_prompt(
    text: str, normalized: str, language: AncientLanguage, assessment: str, score: int
) -> str:
    return (
        f"Language: {language.name} ({language.code}), {language.era}\n\n"
        f"Passage:\n{text}\n\n"
        f"Line:\n{normalized}\n\n"
        f"Assessment ({score} out of 1000):\n{assessment}\n\n"
        "After your analysis, write the corrected line."
    )


def improve_normalization(
    text: str, normalized: str, language: str, *, model: str | None = None, **settings: Any
) -> dict[str, Any]:
    """Rewrite `normalized` after scoring it.

    The call asks `score_normalization` first. The rewrite sees that
    reasoning, the passage, the original line, and the examples of our
    standard. `model` is the only OpenRouter id asked; left as None, it is
    the first model of the tier. The dict has `text`, `reasoning`, `score`,
    and `assessment`.
    """
    with config.scope(**settings):
        name = ensemble.first_model(model)
        scored = score_normalization(text, normalized, language, model=name)
        with config.scope(models=name):
            revised = _revise(
                text.strip(), normalized.strip(), language, name, scored["reasoning"], scored["score"]
            )
    revised["score"] = scored["score"]
    revised["assessment"] = scored["reasoning"]
    return revised


def _revision_reasoning(result: NormalizeRevision) -> str:
    steps = (
        ("Faults", result.faults),
        ("Words", result.words),
    )
    return "\n\n".join(f"{title}\n{body.strip()}" for title, body in steps)


def _revise(text: str, normalized: str, lang: str, model: str, assessment: str, score: int) -> dict[str, Any]:
    language = languages.ancient(lang)
    result = llm.ask(
        NormalizeRevision,
        improve_system_prompt(language.code),
        improve_user_prompt(text, normalized, language, assessment, score),
    )
    corrected = _clean(result.text)
    if not corrected:
        raise TTSError("The model returned an empty correction.")
    log.info("%s normalization revised: %s (%s)", language.code, corrected, model)
    return {"text": corrected, "reasoning": _revision_reasoning(result)}


def _clean(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        inner = text[1:-1].strip()
        if inner:
            text = inner
    return " ".join(text.split())
