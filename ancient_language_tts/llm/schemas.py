"""LLM-typed shapes.

Every call is guided chain-of-thought. Reasoning fields are declared
first, the answer last. Constrained decoding emits keys in declaration
order, so each step is written before the next field opens. A reasoning
field's description says what to cover, in order, and that the step uses
the one before it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class IpaTranscription(BaseModel):
    values: str = Field(
        description=(
            "Directed reasoning before any syllable or stress is written. "
            "Cover, in order: each word's consonants and vowels as the rules "
            "assign them; where a letter has two readings, the rule that "
            "picks one and the choice the examples make for that letter. "
            "No syllable dots and no stress marks in this field."
        )
    )
    syllables: str = Field(
        description=(
            "Directed reasoning from the consonants and vowels of the "
            "previous step, before any stress mark is placed. Cover, in "
            "order: how those values split into syllables by the language's "
            "syllable rules, the way the examples split them. Keep the "
            "lengths and qualities already chosen. No stress marks in this "
            "field."
        )
    )
    stress: str = Field(
        description=(
            "Directed reasoning from the syllables of the previous step, "
            "before the IPA line is written. Cover, in order: for each word, "
            "the syllable that takes ˈ and the fact about those syllables "
            "that puts it there, by the language's stress or accent rule. "
            "Do not write the passage as one IPA line."
        )
    )
    ipa: str = Field(
        description=(
            "The IPA line, written after that reasoning, from the stressed "
            "syllables of the previous step. Spaces between words. A dot "
            "between syllables. ˈ immediately before the primary-stress "
            "syllable, ˌ before a secondary stress. No slash brackets, no "
            "asterisks, no translation. A comma for a short pause, an "
            "exclamation mark, a question mark, and a period for a long "
            "pause at the end of a sentence. A semicolon or a colon in the "
            "passage is a period. No other punctuation."
        )
    )


class IpaScore(BaseModel):
    values: str = Field(
        description=(
            "Directed reasoning before any later criterion and before any "
            "score. Cover, in order: each word's consonants and vowels in "
            "this transcription; where a letter has two readings, whether "
            "the transcription takes the reading the rule picks and the "
            "choice the examples make; which segments the rules forbid. No "
            "score in this field."
        )
    )
    syllables: str = Field(
        description=(
            "Directed reasoning from the consonants and vowels of the "
            "previous step, before any later criterion and before any "
            "score. Cover, in order: where this transcription splits those "
            "values into syllables, and whether that split is the one the "
            "syllable rules and the examples require. No score in this field."
        )
    )
    stress: str = Field(
        description=(
            "Directed reasoning from the syllables of the previous step, "
            "before the line is judged and before any score. Cover, in "
            "order: for each word, the syllable this transcription marks "
            "with ˈ and the fact about those syllables that should put it "
            "there, by the language's stress or accent rule, and ˌ where "
            "the rules write one. No score in this field."
        )
    )
    line: str = Field(
        description=(
            "Directed reasoning from the stress of the previous step, "
            "before any score. Cover, in order: spaces, syllable dots, "
            "stress marks, lengths, and pause marks against the way the "
            "output rules and the examples write a line; whether the words "
            "match the text; anything present that is not the transcription. "
            "No score in this field."
        )
    )
    values_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How far the consonants and vowels follow the rules and the "
            "examples, 0-100, scored after the reasoning above. 100 means "
            "every segment is the one the rules assign. Below 30 means a "
            "segment the rules forbid."
        ),
    )
    syllables_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How far the syllable breaks follow the syllable rules and the "
            "examples, 0-100, scored after the values score. 100 means every "
            "break is the one the rules require. Below 30 means a break the "
            "rules forbid."
        ),
    )
    stress_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How far ˈ falls where the stress or accent rule puts it, "
            "0-100, scored after the syllable score. 100 means every word "
            "is marked on the syllable the rule selects. Below 30 means "
            "the stress is on the wrong syllable."
        ),
    )
    line_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How far the line is written the way the output rules and the "
            "examples write one, 0-100, scored after the stress score. 100 "
            "means the writing matches. Below 30 means a missing word, an "
            "added word, or something that is not a transcription."
        ),
    )
    verdict: str = Field(
        description=(
            "One sentence, written after the four scores, on whether this "
            "transcription should be accepted. No number in this field."
        )
    )


class IpaRevision(BaseModel):
    faults: str = Field(
        description=(
            "Directed reasoning before any corrected value is chosen. "
            "Cover, in order: each mistake the assessment names; whether "
            "the phonetic rules agree that it is a mistake; which parts of "
            "the transcription the assessment leaves standing. No corrected "
            "IPA in this field."
        )
    )
    values: str = Field(
        description=(
            "Directed reasoning from the faults of the previous step, "
            "before any syllable or stress is written. Cover, in order: "
            "each word's consonants and vowels as the rules assign them, "
            "with each confirmed fault corrected and each sound the "
            "assessment leaves standing kept; where a letter has two "
            "readings, the rule that picks one and the choice the examples "
            "make for that letter. No syllable dots and no stress marks in "
            "this field."
        )
    )
    syllables: str = Field(
        description=(
            "Directed reasoning from the consonants and vowels of the "
            "previous step, before any stress mark is placed. Cover, in "
            "order: how those values split into syllables by the language's "
            "syllable rules, the way the examples split them. Keep the "
            "lengths and qualities already chosen. No stress marks in this "
            "field."
        )
    )
    stress: str = Field(
        description=(
            "Directed reasoning from the syllables of the previous step, "
            "before the IPA line is written. Cover, in order: for each word, "
            "the syllable that takes ˈ and the fact about those syllables "
            "that puts it there, by the language's stress or accent rule. "
            "Do not write the passage as one IPA line."
        )
    )
    ipa: str = Field(
        description=(
            "The corrected IPA line, written after that reasoning, from the "
            "stressed syllables of the previous step. Spaces between words. "
            "A dot between syllables. ˈ immediately before the primary-stress "
            "syllable, ˌ before a secondary stress. No slash brackets, no "
            "asterisks, no translation. A comma for a short pause, an "
            "exclamation mark, a question mark, and a period for a long "
            "pause at the end of a sentence. A semicolon or a colon in the "
            "passage is a period. No other punctuation."
        )
    )


class RespelledText(BaseModel):
    rules: str = Field(
        description=(
            "Directed reasoning before any word is spelled out. Apply the "
            "pair rules to this IPA as a whole: "
            "which spelling each sound takes, where stress is marked, and "
            "which letters the rules allow. No line in this field."
        )
    )
    words: str = Field(
        description=(
            "Directed reasoning from the rules of the previous step, before "
            "the line is written. Name the words those rules are hardest to "
            "apply to, and for each one the spelling the rules require. "
            "No line in this field."
        )
    )
    text: str = Field(
        description=(
            "The line, written after that reasoning, in the stated shape. "
            "Ordinary text in the target spelling: each word is one "
            "unbroken word, a space separates words, stress is an accent on "
            "the stressed vowel, and a word begins with a capital exactly "
            "where the original text capitalizes it. No hyphen inside a "
            "word. No capital letters used to mark a stressed syllable. No "
            "IPA, no notes, no markdown."
        )
    )


class RespellScore(BaseModel):
    phonetics: str = Field(
        description=(
            "Directed reasoning before any later criterion and before any "
            "score. Cover, in order: for each sound, the sound a modern "
            "voice would make from this spelling, read by the spelling "
            "rules, and the sound the IPA has, including the substitute "
            "the pair rules name when the target language has no letter "
            "for that sound. No score in this field."
        )
    )
    stress: str = Field(
        description=(
            "Directed reasoning from the sounds of the previous step, "
            "before any later criterion and before any score. Cover, in "
            "order: for each word, the syllable this line marks as "
            "stressed and the syllable the IPA stress mark selects. "
            "No score in this field."
        )
    )
    format: str = Field(
        description=(
            "Directed reasoning from the stress of the previous step, "
            "before any score. Cover, in order: each word unbroken, spaces "
            "between words, an accent on the stressed vowel, a capital "
            "exactly where the original text has one, and pause marks; "
            "whether the words match the IPA; anything present that "
            "is not the line. No score in this field."
        )
    )
    phonetics_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How close the sounds a modern voice would make from this "
            "line are to the IPA, 0-100, scored after the reasoning above. "
            "100 means every sound matches, including a substitute the "
            "pair rules name. Below 30 means the voice would make a sound "
            "the IPA does not have, or would miss a sound the IPA has."
        ),
    )
    stress_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How far stress falls on the syllable the IPA mark selects, "
            "0-100, scored after the phonetics score. 100 means every "
            "word is marked on the right syllable. Below 30 means the "
            "stress is on the wrong syllable."
        ),
    )
    format_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How closely the line follows the stated shape, 0-100, scored "
            "after the stress score. 100 means the writing matches. Below "
            "30 means a hyphen inside a word, a capital used to mark "
            "stress, capitalization that differs from the original text, "
            "a missing word, an added word, leftover IPA, or "
            "something that is not the line."
        ),
    )
    verdict: str = Field(
        description=(
            "One sentence, written after the three scores, on whether this "
            "line should be accepted. No number in this field."
        )
    )


class RespellRevision(BaseModel):
    phonetics: str = Field(
        description=(
            "Directed reasoning before any corrected stress is chosen. "
            "Cover, in order: each phonetic mistake the assessment names; "
            "whether the pair rules confirm that it is a mistake; "
            "for each sound, the spelling that makes the "
            "voice produce the IPA, including the substitute the pair "
            "rules name when the target language has no letter for that "
            "sound; which sounds the assessment leaves standing. Where a "
            "vowel's length or quality depends on stress, use the syllable "
            "the IPA mark selects. No corrected line in this field."
        )
    )
    stress: str = Field(
        description=(
            "Directed reasoning from the spellings of the previous step, "
            "before the line's shape is settled. Cover, in order: for "
            "each word, the syllable the IPA stress mark selects and the "
            "accent the pair rules place on that vowel, with each "
            "confirmed fault corrected and each stress the assessment "
            "leaves standing kept. No line in this field."
        )
    )
    format: str = Field(
        description=(
            "Directed reasoning from the stress of the previous step, "
            "before the line is written. Cover, in order: each word "
            "unbroken, spaces between words, the accent on the stressed "
            "vowel, a capital exactly where the original text has one, "
            "and the pause marks the IPA uses, with each "
            "confirmed format fault corrected. No line in this field."
        )
    )
    text: str = Field(
        description=(
            "The corrected line, written after that reasoning, from the "
            "format of the previous step. Ordinary text in the target "
            "spelling: each word is one unbroken word, a space separates "
            "words, stress is an accent on the stressed vowel, and a word "
            "begins with a capital exactly where the original text "
            "capitalizes it. No hyphen inside a word. No capital letters used to mark a "
            "stressed syllable. No IPA, no notes, no markdown."
        )
    )


class NormalizedText(BaseModel):
    conventions: str = Field(
        description=(
            "Directed reasoning before any word is rewritten. Cover, in "
            "order: which conventions this passage follows (letters, "
            "transliteration, length marks, accent or tone marks, "
            "breathings, asterisks, older notations) and, for each one "
            "that differs from our standard, the form the examples give "
            "it. No line in this field."
        )
    )
    words: str = Field(
        description=(
            "Directed reasoning from the conventions of the previous step, "
            "before the line is written. Cover, in order: each word whose "
            "spelling changes, its form in our standard, and the marks it "
            "takes there (which vowels are long, which syllable or vowel "
            "carries the accent and which accent), with the grammatical or "
            "dictionary fact that settles each mark. Name the words that "
            "already follow the standard and stay as they are. No line in "
            "this field."
        )
    )
    text: str = Field(
        description=(
            "The normalized passage, written after that reasoning, from the "
            "words of the previous step. The same words in the same order, "
            "spelled and marked the way our standard writes them. Keep the "
            "capitals and the punctuation of the passage. No translation, "
            "no IPA, no notes, no markdown."
        )
    )


class NormalizeScore(BaseModel):
    spelling: str = Field(
        description=(
            "Directed reasoning before any later criterion and before any "
            "score. Cover, in order: for each word, whether its letters and "
            "notation are the ones our standard writes, as the examples "
            "show it; each variant letter or older "
            "notation still left in the line. No score in this field."
        )
    )
    marks: str = Field(
        description=(
            "Directed reasoning from the spelling of the previous step, "
            "before any later criterion and before any score. Cover, in "
            "order: for each word, the length marks, accent or tone marks, "
            "breathings, and other diacritics this line writes, and the "
            "ones the word takes in our standard; each mark missing, "
            "wrong, or on the wrong vowel. No score in this field."
        )
    )
    fidelity: str = Field(
        description=(
            "Directed reasoning from the marks of the previous step, "
            "before any score. Cover, in order: whether the line has the "
            "same words as the passage in the same order; any word "
            "translated, modernized, replaced by a daughter-language form, "
            "added, or dropped; whether capitals and punctuation are kept; "
            "anything present that is not the passage. No score in this "
            "field."
        )
    )
    spelling_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How far the letters and notation follow our standard, 0-100, "
            "scored after the reasoning above. 100 means every word is "
            "spelled the way the standard writes it. Below 30 means the "
            "line still follows another convention."
        ),
    )
    marks_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How far the diacritics are the ones our standard gives each "
            "word, 0-100, scored after the spelling score. 100 means every "
            "length, accent, and other mark is present and correct. Below "
            "30 means marks are missing or wrong on most words."
        ),
    )
    fidelity_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How faithfully the line keeps the passage, 0-100, scored after "
            "the marks score. 100 means the same words in the same order, "
            "with their capitals and punctuation. Below 30 means a word "
            "translated, modernized, added, or dropped, or something that "
            "is not the passage."
        ),
    )
    verdict: str = Field(
        description=(
            "One sentence, written after the three scores, on whether this "
            "line should be accepted. No number in this field."
        )
    )


class NormalizeRevision(BaseModel):
    faults: str = Field(
        description=(
            "Directed reasoning before any word is rewritten. Cover, in "
            "order: each mistake the assessment names; whether the examples, "
            "the grammar, or the passage confirm that it is a mistake; which "
            "words the assessment leaves standing. No line in this field."
        )
    )
    words: str = Field(
        description=(
            "Directed reasoning from the faults of the previous step, "
            "before the line is written. Cover, in order: each word whose "
            "spelling or marks change, its form in our standard, and the "
            "fact that settles each mark, with each confirmed fault "
            "corrected and each word the assessment leaves standing kept. "
            "No line in this field."
        )
    )
    text: str = Field(
        description=(
            "The corrected passage, written after that reasoning, from the "
            "words of the previous step. The same words in the same order, "
            "spelled and marked the way our standard writes them. Keep the "
            "capitals and the punctuation of the passage. No translation, "
            "no IPA, no notes, no markdown."
        )
    )


class ExampleGloss(BaseModel):
    number: int = Field(description="The number of the line, exactly as given.")
    text: str = Field(
        description=(
            "That line in the modern language, as a fluent native speaker "
            "would say it today. No notes, no quotation marks."
        )
    )


class ExampleGlosses(BaseModel):
    glosses: list[ExampleGloss] = Field(
        description="One entry for every numbered line, in the order given."
    )


class TranslatedText(BaseModel):
    sense: str = Field(
        description=(
            "Directed reasoning before any ancient word is chosen. Cover, in "
            "order: what the passage says, thought by thought; its tone, "
            "register, and intent; each modern idiom, concept, object, or "
            "turn of phrase that the ancient language has no direct "
            "equivalent for. No ancient text in this field."
        )
    )
    idiom: str = Field(
        description=(
            "Directed reasoning from the sense of the previous step, before "
            "any word form is settled. Cover, in order: how a native author "
            "of that time would put each thought; the native idiom, period "
            "equivalent, or circumlocution for each item the previous step "
            "named; the sentence structure, word order, connectives, and "
            "particles the language prefers here, as the examples use them; "
            "where the modern structure is dropped. No full line in this field."
        )
    )
    words: str = Field(
        description=(
            "Directed reasoning from the idiom of the previous step, before "
            "the line is written. Cover, in order: each word of the line, "
            "its lemma, and the exact form the grammar requires (case, "
            "number, gender, person, tense, mood, agreement); the spelling "
            "and marks our standard gives it, as the examples write them; "
            "for a reconstructed language, the root and derivation behind "
            "any word the examples do not attest. No full line in this field."
        )
    )
    text: str = Field(
        description=(
            "The text in the ancient language, written after that "
            "reasoning, from the words of the previous step, in the stated "
            "shape. Nothing else: no translation, no notes, no "
            "alternatives, no markdown."
        )
    )


class TranslationScore(BaseModel):
    authenticity: str = Field(
        description=(
            "Directed reasoning before any later criterion and before any "
            "score. Cover, in order: whether a native author of that time "
            "would have written this; each phrase calqued from the modern "
            "passage; each word that is anachronistic, invented, or "
            "unattested where a native word exists; whether the word "
            "order, sentence structure, connectives, and style are the "
            "language's own, as the examples show them. No score in this field."
        )
    )
    grammar: str = Field(
        description=(
            "Directed reasoning from the authenticity of the previous step, "
            "before any later criterion and before any score. Cover, in "
            "order: for each word, whether its form is the one the grammar "
            "requires (case, number, gender, person, tense, mood, "
            "agreement, government); whether it is spelled and marked the "
            "way our standard writes it, as the examples show. No score in "
            "this field."
        )
    )
    meaning: str = Field(
        description=(
            "Directed reasoning from the grammar of the previous step, "
            "before any later criterion and before any score. Cover, in "
            "order: each thought of the passage and whether the line "
            "conveys it, with its tone and intent; each thought lost, "
            "reversed, or added. A restructured sentence, a native idiom, "
            "or a period equivalent in place of a modern item is not a "
            "fault. No score in this field."
        )
    )
    format: str = Field(
        description=(
            "Directed reasoning from the meaning of the previous step, "
            "before any score. Cover, in order: whether the line is only "
            "text in the ancient language; any gloss, note, alternative, "
            "bracket, quotation mark, markdown, or modern word left "
            "untranslated; whether capitals and punctuation follow the "
            "examples. No score in this field."
        )
    )
    authenticity_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How far the line reads as native text of that time, 0-100, "
            "scored after the reasoning above. 100 means a native author "
            "could have written it. Below 30 means a sentence only a modern "
            "speaker would build, or an invented or anachronistic word "
            "where a native one exists."
        ),
    )
    grammar_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How far every form is grammatical and spelled in our standard, "
            "0-100, scored after the authenticity score. 100 means every "
            "form and mark is right. Below 30 means ungrammatical forms or "
            "another spelling convention."
        ),
    )
    meaning_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How far the line conveys the passage's thoughts, tone, and "
            "intent, 0-100, scored after the grammar score. 100 means "
            "nothing is lost or changed in sense. Below 30 means a central "
            "thought is lost or reversed."
        ),
    )
    format_score: int = Field(
        ge=0,
        le=100,
        description=(
            "How far the line is only the ancient text, written the way the "
            "examples write a line, 0-100, scored after the meaning score. "
            "100 means the writing matches. Below 30 means a gloss, a note, "
            "an alternative, or something that is not the line."
        ),
    )
    verdict: str = Field(
        description=(
            "One sentence, written after the four scores, on whether this "
            "line should be accepted. No number in this field."
        )
    )


class TranslationRevision(BaseModel):
    faults: str = Field(
        description=(
            "Directed reasoning before any word is rewritten. Cover, in "
            "order: each mistake the assessment names; whether the "
            "grammar, the examples, or the passage confirm that it is a "
            "mistake; which parts of the line the assessment leaves "
            "standing. No line in this field."
        )
    )
    idiom: str = Field(
        description=(
            "Directed reasoning from the faults of the previous step, "
            "before any word form is settled. Cover, in order: for each "
            "confirmed fault of idiom, structure, or vocabulary, how a "
            "native author of that time would put that thought instead; "
            "the parts of the line that stay as they are. No full line in "
            "this field."
        )
    )
    words: str = Field(
        description=(
            "Directed reasoning from the idiom of the previous step, before "
            "the line is written. Cover, in order: each word that changes, "
            "its lemma, the exact form the grammar requires, and the "
            "spelling and marks our standard gives it, with each confirmed "
            "fault corrected and each word the assessment leaves standing "
            "kept. No full line in this field."
        )
    )
    text: str = Field(
        description=(
            "The corrected text in the ancient language, written after "
            "that reasoning, from the words of the previous step, in the "
            "stated shape. Nothing else: no translation, no notes, no "
            "alternatives, no markdown."
        )
    )
