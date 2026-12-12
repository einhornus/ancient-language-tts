# Ancient Language TTS

Text-to-speech for ancient languages. You give it a passage in one of the languages below. It gives back audio of a modern voice reading that passage.

It's BYOK. An [OpenRouter](https://openrouter.ai) key pays for the LLM calls, made through [Pydantic AI](https://ai.pydantic.dev). An [ElevenLabs](https://elevenlabs.io) key pays for the speech.

```python
import ancient_language_tts as alt

reading = alt.say("Arma virumque cano, Troiae qui primus ab oris.", "lat-ecc", tier="low")
print(reading.ipa)              # ˈar.ma viˈrum.kʷɛ ˈka.nɔ, ...
print(reading.respelling)       # Àrma virùmque càno, ...
reading.save("out/arma.mp3")    # an Italian voice reads it; in a notebook, `reading` plays

best = alt.say("Arma virumque cano", "lat-ecc", attempts_count=3)   # three takes, the closest one kept
print(best.report.mismatch)     # how far the voice is from the IPA, as a phoneme recognizer hears it; 0 is perfect
```

Keys come from `OPENROUTER_API_KEY` and `ELEVENLABS_API_KEY` (environment or `.env`), or pass `openrouter_api_key=` / `elevenlabs_api_key=` to any call, or set them once with `alt.configure(...)`.

Three words name the languages everywhere: the **language** is the ancient language of the passage (`"lat-ecc"`, or a name such as `"Church Latin"`), the **voice language** is the modern language the voice reads in (`"it"`), and the **voice** is an ElevenLabs voice id. Each language has a default voice language, so `say` and `respell` need only the language.

## Install

Python 3.11+.

In another project, install it like any other package:

```bash
pip install ancient-language-tts                                # from PyPI
pip install git+https://github.com/einhornus/ancient-language-tts
pip install G:/path/to/ancient-language-tts                     # from a local checkout
```

To work on it, install it in editable mode, so your edits take effect without reinstalling:

```bash
git clone https://github.com/einhornus/ancient-language-tts
cd ancient-language-tts
pip install -e '.[check]'
pytest tests/test_lat_ecc.py      # one language end to end (paid: OpenRouter + ElevenLabs)
```

There is one test per ancient language, `tests/test_<code>.py`, on the shared backbone `tests/harness.py`. Each transcribes and respells the first `SENTENCES` lines of `data/<code>/texts.json` with the LLM, speaks each respelling with the first `VOICES_PER_GENDER` male and female voices of `voices/<target>.json`, hears every take back with the local phoneme recognizer, and reports the mismatch (the recognizer's frames aligned to the expected phonemes, penalty per unit of expected weight; see `hearing/mismatch.py`) overall, by voice, by sentence, and by mistake. The constants sit at the top of each file; the full report goes to `out/tests/<code>.<target>.json`. A language without `texts.json` is skipped.

You can also run it without installing the script, from this folder: `python -m ancient_language_tts`.

## The pipeline

`say` runs the whole pipeline: IPA, respelling, then speech. Each step is also its own function, and `method` picks how it runs:

| Step | Function | `method="llm"` | `method="rules"` |
|---|---|---|---|
| modern text → ancient text (optional) | `translate(text, language, written_in=None)` | the tier transcreates it into the ancient language, in our spelling standard | — |
| ancient text in any convention → our standard (optional) | `normalize(text, language)` | the tier restores the spelling and marks of our examples (macrons, accents, letters) | — |
| ancient text → IPA | `to_ipa(text, language)` | the tier transcribes (step 1 below) | the language's rule engine; does not depend on a voice language |
| ancient text → modern spelling | `respell(text, language, voice_language)` | `to_ipa` then `respell_ipa`, piece by piece | direct spelling rules, no IPA step |
| IPA → modern spelling | `respell_ipa(ipa, language, voice_language)` | the tier respells (step 2 below) | the rule engine's IPA table |
| modern spelling → audio | `speak(text, voice_language, voice=None)` | ElevenLabs (step 3 below) | — |
| audio → phonetic report (optional) | `check(ipa, audio)` | a local phoneme recognizer hears the audio and compares it with the IPA | — |
| ancient text → audio | `say(text, language, voice_language)` | `to_ipa`, `respell_ipa`, `speak` (`attempts_count` times, then `check` each take) | rule IPA, direct respelling, `speak` |

The LLM pipeline is the same for every language: text → IPA → respelling. Every ancient language also has a rule engine (`ancient_language_tts.rule_based`) with the three rule-based conversions. Each engine implements that language's `data/<code>/phonology.txt` (text → IPA, with syllables and stress) and its `respelling/<target>.txt` files, and is checked against the bundled examples. Each language's rules live in a package `rule_based/<code>_rules/` (Ecclesiastical Latin: `rule_based/lat_ecc_it/`).

## How the LLM steps work

The LLM calls use guided chain-of-thought, described in the next section. The caller receives the answer. The reasoning stays inside the call.

A passage longer than 1000 characters is split before those calls. The limit is `max_chars` (`ANCIENT_TTS_MAX_CHARS`). A sentence ends at `. `, `? `, or `! `. The cut is the sentence boundary closest to the middle, and both sides are split the same way until each piece fits. One sentence is left whole. Each piece is transcribed and then respelled on its own. The pieces are joined, and the voice reads that one line.

1. **IPA.** At the default `effort="ultra"` (see [Settings](#settings-arguments-or-env) for the other levels), every model in the tier transcribes the passage on its own. The system prompt is the phonetic rules of that language (`ancient_language_tts/data/<code>/phonology.txt`) plus worked examples of the same transformation (`ancient_language_tts/data/<code>/examples.txt`): Ecclesiastical Latin with soft *c* before *e* and *i*, first-century Koine with ει as /i/ and υ still /y/, Chaucer's vowels before the Great Vowel Shift, and so on. The model is told to learn the decisions those examples make and apply them. That same model scores its line, then rewrites it from the assessment. It scores the rewrite next. The rewrite stands only when that score is higher than the score of the first line; otherwise the first line stands. Each standing line is scored by every model still in the tier. The score of a line is the arithmetic mean of those scores. `to_ipa` returns the line with the highest mean. On a tie, the earlier model in the tier wins. A call is tried three times. If the first transcription still fails, the model is dropped. If the assessment or the rewrite still fails, the first line stands. If a score of a standing line still fails, that model's scores are left out of the mean.
2. **Respelling.** A second LLM turns that IPA into spelling a modern voice will actually say. The system prompt depends on both languages: how the modern spelling is read (`data/<voice_language>/phonology.txt`), which of those spellings stands in for each sound of the source (`data/<language>/respelling/<voice_language>.txt`), and worked examples of that mapping (`data/<language>/respelling/<voice_language>.examples.txt`). English has no letter for a Greek upsilon, and Lithuanian none for a PIE glottal laryngeal; the pair file names the substitute.
3. **Speech.** ElevenLabs speaks the respelling with a voice of the modern language. Text normalization is off, so the service does not rewrite the spelling into ordinary words. `language_code` is sent when the model accepts it. Stability defaults to 1, so the reading stays on one baseline.

## Guided chain of thought

Every LLM call reasons in the reply, then the program reads the answer out of that reply. Provider thinking tokens are not used. The reasoning is a field the call asks for.

The passage goes in the user message. The system prompt is the stable role, the rules, and the agenda. The IPA prompt closes by naming the order:

First, reason carefully about these things, in this order. Then write the result.

The output schema lists one reasoning field per item of that agenda, then the answer last. Each reasoning field is directed: its description says what to cover, in that order, and that the step uses the one before it. Constrained decoding emits the keys in declaration order, so each step is written before the next field is available. The caller reads that last field. `respell` returns the spelling string. The model writes it in the `text` field.

The IPA prompt includes worked examples and tells the model to learn the decisions they make: which reading a letter takes, which length is restored, where a syllable breaks, where the stress falls, and how the line is written. The stage of the language is already stated in the phonology file, so the call does not reason about it again.

The IPA call reasons in this order, then writes the line:

1. **Values.** Each word's consonants and vowels. A letter with two readings is settled by the rule that picks one, and by the choice the examples make for that letter.
2. **Syllables.** Those values, split by the language's syllable rules, the way the examples split them.
3. **Stress.** The syllable that takes ˈ, and the fact about those syllables that puts it there.
4. **IPA.** The line written from those stressed syllables. This is that model's transcription. The model then scores the line and rewrites it. The rewrite stands only when the same model scores it higher than the first line. `to_ipa` returns the standing line with the highest mean score across the tier.

The respelling call reasons in this order, then writes the spelling:

1. **Rules.** Which spelling each sound takes, where stress is marked, and which letters the rules allow. Where the target language has no letter for a sound, this step uses the substitute the pair rules name.
2. **Hard words.** The words those rules are hardest to apply to, and the spelling the rules require for each one.
3. **Text.** The line written from that work, in ordinary spelling: each word unbroken, spaces between words, an accent on the stressed vowel, lowercase letters, and a capital only at the start of a sentence.

## Languages

| code | language | stage |
|---|---|---|
| `lat-ecc` | Ecclesiastical Latin | Italian school, Roman pronunciation. No ISO 639 code; this one is the project's. |
| `grc` | Koine Greek | Roman-era Koine, 1st century AD. ISO 639-3. |
| `eme` | Early Modern English | c. 1600 AD. No ISO 639 code; this one is the project's. |
| `enm` | Middle English | London, c. 1400 AD. ISO 639-3. |
| `ang` | Old English | Late West Saxon, c. 900 AD. ISO 639-3. |
| `gem-pro` | Proto-Germanic | c. 200 AD. Wiktionary's code. |
| `ine-pro` | Proto-Indo-European | c. 3000 BC. Wiktionary's code. |
| `sla-pro` | Proto-Slavic | Middle Common Slavic, c. 750–800 AD. Wiktionary's code. |

The English name works too: `"Ecclesiastical Latin"` and `"Church Latin"` are `lat-ecc`. `"Old English"` and `"Proto-Indo-European"` work the same way. `alt.language("Church Latin")` returns the language's details (`code`, `name`, `era`, `default_voice_language`, `voice_languages`, `rule_voice_languages`); `alt.LANGUAGES` lists them all.

Each language reads in a default voice language: Ecclesiastical Latin in Italian (`it`), Koine Greek in Modern Greek (`el`), Early Modern English in English (`en`), Middle English, Old English and Proto-Germanic in Dutch (`nl`), Proto-Indo-European and Proto-Slavic in Ukrainian (`uk`).

`en`, `it`, `nl`, `is`, `el`, `lt`, and `uk` are the bundled voice languages (`alt.VOICE_LANGUAGES`, `alt.voice_language("Italian")`). English uses the premade voice George (`JBFqnCBsd6RMkjVDRZzb`). Italian uses Giovanni (`zcAOhNBS3c14rBihAFp1`). Dutch has no premade voice, so it uses George with `language_code` `nl`; pin a Dutch voice from the voice library for a native accent. Icelandic does the same with `language_code` `is`, Modern Greek with `el`, Lithuanian with `lt`, and Ukrainian with `uk`. ElevenLabs may route an id to a newer voice on their side. `ELEVENLABS_VOICE_ID`, or `voice=` on a call, pins another one. The joined respelling still has to fit one ElevenLabs request.

Each ancient language also has its own voice list, `voices/<code>.json`, shipped with the package: voice-library voices chosen for it, in order of preference. `python scripts/build_voice_lists.py` drafts a list from the latest test report in `out/tests/` (`tests/test_<code>.py`): the 10 voices with the lowest mismatch, a voice's mean over the sentences every voice was heard on; voices cloned in our own account (library popularity 100) are left out, since other accounts cannot use them. The lists are then filtered and reordered by ear; the script skips a language that already has a list, and `--overwrite` redrafts it, discarding that curation. Each entry carries the test's metrics (mismatch, pooled and median mismatch, library popularity, ...) for information; they do not affect the order. `alt.voices("lat-ecc")` returns the list in the file's order. `say` reads with the first listed voice of the voice language it uses, unless `voice=` or `ELEVENLABS_VOICE_ID` names another; a pair with no listed voice uses the bundled one above.

Bundled pair files: Ecclesiastical Latin (`lat-ecc`) ships with Italian. Koine Greek (`grc`) ships with Modern Greek. Early Modern English (`eme`) ships with English. Middle English (`enm`) ships with English and Dutch. Old English (`ang`) and Proto-Germanic (`gem-pro`) ship with Icelandic and Dutch. Proto-Indo-European (`ine-pro`) ships with Lithuanian, and with Ukrainian for the LLM pipeline only. Proto-Slavic (`sla-pro`) ships with Ukrainian. `ancient-language-tts languages` lists them. `respell(text, "lat-ecc", "en")` has no pair file yet, and raises `UnsupportedPairError`.

## Settings: arguments or `.env`

Each setting can be passed as a keyword to any step function. A setting you leave out comes from the enclosing `alt.using(...)` block, then from `alt.configure(...)`, then from the environment, then from the nearest `.env` file in the current folder or above it, then the built-in default. Copy [`.env.example`](.env.example).

```python
alt.to_ipa(
    text,
    "grc",
    tier="medium",
    tier_models={"medium": ["anthropic/claude-sonnet-4.5", "openai/gpt-5.6-sol"]},
)

alt.configure(tier="low", effort="basic")     # defaults for the whole process
with alt.using(cache=False):                  # only inside this block
    alt.say(text, "grc")
alt.current_settings()                        # what a call would use now

latin = alt.Pipeline("lat-ecc", "it", tier="low", voice="zcAOhNBS3c14rBihAFp1")
latin.say(text, output="out/a.mp3")           # the same keywords, set once
latin.replace(method="rules").respell(text)
```

`tier="medium"` is the medium list. `ancient_language_tts.TIER_MODELS` holds the built-in lists.

`effort` decides how the IPA step and the respelling step use that list. "First model" is the first model of the tier.

| `effort` | who writes a line | improve (self-score, rewrite, rescore) | who scores the standing lines |
|---|---|---|---|
| `"ultra"` (default) | every model of the tier | yes | every model, cross-scored |
| `"high"` | every model of the tier | yes | the first model |
| `"medium"` | every model of the tier | no | the first model |
| `"low"` | the first model | yes | nobody: one line stands |
| `"basic"` | the first model | no | nobody: one line stands |

At `"low"` and `"basic"`, if the first model still fails after three attempts, the next model of the tier writes instead. At `"high"` and `"medium"`, if the first model cannot score every line, the next model scores. `tier` and `effort` are ignored when `method="rules"`.

## Reruns are cheap

LLM answers are cached under `.cache/ancient-language-tts/llm/`, and the audio under `.cache/ancient-language-tts/audio/`. The cache key includes the prompts, so an edit to a rules file or an examples file is a new call. The same passage, the same rules, and the same voice are not paid for twice.

## CLI

`-l/--language` is the ancient language and `-m/--voice-language` the voice language (default: the language's own), on every subcommand.

```bash
ancient-language-tts say "Arma virumque cano" -l lat-ecc -o out/arma.mp3    # IPA, respelling, audio
ancient-language-tts say "Arma virumque cano" -l lat-ecc -o out/arma.mp3 --rules --json
ancient-language-tts say "Arma virumque cano" -l lat-ecc -o out/arma.mp3 --attempts 3  # keep the best of 3 takes
ancient-language-tts translate "I sing of war and of a man" -l lat-ecc --from en
ancient-language-tts normalize "Arma uirumque cano" -l lat-ecc               # → Arma virumque canō
ancient-language-tts ipa "φίλος" -l grc                                       # LLM (default)
ancient-language-tts ipa "φίλος" -l grc --rules
ancient-language-tts ipa "φίλος" -l grc --format tokens                       # the token list as JSON
ancient-language-tts ipa "φίλος" -l grc --tier low --effort basic             # one LLM call
ancient-language-tts respell "Caesar" -l lat-ecc -m it --rules
ancient-language-tts ipa text.txt -l grc --format chunks > chunks.json        # {text, ipa} per piece
ancient-language-tts respell-ipa chunks.json -l grc -m el                     # each piece with its own text
ancient-language-tts respell-ipa "ˈpʰi.los" -l grc -m el --text "φίλος"
ancient-language-tts speak "Cèssar" -m it -o out/caesar.mp3
ancient-language-tts check "ˈtʃɛ.sar" out/caesar.mp3 -l lat-ecc               # phonetic report of a recording
ancient-language-tts languages              # codes, default voice languages, LLM pair files, rule engines
ancient-language-tts prompt -l lat-ecc              # the IPA system prompt
ancient-language-tts prompt respell -l lat-ecc -m it   # the respelling system prompt
ancient-language-tts prompt normalize -l lat-ecc       # the normalization system prompt
```

| subcommand | argument | its own options | shared options | prints |
|---|---|---|---|---|
| `say` | text | `-l` (required), `-m`, `--rules`, `-o/--out FILE` (required), `--attempts N`, `--json` | LLM, speech, cache | IPA line and respelling, and with `--attempts` the heard line and each take's mismatch; with `--json`, `{text, language, voice_language, method, ipa, respelling, path, bytes}`, plus `report` and `takes` with `--attempts` |
| `translate` | text in a modern language | `-l`, `--from LANGUAGE` (the passage's language; default: the model identifies it) | LLM, cache | the ancient line |
| `normalize` | ancient text | `-l` | LLM, cache | the normalized line |
| `ipa` | ancient text | `-l`, `--rules`, `--format line\|tokens\|chunks` | LLM, cache | the IPA line, the token list as JSON, or `[{text, ipa}, ...]` as JSON |
| `respell` | ancient text | `-l`, `-m`, `--rules` | LLM, cache | the respelling |
| `respell-ipa` | an IPA line, or the JSON of `ipa --format chunks` | `-l`, `-m`, `--rules`, `--text TEXT` (the original passage, for word boundaries) | LLM, cache | the respelling |
| `speak` | modern spelling | `-m` (required), `-o/--out FILE` (required) | speech, cache | JSON: `{path, bytes, voice_language}` |
| `check` | an IPA line (or the JSON of `ipa --format chunks`), then an audio file | `-l`, `--json` | — | the phonetic report: mismatch, expected and heard lines, the mistakes; with `--json`, `PhoneticReport.as_dict()` |
| `languages` | — | `--json` | — | the ancient languages with their default voice language, pair files and rule engines, then the voice languages; with `--json`, `{languages, voice_languages}` |
| `prompt` | `ipa` (default), `respell` or `normalize` | `-l`, `-m` | — | that step's system prompt |

The shared groups:

- **LLM:** `--tier high|medium|low`, `--effort ultra|high|medium|low|basic`, `--models ID,ID,...` (replaces the tier list), `--openrouter-key KEY`, `--max-chars N`.
- **speech:** `--voice ID` (ElevenLabs voice id), `--seed N` (0 to 4294967295, a best-effort repeatable take), `--elevenlabs-key KEY`, `--elevenlabs-model MODEL`.
- **cache:** `--cache-dir DIR`, `--no-cache` (neither read nor write the caches).

`-v` prints each step and `-vv` every prompt and answer, before or after the subcommand. A text argument that points at a `.txt` or `.md` file is read as UTF-8, and `-` reads standard input. Any error (an unknown language, an unsupported pair, a bad argument, a failed LLM or ElevenLabs call) prints one line to standard error and exits with status 2.

## Python interface

Everything below is importable from `ancient_language_tts` (here `alt`). The submodules `alt.llm`, `alt.rule_based`, `alt.chunks`, `alt.ipa_tokens` are imported with the package. The phoneme recognizer behind `alt.check` is the submodule `hearing`; it needs `pip install 'ancient-language-tts[check]'` and is imported only when a check runs.

### Pipeline functions

```python
alt.say(text, language, voice_language=None, *, method="llm", voice=None, seed=None, output=None, attempts_count=None, tier=None, effort=None, **settings) -> Reading
alt.translate(text, language, *, written_in=None, tier=None, effort=None, **settings) -> str
alt.normalize(text, language, *, tier=None, effort=None, **settings) -> str
alt.to_ipa(text, language, *, method="llm", tier=None, effort=None, **settings) -> Transcription
alt.respell(text, language, voice_language=None, *, method="llm", tier=None, effort=None, **settings) -> str
alt.respell_ipa(ipa, language, voice_language=None, *, method="llm", tier=None, effort=None, **settings) -> str
alt.speak(text, voice_language, *, voice=None, seed=None, output=None, **settings) -> Audio
alt.check(ipa, audio, language=None, *, pause_ms=None) -> PhoneticReport
alt.prompt(step, language, voice_language=None) -> str
alt.voices(language, voice_language=None) -> list[Voice]
```

- `language` is an ancient-language code or name: `lat-ecc`, `grc`, `eme`, `enm`, `ang`, `gem-pro`, `ine-pro`, `sla-pro`. An unknown one raises `UnknownLanguageError`.
- `voice_language` is a modern-language code or name. Left out, it is the language's `default_voice_language`. A pair with no bundled rules raises `UnsupportedPairError`.
- `method` is `"llm"` or `"rules"` (`alt.METHODS`). `"rules"` makes no OpenRouter call. `translate` and `normalize` are LLM only.
- `tier` and `effort` left as None come from the settings (`ANCIENT_TTS_TIER`, `ANCIENT_TTS_EFFORT`, default `"high"` and `"ultra"`). `tier` is one of `alt.TIERS` (`"high"`, `"medium"`, `"low"`); `effort` one of `alt.EFFORTS` (`"ultra"`, `"high"`, `"medium"`, `"low"`, `"basic"`; see the table above). Both are ignored with `method="rules"`.
- `**settings` are any keys of [`Settings`](#settings). They apply to that call only. An unknown key raises `TypeError`.
- `say` runs the whole pipeline and returns a [`Reading`](#results). With `method="llm"` it makes the same calls as `to_ipa` then `respell_ipa`, which are the calls `respell` makes; with `method="rules"` the IPA is the rule engine's and the respelling is the direct one `respell` gives. The audio is written to `output` when set.
- `attempts_count` makes `say` choose among takes. With `attempts_count=n` it speaks the respelling `n` times with the seeds `seed`, `seed + 1`, ... (`seed` left out: 0, 1, ...), checks each take against the IPA (`check`), and keeps the take with the lowest mismatch (the earliest on a tie). The `Reading` then also has that take's `report` and every take in `takes`. The seeds make the takes repeatable, so a rerun hits the audio cache. Left as None (the default), `say` speaks once, checks nothing, and never loads the recognizer. It needs the `[check]` extra, and `say` raises `ImportError` before any paid call when it is missing.
- `translate` takes a passage in a modern language (`written_in` is a code such as `"en"` or a name such as `"German"`; left out, the model identifies it) and transcreates it: the line should read as native text of that time, not word for word. Its examples are `data/<code>/texts.json` and the sentences of `examples.txt`, each glossed once into the passage's language by the first model of the tier. `normalize` takes an ancient passage in another edition's convention and rewrites the same words into the spelling and marks of `data/<code>/texts.json`. Both return a line ready for `to_ipa`.
- `to_ipa` returns a [`Transcription`](#results), one chunk per piece the passage was cut into (see `max_chars`).
- `respell` turns ancient text into modern spelling: with `"llm"`, `to_ipa` then `respell_ipa` piece by piece; with `"rules"`, the engine's direct spelling rules.
- `respell_ipa` takes a `Transcription` (or any list of `{"text", "ipa"}` chunks) as it is, so each piece of IPA is respelled with the text it came from; the LLM uses the text for word boundaries only. It also takes a bare token list, or a written IPA line (read with `ipa_tokens.parse`, which may raise `IpaParseError`). Either is cut on sentence boundaries and respelled without text. `alt.chunks.from_ipa(tokens, text)` pairs a token list with its text where the sentences line up.
- `speak` sends modern spelling to ElevenLabs and returns [`Audio`](#results), written to `output` when set. `voice` is an ElevenLabs voice id; it defaults to the `voice` setting (`ELEVENLABS_VOICE_ID`), then the voice language's bundled voice. `speak` does not know the ancient language, so it never picks one of its listed voices; `say` and `Pipeline.speak` do. `seed` (0 to 4294967295) asks for a repeatable take; ElevenLabs gives it on a best-effort basis.
- `check` hears `audio` with a local phoneme recognizer (ZIPA) and compares it with `ipa`, what the audio should say, and returns a [`PhoneticReport`](#results). `ipa` is a `Transcription` (which knows its language), a list of chunks, a token list, or a written IPA line; `language` is needed for all but a `Transcription`. `audio` is a file path, encoded bytes (an `Audio` works), or a 16 kHz numpy waveform. A silence of `pause_ms` (default 300) or longer is a space in the heard line. The recognizer weights (~1.2 GB, or `ZIPA_MODEL_FILE=model.int8.onnx` for ~300 MB) download from the Hugging Face Hub on first use. It is the same measure `tests/harness.py` reports.
- `prompt` returns the system prompt one LLM step sends, as the model receives it. `step` is `"ipa"`, `"respell"` (needs a voice language; the default one when left out) or `"normalize"` (`alt.PROMPT_STEPS`).
- `voices` returns the voices listed for `language` (see [Languages](#languages)), in the list's order, as `Voice`s; with `voice_language`, only those that read in it. With no `voice` and no `voice` setting, `say` uses the first of `voices(language, voice_language)`, and the bundled voice when that is empty.
- An LLM or ElevenLabs failure, or a missing key, raises `TTSError`.

### `Pipeline`

```python
alt.Pipeline(language, voice_language=None, *, method="llm", tier=None, effort=None, voice=None, attempts_count=None, settings=None, **settings)
```

A frozen object that holds a language, a voice language (resolved to codes; left out, the language's default) and the keywords to call the pipeline functions with. Construction checks the language, the method, and the setting names, and reads no keys or environment.

| member | what it is |
|---|---|
| `.language`, `.voice_language` | the codes, e.g. `"lat-ecc"`, `"it"` |
| `.method`, `.tier`, `.effort`, `.voice` | as given (None means the settings decide) |
| `.attempts_count` | as given: `say` keeps the best of that many takes (None: one take, no check) |
| `.settings` | the other settings, as a dict (API keys are masked in `repr`) |
| `.say(text, *, seed=None, output=None, **overrides) -> Reading` | `alt.say` with the stored values |
| `.translate(text, *, written_in=None, **overrides) -> str` | `alt.translate` into the language |
| `.normalize(text, **overrides) -> str` | `alt.normalize` |
| `.to_ipa(text, **overrides) -> Transcription` | `alt.to_ipa` |
| `.respell(text, **overrides) -> str` | `alt.respell` into the voice language |
| `.respell_ipa(ipa, **overrides) -> str` | `alt.respell_ipa` into the voice language |
| `.speak(text, *, seed=None, output=None, **overrides) -> Audio` | `alt.speak` with the voice language and voice; no voice given, the first of `.voices()` |
| `.voices() -> list[Voice]` | `alt.voices` of the language in the voice language |
| `.check(ipa, audio, *, pause_ms=None) -> PhoneticReport` | `alt.check` in the language |
| `.prompt(step="ipa") -> str` | `alt.prompt` for the pair |
| `.replace(**changes) -> Pipeline` | a copy with some fields or settings changed; settings are merged. Changing `language` without `voice_language` moves to the new language's default voice language. |

A keyword passed to a method (`method=`, `tier=`, any setting) wins for that call.

```python
latin = alt.Pipeline("lat-ecc", tier="low", effort="basic", cache_dir="cache")
latin.say("Arma virumque cano", output="out/arma.mp3")
latin.to_ipa("Arma virumque cano", method="rules")
greek = latin.replace(language="grc")          # reads in Modern Greek
```

### Results

**`Transcription`** (a `list` of `Chunk`), returned by `to_ipa`:

```python
ipa = alt.to_ipa("Arma virumque cano.", "lat-ecc", method="rules")
ipa[0]          # {"text": "Arma virumque cano.", "ipa": ["ˈ", "a", "r", ".", "m", "a", ...]}
ipa.tokens      # every chunk's tokens, with a space token between chunks
ipa.text        # every chunk's text, joined with a space
ipa.language    # "lat-ecc"
str(ipa)        # the whole IPA line: "ˈar.ma viˈrum.kʷɛ ˈka.nɔ."
json.dumps(ipa) # serializes as the plain list
```

**`Audio`** (`bytes`), returned by `speak`:

| member | |
|---|---|
| the bytes | the encoded audio, as ElevenLabs returned it (after volume normalization) |
| `.format` | the ElevenLabs output format, e.g. `"mp3_44100_128"` |
| `.mime_type` | `"audio/mpeg"`, `"audio/wav"` or `"audio/ogg"`, or None for a format a browser cannot play |
| `.save(path) -> Path` | writes the file, creating its folder |
| in a notebook | an `<audio>` player |

**`Reading`** (frozen dataclass), returned by `say`:

| member | |
|---|---|
| `.text` | the passage as given |
| `.language`, `.voice_language` | the codes used |
| `.method` | `"llm"` or `"rules"` |
| `.ipa` | the `Transcription` |
| `.respelling` | the modern spelling the voice read; also `str(reading)` |
| `.audio` | the `Audio` (with `attempts_count`, the chosen take) |
| `.report` | with `attempts_count`, the chosen take's `PhoneticReport`; else None |
| `.takes` | with `attempts_count`, every `Take` in the order spoken; else `()` |
| `.save(path) -> Path` | writes the audio |
| `.check(*, pause_ms=None) -> PhoneticReport` | `.report` when `say` already checked it, else `alt.check(reading.ipa, reading.audio)` now |
| in a notebook | the text, IPA, respelling, a player, and the mismatch when checked |

**`PhoneticReport`** (frozen dataclass), returned by `check`:

```python
report = alt.check(reading.ipa, reading.audio)
report.mismatch      # 0.039: penalty per unit of expected weight; 0 is perfect, lower is better
print(report)        # the mismatch, the expected and heard lines, and each mistake
```

| member | |
|---|---|
| `.mismatch` | the summed penalty of the mistakes divided by the summed weight of the expected phonemes (a consonant weighs 1, a vowel 2, a stressed vowel 4) |
| `.language` | the ancient language |
| `.expected`, `.heard` | the IPA line meant, and the line heard (no stress or syllable marks; a space at each pause) |
| `.penalty`, `.weight` | the two sides of `mismatch` |
| `.expected_phonemes`, `.heard_phonemes`, `.frames` | how many phonemes were expected, heard (repeats merged), and confident recognizer frames there were |
| `.confidence` | the recognizer's mean confidence over the heard phonemes |
| `.mistakes` | `MistakeGroup`s, one per (expected, heard) pair, largest share of the mismatch first: `expected`, `heard` (None for a missing or extra sound), `times`, `penalty`, `total`, `contribution` (the shares sum to `mismatch`), `words` |
| `.comparison` | the full alignment (`hearing.Comparison`), for digging deeper |
| `.as_dict()` | JSON-ready data, without the alignment |

**`Take`** (frozen dataclass), one per attempt of `say`: `.seed`, `.audio`, `.report`.

**`Chunk`** is the `TypedDict` `{"text": str, "ipa": list[str]}`.

### Languages

```python
alt.language("Church Latin")     # -> AncientLanguage; a code or an English name; UnknownLanguageError otherwise
alt.voice_language("Italian")    # -> ModernLanguage
alt.LANGUAGES                    # tuple of every AncientLanguage
alt.VOICE_LANGUAGES              # tuple of every ModernLanguage
```

| `AncientLanguage` | |
|---|---|
| `.code`, `.name`, `.era` | `"lat-ecc"`, `"Ecclesiastical Latin"`, the stage of the language |
| `.default_voice_language` | the voice language used when none is given |
| `.voice_languages` | voice languages the LLM pipeline has pair files for |
| `.rule_voice_languages` | voice languages the rule engine respells into |
| `.as_dict()` | `{"code", "name", "era"}` |

| `ModernLanguage` | |
|---|---|
| `.code`, `.name` | `"it"`, `"Italian"` |
| `.elevenlabs_code` | the `language_code` sent to ElevenLabs |
| `.voice_id`, `.voice_name` | the bundled ElevenLabs voice |
| `.as_dict()` | `{"code", "name", "voice_id", "voice_name"}` |

```python
alt.voices("Old English")        # -> list[Voice], the default first
alt.voices("enm")[0].id          # the voice say("...", "enm") reads with
```

| `Voice` (frozen dataclass) | |
|---|---|
| `.id`, `.name` | the ElevenLabs voice id (pass it as `voice=`) and its library name |
| `.gender`, `.age`, `.locale`, `.description`, `.tags` | from the voice library |
| `.voice_language` | the voice language it reads the language in |
| `.mismatch` | its mean mismatch in the language's test, over the sentences every voice was heard on (0 is perfect); for information, not the list's order |
| `.mismatch_pooled`, `.mismatch_median`, `.mismatch_stdev` | the test's other measures of the voice |
| `.popularity` | its popularity in the voice library |
| `.score`, `.aggregate` | 100 × the best voice's mismatch / its own, and the mean of `.popularity` and `.score` |
| `.as_dict()` | every field above |

### Settings

```python
alt.configure(**settings) -> Settings          # process-wide defaults; configure() clears them
with alt.using(**settings) as settings: ...    # for the block only; blocks nest, inner keys win
alt.current_settings() -> Settings             # what a call with no arguments would use now
```

A setting resolves in this order: the call's argument, then the innermost `using` block, then `configure`, then the environment, then `.env`, then the default. `configure` and `using` check the values right away, so a bad one raises there.

`Settings` is a frozen dataclass. Its fields are the setting names every function accepts:

| setting | default | environment |
|---|---|---|
| `tier` | `"high"` | `ANCIENT_TTS_TIER` |
| `effort` | `"ultra"` | `ANCIENT_TTS_EFFORT` |
| `openrouter_api_key` | None | `OPENROUTER_API_KEY` |
| `elevenlabs_api_key` | None | `ELEVENLABS_API_KEY` |
| `models` | `()`: use the tier lists | `ANCIENT_TTS_LLM_MODELS` |
| `tier_models` (argument) / `tiers` (field) | `alt.TIER_MODELS` | `ANCIENT_TTS_MODELS_HIGH`, `_MEDIUM`, `_LOW` |
| `voice` | None: the language's first listed voice (`say`), else the voice language's voice | `ELEVENLABS_VOICE_ID` |
| `elevenlabs_model` | `"eleven_v4"` | `ANCIENT_TTS_ELEVENLABS_MODEL` |
| `output_format` | `"mp3_44100_128"` | `ANCIENT_TTS_OUTPUT_FORMAT` |
| `stability` | 1.0 | `ANCIENT_TTS_STABILITY` |
| `similarity_boost` | 0.75 | `ANCIENT_TTS_SIMILARITY` |
| `speed` | 0.7 (0.7 to 1.2) | — |
| `cache_dir` | `.cache/ancient-language-tts` | `ANCIENT_TTS_CACHE_DIR` |
| `cache` | True | `ANCIENT_TTS_CACHE` (`0` turns it off) |
| `max_tokens` | 16384 | `ANCIENT_TTS_MAX_TOKENS` |
| `max_chars` | 1000 | `ANCIENT_TTS_MAX_CHARS` |

`tier_models` is a dict from tier to a list of OpenRouter ids; it replaces only the tiers it names. `Settings` also has `.llm_cache_dir`, `.audio_cache_dir`, and `.llm_models(tier)` (the model chain a call walks: `models` when set, else that tier and every cheaper one).

Also exported: `alt.TIERS`, `alt.EFFORTS`, `alt.TIER_MODELS`, `alt.METHODS`, `alt.PROMPT_STEPS`, and the matching `Literal` types `alt.Tier`, `alt.Effort`, `alt.Method`, `alt.PromptStep`.

### Errors

| error | base | raised when |
|---|---|---|
| `alt.TTSError` | `RuntimeError` | a key is missing, every model of an LLM step failed, or ElevenLabs refused the request |
| `alt.IpaParseError` | `TTSError` | a written IPA line has a symbol that is no token of the language |
| `alt.UnknownLanguageError` | `ValueError` | no ancient or modern language has that code or name |
| `alt.UnsupportedPairError` | `ValueError` | no pair file or rule engine respells that language into that voice language |

A bad `method`, `tier`, `effort`, `attempts_count`, or setting name raises `ValueError` or `TypeError`. A check without the `[check]` extra installed raises `ImportError`.

### `alt.llm`: the LLM steps and single-line scoring

The pipeline functions call these. They take the same `tier`, `effort` and `**settings`:

```python
alt.llm.translate(text, language, *, written_in=None, tier=None, effort=None, **settings) -> str
alt.llm.normalize(text, language, *, tier=None, effort=None, **settings) -> str
alt.llm.to_ipa(text, language, *, tier=None, effort=None, **settings) -> list[Chunk]
alt.llm.respell(pieces, language, voice_language, *, tier=None, effort=None, **settings) -> str   # pieces: list[Chunk]
```

Scoring and improving a single line. `model` is one OpenRouter id; left out, it is the first model of the tier. Each also takes `**settings`:

```python
alt.llm.score_ipa(text, ipa, language, *, model=None)                       # {"reasoning", "score", "penalty"}
alt.llm.improve_ipa(text, ipa, language, *, model=None)                     # {"ipa", "reasoning", "score", "assessment"}
alt.llm.score_respelling(text, ipa, respelling, language, voice_language, *, model=None)
alt.llm.improve_respelling(text, ipa, respelling, language, voice_language, *, model=None)
alt.llm.score_translation(text, translated, language, *, written_in=None, model=None)
alt.llm.improve_translation(text, translated, language, *, written_in=None, model=None)
alt.llm.score_normalization(text, normalized, language, *, model=None)
alt.llm.improve_normalization(text, normalized, language, *, model=None)
```

`ipa` is a token list. A score runs from 0 to 1000.

Lower level: `alt.llm.ask(output_type, system, user, tier="high")` asks the tier's models in turn for one structured answer (a Pydantic model), and `alt.llm.require_key()` raises `TTSError` when no OpenRouter key is set.

### `alt.rule_based`: the rule engines

```python
alt.rule_based.to_ipa(text, language) -> list[str]                                  # token list
alt.rule_based.respell(text, language, voice_language) -> str                       # from the spelling, no IPA step
alt.rule_based.respell_ipa(ipa, language, voice_language, text=None) -> str         # ipa: token list; text: the original, for capitals
alt.rule_based.has(language, voice_language) -> bool
alt.rule_based.available() -> list[tuple[str, str]]                                 # every (language, voice_language) pair
alt.rule_based.engine(language) -> RuleEngine
```

`RuleEngine` is a frozen dataclass: `.language`, `.to_ipa` (text → IPA line), `.respell` and `.respell_ipa` (dicts from voice language to a converter), and `.voice_languages()`.

### `alt.ipa_tokens`: IPA as token lists

```python
ipa = alt.to_ipa("Caesar", "lat-ecc", method="rules")
ipa.tokens                                     # ['ˈ', 't', 'ʃ', 'ɛ', '.', 's', 'a', 'r']
str(ipa)                                       # 'ˈtʃɛ.sar'
alt.ipa_tokens.render(ipa.tokens)              # 'ˈtʃɛ.sar'
alt.ipa_tokens.parse("ˈtʃɛ.sar", "lat-ecc")    # back to the list; IpaParseError if it can't
```

| function | |
|---|---|
| `render(tokens) -> str` | the written line |
| `parse(text, language) -> list[str]` | cut a written line into tokens of `language`, strictly |
| `parse_with_penalty(text, language) -> (tokens, penalty)` | the same, keeping unknown symbols, with the share of them |
| `phonemes(language) -> tuple[str, ...]` | the inventory, from `data/<code>/phonemes.json` |
| `allowed(language) -> frozenset[str]` | the inventory plus the special tokens |
| `unknown(tokens, language)`, `drop_unknown(tokens, language)`, `penalty(tokens, language)` | the tokens not allowed, the list without them, their share |
| `ensure(ipa, language, *, allow_unknown=False) -> list[str]` | check a token list and copy it |

Constants: `STRESS` (`ˈ`), `SECONDARY_STRESS` (`ˌ`), `SYLLABLE` (`.`), `SPACE`, `LINE_BREAK`, `PUNCTUATION`, `SPECIAL` (all of those).

A token is a phoneme from `data/<code>/phonemes.json`: one phone with its diacritics and length (`pʰ`, `aː`, `i̯`); a diphthong or affricate is two tokens (`a` `u̯`, `t` `ʃ`), or a special token: `ˈ`, `ˌ`, the syllable dot `.`, a space, a line break, or one of `ipa_tokens.PUNCTUATION` (`. , ? ! ; : … - – — ( ) " « » “ ” „ ‘ ’ ¿ ¡ | ‖`). The syllable dot and the period are the same token `.`.

The model still writes a line of text. `ipa_tokens.parse` reads it by longest match against those tokens. It drops /…/ brackets and leading asterisks, and folds whitespace. It reads `ɡ` as `g` (or the other way round) and an apostrophe as `ˈ` when the inventory uses only the other form, and drops tie bars it does not list. A line with any other leftover character fails that call, and the call is retried like any other failure. When an inventory exists, the IPA prompt lists it.

### `alt.chunks`: cutting passages

| function | |
|---|---|
| `split(text, limit=None) -> list[str]` | cut a passage on sentence boundaries into pieces of at most `limit` characters (default: the `max_chars` setting) |
| `split_ipa(ipa, text="", limit=None) -> (pieces, aligned)` | cut a token list, and its text when the sentences line up, the same way |
| `from_ipa(ipa, text="", limit=None) -> (list[Chunk], aligned)` | chunks for a bare token list |
| `join_ipa(pieces) -> list[str]`, `join_text(pieces) -> str` | the whole token list or text of a list of chunks |
| `ensure(pieces) -> list[Chunk]` | check a list of chunks and copy it |

`chunks.MAX_CHARS` is the default limit, 1000.

### `hearing`: the phoneme recognizer

`alt.check` is the way in. Underneath it, `hearing` runs the recognizer and the alignment step by step:

```python
from ancient_language_tts import hearing    # pip install 'ancient-language-tts[check]'

hearing.hear(audio, "lat-ecc")                        # the token list heard, in the language's phonemes
frames = hearing.recognize_phonemes(audio, language="lat-ecc")
result = hearing.compare(reading.ipa.tokens, frames, "lat-ecc")
result.mismatch                                       # what alt.check reports
result.breakdown()                                    # MistakeGroup per (expected, heard), largest first
```

`audio` is a file path, encoded bytes (an `Audio` works), or a numpy waveform with `sample_rate`.

| function | |
|---|---|
| `hear(audio, language, sample_rate=None, *, pause_ms=300, **kwargs) -> list[str]` | the IPA tokens heard, with a space at each pause |
| `recognize(audio, sample_rate=None, **kwargs) -> list[str]` | the phones heard, unconditioned unless `language=` is given |
| `recognize_phonemes(audio, sample_rate=None, *, language=None, threshold=0.2, top_k=10, model_id=None, model_file=None) -> list[Frame]` | every confident 20 ms frame with its distribution |
| `phonemes_from_frames(frames, *, language=None, top_k=5) -> list[Phoneme]` | frames merged into phonemes |
| `tokens_from_phonemes(phonemes, *, pause_ms=300) -> list[str]` | the `hear` token list of phonemes already recognized |
| `compare(expected, frames, language=None, *, collapse=True) -> Comparison` | align the frames to the expected IPA (token list or line) |
| `mismatch(expected, frames, language=None, *, collapse=True) -> float` | `compare(...).mismatch` |

`Comparison` has `.expected`, `.weights`, `.heard`, `.mistakes` (`Mistake`: `kind` is `"matched"`, `"substituted"`, `"missing"` or `"extra"`, with `expected`, `heard`, `penalty`, `word`, ...), `.frames`, `.penalty`, `.weight`, `.mismatch`, `.heard_tokens()` and `.breakdown()`. `Frame` is `{start_ms, end_ms, confidence, probas}` and `Phoneme` adds `phoneme`.

Lower level, for tuning the comparison: `prepare_frames`, `collapse_frames`, `attach_modifiers`, `heard_tokens`, `phonemes_only`, `phoneme_weights`, `distance`, `frame_distance`, `align`, `language` (a language's ZIPA conditioning), `glyph_table`, `frames_from_logits`, `phonemes_from_logits`, `model_tokens`, `load_tokens`, `load_audio`, `get_phoneme_model`, and the constants `DEFAULT_THRESHOLD`, `PAUSE_MS`, `MODIFIERS`, `ZIPA_TOKENS`.

### Logging

Progress goes to the `ancient_language_tts` logger. Set `ancient_language_tts.llm` to `DEBUG` to see every prompt and answer.

## Rules files

`lat-ecc` is Ecclesiastical Latin in the Italian school: c and g soften before front vowels, v is /v/, ae and oe are /e/, and vowel length is not pronounced. `grc` is Koine Greek of the first century AD: vowel length is gone, ει is /i/, αι is /ɛ/, οι and υ are /y/, β and γ are fricatives, φ θ χ are still aspirated stops, and the accent is a stress. The proto-languages use a speaking convention for the usual reconstruction, with the laryngeals and the jers pronounced.

| file | what the model is told |
|---|---|
| `data/<code>/phonology.txt` | How to turn that ancient language into IPA. For a modern language, how its voice reads spelling. |
| `data/<code>/examples.txt` | Worked passages in that ancient language and the IPA the rules require. The IPA prompt tells the model to learn the decisions they make and apply them. |
| `data/<code>/texts.json` | Sample texts written in our spelling standard. They are the examples of `normalize`, and with the sentences of `examples.txt`, of `translate`. |
| `data/<code>/phonemes.json` | A JSON list of that language's phonemes, the only sounds an IPA token may be (the `Symbols` section of `phonology.txt`). The IPA prompt lists them. |
| `data/<code>/zipa.json` | How the phone recognizer's tokens (`data/zipa_tokens.json`) map onto that language's phonemes, for `hearing.hear` and `check`. |
| `data/<code>/respelling/<modern>.txt` | Which of the modern spellings stands in for each sound of `<code>`. |
| `data/<code>/respelling/<modern>.examples.txt` | Worked lines: the original text, then the IPA, then the respelling those pair rules require. |

To add a modern language, add a `ModernLanguage` in `ancient_language_tts/languages.py` (its ElevenLabs language code and a voice id), add `data/<code>/phonology.txt`, and add a pair file and an examples file for each ancient language it should read. To add an ancient language, add `data/<code>/phonology.txt`, `data/<code>/examples.txt`, and `data/<code>/phonemes.json`, and a pair file plus examples for each modern language that should read it.

## Cost

At the default `effort="ultra"`, the IPA step asks every model in the tier to transcribe, score its own line, and rewrite it. The same model scores the rewrite, and the rewrite stands only when that score is higher. Every model still scoring then scores every standing line. The respelling step does the same for that piece, and the speech is one request for the joined line. A passage over `max_chars` repeats the IPA step and the respelling step once per piece. A call that still fails on the third attempt follows the rule for that step: a failed transcription drops the model, a failed rewrite keeps the first line, and a failed score leaves that model out of the mean. A rerun of the same passage is free while the cache is on. `--tier low` and `--effort basic` are the cheap way to try a rules change: one model, one call per step. After you edit a rules file or an examples file the prompts no longer match, so the next call is paid.

## Environment

| variable | |
|---|---|
| `OPENROUTER_API_KEY` | Your OpenRouter key. |
| `ELEVENLABS_API_KEY` | Your ElevenLabs key. |
| `ANCIENT_TTS_TIER` | LLM cost tier: `high` (default), `medium`, `low`. |
| `ANCIENT_TTS_EFFORT` | How the tier is used: `ultra` (default), `high`, `medium`, `low`, `basic`. |
| `ELEVENLABS_VOICE_ID` | Replaces every voice language's built-in voice (the `voice` setting). |
| `ANCIENT_TTS_ELEVENLABS_MODEL` | Default `eleven_v4`. `eleven_multilingual_v2` ignores `language_code`. |
| `ANCIENT_TTS_OUTPUT_FORMAT` | Default `mp3_44100_128`. |
| `ANCIENT_TTS_STABILITY`, `ANCIENT_TTS_SIMILARITY` | Voice settings, 0 to 1. Defaults are 1 and 0.75. |
| `ANCIENT_TTS_LLM_MODELS` | Comma-separated OpenRouter ids, replacing the tier lists. |
| `ANCIENT_TTS_MODELS_HIGH`, `ANCIENT_TTS_MODELS_MEDIUM`, `ANCIENT_TTS_MODELS_LOW` | Replacing one tier list. |
| `ANCIENT_TTS_CACHE_DIR` | Default `.cache/ancient-language-tts`. |
| `ANCIENT_TTS_CACHE` | `0` turns caching off. |
| `ANCIENT_TTS_MAX_TOKENS` | Per LLM call, default 16384. |
| `ANCIENT_TTS_MAX_CHARS` | Source characters one IPA call may see, default 1000. Longer passages are split on sentence boundaries. |

Arguments passed to a step function win over `alt.using(...)`, which wins over `alt.configure(...)`, which wins over the environment; real environment variables win over `.env`.

## Building and publishing

```powershell
.\build.ps1                  # builds dist/ancient-language-tts-<version>.tar.gz and .whl, and checks them
.\build.ps1 -Publish -Test   # uploads to TestPyPI
.\build.ps1 -Publish         # uploads to PyPI
```

Before each release, bump `__version__` in [`ancient_language_tts/__init__.py`](ancient_language_tts/__init__.py). PyPI never accepts the same version twice.

You can also share the wheel without PyPI: `pip install dist/ancient_language_tts-0.3.0-py3-none-any.whl`.

## License

MIT
