"""`Pipeline`: one language, one voice, and their settings, set once.

    latin = alt.Pipeline("lat-ecc", "it", tier="low", effort="basic")
    latin.say("Arma virumque cano", output="out/arma.mp3")
    latin.to_ipa("Arma virumque cano")
    latin.translate("I sing of war and of a man", written_in="en")
    rules = latin.replace(method="rules")

Each method calls the function of the same name in `api` with the values
stored here. A keyword passed to a method wins over the stored value for
that call. Nothing is resolved when the pipeline is made: keys and models
left out are read from `configure`, the environment, and `.env` on each
call, as for the functions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import api, chunks, config, languages
from .config import Effort, Tier
from .results import Audio, PhoneticReport, Reading, Transcription
from .voice_lists import Voice

_FIELDS = ("language", "voice_language", "method", "tier", "effort", "voice", "attempts_count")


@dataclass(frozen=True, init=False, repr=False)
class Pipeline:
    """A language and a voice language, with the method, tier, effort, voice and settings to use."""

    language: str
    voice_language: str
    method: api.Method
    tier: Tier | None
    effort: Effort | None
    voice: str | None
    attempts_count: int | None
    settings: Mapping[str, Any]

    def __init__(
        self,
        language: str,
        voice_language: str | None = None,
        *,
        method: api.Method = "llm",
        tier: Tier | None = None,
        effort: Effort | None = None,
        voice: str | None = None,
        attempts_count: int | None = None,
        settings: Mapping[str, Any] | None = None,
        **more_settings: Any,
    ) -> None:
        ancient = languages.ancient(language)
        modern = languages.modern(voice_language or ancient.default_voice_language)
        merged = {**(settings or {}), **more_settings}
        config._check_keys(merged)
        api._method(method)
        api._attempts(attempts_count)
        object.__setattr__(self, "language", ancient.code)
        object.__setattr__(self, "voice_language", modern.code)
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "tier", tier)
        object.__setattr__(self, "effort", effort)
        object.__setattr__(self, "voice", voice)
        object.__setattr__(self, "attempts_count", attempts_count)
        object.__setattr__(self, "settings", dict(merged))

    def __repr__(self) -> str:
        shown = {key: ("***" if key.endswith("_api_key") and value else value) for key, value in self.settings.items()}
        fields = ", ".join(f"{name}={getattr(self, name)!r}" for name in _FIELDS)
        return f"Pipeline({fields}, settings={shown!r})"

    def replace(self, **changes: Any) -> Pipeline:
        """A copy with `changes`: any of the fields above, or settings, which are merged."""
        fields = {name: getattr(self, name) for name in _FIELDS}
        settings = dict(self.settings)
        for key, value in changes.items():
            if key in fields:
                fields[key] = value
            elif key == "settings":
                settings.update(value or {})
            else:
                settings[key] = value
        if "language" in changes and "voice_language" not in changes:
            fields["voice_language"] = None  # the new language's default
        return Pipeline(**fields, settings=settings)

    # ---------------------------------------------------------------- steps

    def translate(self, text: str, *, written_in: str | None = None, **overrides: Any) -> str:
        """`api.translate` into this pipeline's language."""
        return api.translate(text, self.language, written_in=written_in, **self._options(overrides, "tier", "effort"))

    def normalize(self, text: str, **overrides: Any) -> str:
        """`api.normalize` in this pipeline's language."""
        return api.normalize(text, self.language, **self._options(overrides, "tier", "effort"))

    def to_ipa(self, text: str, **overrides: Any) -> Transcription:
        """`api.to_ipa` in this pipeline's language."""
        return api.to_ipa(text, self.language, **self._options(overrides, "method", "tier", "effort"))

    def respell(self, text: str, **overrides: Any) -> str:
        """`api.respell` from this pipeline's language into its voice language."""
        return api.respell(
            text, self.language, self.voice_language, **self._options(overrides, "method", "tier", "effort")
        )

    def respell_ipa(self, ipa: Sequence[chunks.Chunk] | Sequence[str] | str, **overrides: Any) -> str:
        """`api.respell_ipa` from this pipeline's language into its voice language."""
        return api.respell_ipa(
            ipa, self.language, self.voice_language, **self._options(overrides, "method", "tier", "effort")
        )

    def speak(
        self, text: str, *, seed: int | None = None, output: str | Path | None = None, **overrides: Any
    ) -> Audio:
        """`api.speak` with this pipeline's voice language and voice.

        With no voice given, the voice `say` would pick: the first of
        `api.voices` for this language and voice language.
        """
        options = self._options(overrides, "voice")
        voice = options.pop("voice", None)
        with config.scope(**options):
            voice = api._voice(languages.ancient(self.language), languages.modern(self.voice_language), voice)
        return api.speak(text, self.voice_language, voice=voice, seed=seed, output=output, **options)

    def say(
        self, text: str, *, seed: int | None = None, output: str | Path | None = None, **overrides: Any
    ) -> Reading:
        """`api.say`: IPA, respelling, and speech of `text`."""
        return api.say(
            text,
            self.language,
            self.voice_language,
            seed=seed,
            output=output,
            **self._options(overrides, "method", "tier", "effort", "voice", "attempts_count"),
        )

    def check(
        self, ipa: Sequence[chunks.Chunk] | Sequence[str] | str, audio: Any, *, pause_ms: int | None = None
    ) -> PhoneticReport:
        """`api.check` of `audio` against `ipa`, in this pipeline's language."""
        return api.check(ipa, audio, self.language, pause_ms=pause_ms)

    def voices(self) -> list[Voice]:
        """`api.voices` of this pipeline's language in its voice language."""
        return api.voices(self.language, self.voice_language)

    def prompt(self, step: api.PromptStep = "ipa") -> str:
        """`api.prompt` for this pipeline's language and voice language."""
        return api.prompt(step, self.language, self.voice_language)

    def _options(self, overrides: dict[str, Any], *names: str) -> dict[str, Any]:
        options = dict(self.settings)
        for name in names:
            value = getattr(self, name)
            if value is not None:
                options[name] = value
        options.update(overrides)
        return options
