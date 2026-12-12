"""The ElevenLabs voices chosen for each ancient language.

`voices/<language>.json` lists, for one ancient language, voices of its
voice language's library list (`voices/<voice language>.json`), in order
of preference. scripts/build_voice_lists.py writes a first draft from the
language's test (the lowest mismatch first); the lists are then filtered
and reordered by ear. The order of the file is kept as it is: the first
voice of a list is the language's default voice for that voice language,
which `say` uses when no `voice` is passed and no `voice` setting
(`ELEVENLABS_VOICE_ID`) is set.

In a source checkout the lists are read from the repository's `voices/`;
an installed package carries them as `ancient_language_tts/voices/`.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import languages

_HERE = Path(__file__).resolve().parent
# Installed: packaged next to this file. Source checkout: the repository's voices/.
_FOLDERS = (_HERE / "voices", _HERE.parent / "voices")


@dataclass(frozen=True)
class Voice:
    """One ElevenLabs voice listed for an ancient language."""

    id: str
    name: str
    gender: str | None
    # The modern language the voice reads that ancient language in.
    voice_language: str
    # The voice's mean mismatch over the sentences of the language's test that
    # every voice was heard on. 0 is perfect. For information: the list's
    # order is the file's, not this.
    mismatch: float
    # Other metrics, for information only.
    mismatch_pooled: float | None = None  # summed penalty / summed weight: long sentences weigh more
    mismatch_median: float | None = None
    mismatch_stdev: float | None = None   # spread of the mismatch between sentences
    popularity: float | None = None       # popularity in the ElevenLabs voice library
    score: float | None = None            # 100 × the best voice's mismatch / this voice's
    aggregate: float | None = None        # the mean of `popularity` and `score`
    description: str = ""
    locale: str | None = None
    age: str | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "gender": self.gender,
            "voice_language": self.voice_language,
            "mismatch": self.mismatch,
            "mismatch_pooled": self.mismatch_pooled,
            "mismatch_median": self.mismatch_median,
            "mismatch_stdev": self.mismatch_stdev,
            "popularity": self.popularity,
            "score": self.score,
            "aggregate": self.aggregate,
            "description": self.description,
            "locale": self.locale,
            "age": self.age,
            "tags": list(self.tags),
        }


def voices(language: str, voice_language: str | None = None) -> list[Voice]:
    """The voices listed for the ancient `language`, in the list's order (the default first).

    With `voice_language`, only the voices that read in it.
    """
    code = languages.ancient(language).code
    listed = _load(code)
    if voice_language is None:
        return list(listed)
    modern = languages.modern(voice_language).code
    return [voice for voice in listed if voice.voice_language == modern]


def default_voice(language: str, voice_language: str) -> str | None:
    """The id of the top voice listed for `language` in `voice_language`, or None if there is none."""
    listed = voices(language, voice_language)
    return listed[0].id if listed else None


@functools.cache
def _load(code: str) -> tuple[Voice, ...]:
    path = next((folder / f"{code}.json" for folder in _FOLDERS if (folder / f"{code}.json").is_file()), None)
    if path is None:
        return ()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return tuple(_voice(entry, path) for entry in raw)  # the file's order: the first is the default


def _voice(entry: dict[str, Any], path: Path) -> Voice:
    try:
        return Voice(
            id=entry["id"],
            name=entry["name"],
            gender=entry.get("gender"),
            voice_language=languages.modern(entry["voice_language"]).code,
            mismatch=float(entry["mismatch"]),
            mismatch_pooled=entry.get("mismatch_pooled"),
            mismatch_median=entry.get("mismatch_median"),
            mismatch_stdev=entry.get("mismatch_stdev"),
            popularity=entry.get("popularity"),
            score=entry.get("score"),
            aggregate=entry.get("aggregate"),
            description=entry.get("description") or "",
            locale=entry.get("locale"),
            age=entry.get("age"),
            tags=tuple(entry.get("tags") or ()),
        )
    except KeyError as exc:
        raise ValueError(f"{path.name}: a voice has no {exc.args[0]!r}") from None
