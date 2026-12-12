"""What the pipeline returns.

`to_ipa` returns a `Transcription`, `speak` returns `Audio`, `check`
returns a `PhoneticReport`, and `say` returns a `Reading` with all the
stages of one passage (and, with `attempts_count`, every `Take` it heard). Each is a thin
layer over plain data: a `Transcription` is the list of chunks
(`[{"text": ..., "ipa": [...]}, ...]`) and `Audio` is the bytes, so either
can go wherever a list or bytes would.

    reading = alt.say("Arma virumque cano", "lat-ecc")
    print(reading.ipa)            # ˈar.ma viˈrum.kʷɛ ˈka.nɔ
    print(reading.respelling)     # Àrma virùmque càno
    reading.save("out/arma.mp3")  # in a notebook, `reading` shows a player
    reading.check().mismatch      # how far the audio is from the IPA; 0 is perfect
"""

from __future__ import annotations

import base64
import html
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import chunks, ipa_tokens

if TYPE_CHECKING:
    from .hearing import Comparison, MistakeGroup

_MIME = {"mp3": "audio/mpeg", "wav": "audio/wav", "opus": "audio/ogg"}


class Transcription(list):
    """IPA of a passage: the chunks it was transcribed in, one per piece.

    A list of `{"text": piece, "ipa": tokens}` dicts, as `chunks.Chunk`
    describes, so indexing, `json.dumps` and `respell_ipa` take it as it is.
    `str()` is the whole IPA line.
    """

    def __init__(self, pieces: list[chunks.Chunk] | tuple[chunks.Chunk, ...] = (), language: str | None = None):
        super().__init__(pieces)
        self.language = language

    @property
    def tokens(self) -> list[str]:
        """The IPA tokens of every chunk, with a space token between chunks."""
        return chunks.join_ipa(self)

    @property
    def text(self) -> str:
        """The source text of every chunk, joined with a space."""
        return chunks.join_text(self)

    def __str__(self) -> str:
        return ipa_tokens.render(self.tokens)

    def __repr__(self) -> str:
        return f"Transcription({str(self)!r}, language={self.language!r}, chunks={len(self)})"


class Audio(bytes):
    """Encoded audio, as ElevenLabs returned it (after volume normalization).

    It is the bytes themselves. `format` is the ElevenLabs output format,
    e.g. "mp3_44100_128". In a notebook it shows as a player.
    """

    format: str

    def __new__(cls, data: bytes, format: str = "mp3_44100_128") -> Audio:
        obj = super().__new__(cls, data)
        obj.format = format
        return obj

    def save(self, path: str | Path) -> Path:
        """Write the audio to `path`, creating its folder. Returns the path."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(bytes(self))
        return target

    @property
    def mime_type(self) -> str | None:
        """The MIME type of a format a browser can play, else None."""
        return _MIME.get(self.format.split("_", 1)[0])

    def _repr_html_(self) -> str | None:
        if self.mime_type is None:
            return None
        data = base64.b64encode(bytes(self)).decode("ascii")
        return f'<audio controls src="data:{self.mime_type};base64,{data}"></audio>'

    def __repr__(self) -> str:
        return f"<Audio {len(self)} bytes, {self.format}>"


@dataclass(frozen=True)
class Reading:
    """One passage through the whole pipeline: its IPA, its respelling, and the audio."""

    text: str
    language: str
    voice_language: str
    method: str
    ipa: Transcription
    respelling: str
    audio: Audio
    # With `say(..., attempts_count=n)`: the report of the chosen take, and
    # every take in the order they were spoken. None and () otherwise.
    report: PhoneticReport | None = None
    takes: tuple[Take, ...] = ()

    def save(self, path: str | Path) -> Path:
        """Write the audio to `path`. Returns the path."""
        return self.audio.save(path)

    def check(self, *, pause_ms: int | None = None) -> PhoneticReport:
        """How close the audio is to the IPA: `report` when `say` already checked it, else `check` now."""
        if self.report is not None and pause_ms is None:
            return self.report
        from .api import check

        return check(self.ipa, self.audio, self.language, pause_ms=pause_ms)

    def __str__(self) -> str:
        return self.respelling

    def _repr_html_(self) -> str:
        e = html.escape
        player = self.audio._repr_html_() or ""
        return (
            f"<div><b>{e(self.language)} → {e(self.voice_language)}</b> ({e(self.method)})<br>"
            f"<div>{e(self.text)}</div>"
            f'<div style="font-family: serif">{e(str(self.ipa))}</div>'
            f"<div><i>{e(self.respelling)}</i></div>{player}"
            + (f"<div>mismatch {self.report.mismatch:.3f}"
               + (f" (best of {len(self.takes)} takes)" if len(self.takes) > 1 else "")
               + "</div>" if self.report is not None else "")
            + "</div>"
        )


@dataclass(frozen=True)
class PhoneticReport:
    """How close a recording is to the IPA it was meant to say, as the phoneme recognizer hears it.

    `mismatch` is the summed penalty of the mistakes per unit of expected
    weight (a consonant weighs 1, a vowel 2, a stressed vowel 4): 0 is a
    perfect match, and lower is better. `mistakes` groups the mistakes by
    (expected, heard), largest share of the mismatch first.
    """

    language: str
    expected: str                    # the IPA line that was meant
    heard: str                       # the IPA line heard, with a space at each pause
    mismatch: float
    penalty: float                   # summed penalty of the mistakes
    weight: float                    # summed weight of the expected phonemes
    expected_phonemes: int
    heard_phonemes: int              # recognizer frames after merging repeats
    frames: int                      # confident recognizer frames
    confidence: float | None         # mean recognizer confidence of the heard phonemes
    mistakes: tuple[MistakeGroup, ...]
    comparison: Comparison = field(repr=False, compare=False)

    def as_dict(self) -> dict[str, Any]:
        """The report as plain JSON-ready data (without the full alignment)."""
        return {
            "language": self.language,
            "expected": self.expected,
            "heard": self.heard,
            "mismatch": self.mismatch,
            "penalty": self.penalty,
            "weight": self.weight,
            "expected_phonemes": self.expected_phonemes,
            "heard_phonemes": self.heard_phonemes,
            "frames": self.frames,
            "confidence": self.confidence,
            "mistakes": [m.to_dict() for m in self.mistakes],
        }

    def __str__(self) -> str:
        lines = [
            f"mismatch  {self.mismatch:.3f}  (0 is perfect)",
            f"expected  {self.expected}",
            f"heard     {self.heard}",
        ]
        for m in self.mistakes:
            if m.expected == m.heard:
                continue  # heard right, only less sure: in `mistakes`, not worth a line
            pair = f"{m.expected or '∅'} → {m.heard or '∅'}"
            words = ", ".join(word for word, _ in m.words[:3])
            lines.append(f"  {pair:<10} ×{m.times:<3} {m.contribution:.3f}  {words}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"PhoneticReport(mismatch={self.mismatch:.3f}, language={self.language!r}, "
                f"mistakes={len(self.mistakes)})")


@dataclass(frozen=True)
class Take:
    """One take `say` spoke and heard back: its ElevenLabs seed, the audio, and its report."""

    seed: int
    audio: Audio
    report: PhoneticReport
