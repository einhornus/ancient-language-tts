"""What the pipeline returns.

`to_ipa` returns a `Transcription`, `speak` returns `Audio`, and `say`
returns a `Reading` with all three stages of one passage. Each is a thin
layer over plain data: a `Transcription` is the list of chunks
(`[{"text": ..., "ipa": [...]}, ...]`) and `Audio` is the bytes, so either
can go wherever a list or bytes would.

    reading = alt.say("Arma virumque cano", "lat-ecc")
    print(reading.ipa)            # ˈar.ma viˈrum.kʷɛ ˈka.nɔ
    print(reading.respelling)     # Àrma virùmque càno
    reading.save("out/arma.mp3")  # in a notebook, `reading` shows a player
"""

from __future__ import annotations

import base64
import html
from dataclasses import dataclass
from pathlib import Path

from . import chunks, ipa_tokens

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

    def save(self, path: str | Path) -> Path:
        """Write the audio to `path`. Returns the path."""
        return self.audio.save(path)

    def __str__(self) -> str:
        return self.respelling

    def _repr_html_(self) -> str:
        e = html.escape
        player = self.audio._repr_html_() or ""
        return (
            f"<div><b>{e(self.language)} → {e(self.voice_language)}</b> ({e(self.method)})<br>"
            f"<div>{e(self.text)}</div>"
            f'<div style="font-family: serif">{e(str(self.ipa))}</div>'
            f"<div><i>{e(self.respelling)}</i></div>{player}</div>"
        )
