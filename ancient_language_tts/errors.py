"""Errors the pipeline raises.

A missing key, a failed model chain, and a failed ElevenLabs call are all
`TTSError`, so a caller can catch one type. A language name nobody knows is
`UnknownLanguageError`, and a language pair with no rules is
`UnsupportedPairError`; both are `ValueError`s.
"""


class TTSError(RuntimeError):
    """A transcription, respelling, or ElevenLabs call could not finish."""


class UnknownLanguageError(ValueError):
    """A language code or name that is not one of the bundled languages."""


class UnsupportedPairError(ValueError):
    """A language and voice language with no bundled respelling rules between them."""
