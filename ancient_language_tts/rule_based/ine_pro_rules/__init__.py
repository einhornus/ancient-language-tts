"""Rule-based Proto-Indo-European → IPA, → Lithuanian, and → Ukrainian.

`to_ipa` applies `data/ine-pro/phonology.txt`.
`ipa_to_lithuanian` applies `data/ine-pro/respelling/lt.txt` to that IPA.
`to_lithuanian` gives the same Lithuanian straight from the spelling.
`ipa_to_ukrainian` applies `data/ine-pro/respelling/uk.txt` to that IPA;
`to_ukrainian` gives the same Ukrainian from the spelling.
"""

from .direct_lt import to_lithuanian
from .direct_uk import to_ukrainian
from .ipa import to_ipa
from .respell_lt import respell as ipa_to_lithuanian
from .respell_uk import respell as ipa_to_ukrainian

SOURCE = "ine-pro"

__all__ = [
    "SOURCE", "ipa_to_lithuanian", "ipa_to_ukrainian", "to_ipa", "to_lithuanian", "to_ukrainian",
]
