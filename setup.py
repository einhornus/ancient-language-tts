"""Ships the repository's voices/ lists of the ancient languages as ancient_language_tts/voices/.

pyproject.toml holds everything else. The voice lists live outside the
package, beside the voice-library lists the tests read, so this maps that
folder into the package; `packages.find` in pyproject.toml cannot.
"""

from setuptools import find_namespace_packages, setup

setup(
    packages=find_namespace_packages(include=["ancient_language_tts*"]) + ["ancient_language_tts.voices"],
    package_dir={"ancient_language_tts.voices": "voices"},
)
