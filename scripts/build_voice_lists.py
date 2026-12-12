"""Draft voices/<ancient>.json: the lowest-mismatch voices of each ancient language.

    python scripts/build_voice_lists.py                    # every language with a report and no list yet
    python scripts/build_voice_lists.py ang grc            # only these
    python scripts/build_voice_lists.py ang --overwrite    # redraft a list that exists

For each ancient language, this reads the latest test report of its pair,
out/tests/<ancient>.<modern>.json (written by tests/test_<ancient>.py),
and the voice library list it tested, voices/<modern>.json.

A voice's mismatch is its mean mismatch over the sentences every voice was
heard on (the report's `by_voice_shared`), the measure the test's own
voice ranking (index.html) sorts by. The `TOP` voices with the lowest
mismatch are kept, whatever their gender, and listed best first.

This is a draft: the lists are then filtered and reordered by ear, and
`alt.voices` keeps the file's order, so the first voice of the edited
file is the language's default voice.

Each entry also carries the other metrics, which play no part in the
selection or the order: the pooled and median mismatch (from `by_voice`),
the stdev over the shared sentences, the voice-library `popularity`, a `score`
(100 × the best voice's mismatch / the voice's own), and `aggregate`, the
mean of `popularity` and `score`.

Voices with a library popularity of 100 are left out: that marks a voice
cloned in our own ElevenLabs account (e.g. "Sir Miller"), which other
accounts cannot use. `--include-own` keeps them.

A language that already has a list is skipped, so the hand-edited lists
are never replaced by accident. `--overwrite` redrafts them; name the
languages with it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VOICES = ROOT / "voices"
REPORTS = ROOT / "out" / "tests"

sys.path.insert(0, str(ROOT))
from ancient_language_tts import languages  # noqa: E402

TOP = 10
GENDERS = ("male", "female")
OWN_VOICE_POPULARITY = 100


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("languages", nargs="*", help="ancient language codes (default: all)")
    parser.add_argument("--include-own", action="store_true", help="keep voices cloned in our own account")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace lists that exist (they are curated by hand: name the languages)")
    args = parser.parse_args()

    codes = [languages.ancient(code).code for code in args.languages] or [item.code for item in languages.ANCIENT]
    for code in codes:
        path = VOICES / f"{code}.json"
        if path.exists() and not args.overwrite:
            print(f"{code}: {path.relative_to(ROOT)} exists, skipped (--overwrite replaces it)")
            continue
        report = _report(code)
        if report is None:
            print(f"{code}: no test report in {REPORTS.relative_to(ROOT)}, skipped")
            continue
        chosen = rank(report, include_own=args.include_own)
        path.write_text(json.dumps(chosen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{code}: {len(chosen)} voices ({report['settings']['target']}) -> {path.relative_to(ROOT)}")
        for voice in chosen:
            pooled = voice["mismatch_pooled"]
            pooled = f"{pooled:.4f}" if pooled is not None else "   -  "
            print(f"    mismatch {voice['mismatch']:.4f}  {voice['gender'] or '?':<6}  "
                  f"pooled {pooled}  popularity {voice['popularity']:6.2f}  {voice['name']}")
    return 0


def rank(report: dict, *, include_own: bool = False) -> list[dict]:
    """The `TOP` lowest-mismatch voices of one pair's test report, best first."""
    target = report["settings"]["target"]
    library = {voice["id"]: voice for voice in _library(target)}
    by_name = {}
    for v in report["by_voice"]:
        if v["name"] in by_name:
            raise ValueError(f"two voices named {v['name']!r} in the {target} report")
        by_name[v["name"]] = v
    tested = []
    for shared in report["by_voice_shared"]["voices"]:
        full = by_name.get(shared["name"])
        if full is None or full.get("id") not in library or shared.get("mismatch_mean") is None:
            continue
        if not include_own and library[full["id"]].get("popularity", 0) >= OWN_VOICE_POPULARITY:
            continue
        tested.append((shared, full))
    if not tested:
        return []
    best = min(max(shared["mismatch_mean"], 1e-6) for shared, _ in tested)

    scored = []
    for shared, full in tested:
        entry = library[full["id"]]
        popularity = float(entry.get("popularity") or 0)
        score = 100 * best / max(shared["mismatch_mean"], 1e-6)
        scored.append({
            "id": entry["id"],
            "name": entry["name"].strip(),
            "gender": _gender(entry),
            "voice_language": target,
            "mismatch": round(shared["mismatch_mean"], 4),
            "mismatch_pooled": full.get("mismatch_pooled"),
            "mismatch_median": full.get("mismatch_median"),
            "mismatch_stdev": shared.get("mismatch_stdev"),
            "popularity": round(popularity, 2),
            "score": round(score, 2),
            "aggregate": round((popularity + score) / 2, 2),
            "description": " ".join(str(entry.get("description") or "").split()),
            "locale": entry.get("locale"),
            "age": entry.get("age"),
            "tags": entry.get("tags") or [],
        })
    scored.sort(key=lambda v: (v["mismatch"], v["mismatch_pooled"] or 0))
    return scored[:TOP]


def _report(code: str) -> dict | None:
    """The test report of `code`'s pair: its default voice language's if there is one, else any."""
    default = languages.ancient(code).default_voice_language
    found = sorted(REPORTS.glob(f"{code}.*.json"), key=lambda p: p.name != f"{code}.{default}.json")
    for path in found:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("by_voice"):
            return report
    return None


def _library(target: str) -> list[dict]:
    raw = (VOICES / f"{target}.json").read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    return json.loads(text)


def _gender(voice: dict) -> str | None:
    if voice.get("gender") in GENDERS:
        return voice["gender"]
    return next((g for g in GENDERS if g in (voice.get("tags") or [])), None)


if __name__ == "__main__":
    raise SystemExit(main())
