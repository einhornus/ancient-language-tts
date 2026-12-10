"""The rule engines against the LLM pipeline, scored by character error rate.

    pytest tests/test_rules.py      or      python tests/test_rules.py

For every ancient language, on the first SENTENCES sentences of
data/<source>/texts.json, three rule-based conversions are compared with
the LLM pipeline, which is taken as the ground truth:

1. text → IPA            rules `to_ipa(text)`         vs  LLM `to_ipa(text)`
2. IPA → respelling      rules `respell_ipa(LLM IPA)` vs  LLM `respell_ipa(LLM IPA)`
3. text → respelling     rules `respell(text)`        vs  LLM `respell_ipa(LLM IPA)`

Step 2 feeds the LLM's IPA to the rules, so it measures the respelling rules
alone; step 3 is the whole rule path from the spelling.

The distance is the character error rate (CER): the Levenshtein distance
(insertions, deletions, substitutions, each 1) between the rule output and
the LLM output, divided by the length of the LLM output. IPA is compared as
the written line (`ipa_tokens.render`). `pooled` sums the edits over the
sentences and divides by the summed reference length; `mean` is over
sentences.

The LLM answers come only from the cache: the pairs, tier, effort and
sentence count are those of tests/test_<code>.py, so the per-language tests
have already paid for them. A cache miss is not sent to OpenRouter; it is
printed instead (set ALLOW_LLM_CALLS to pay for missing answers).

Nothing is asserted: the results are printed and written to
out/tests/rules.<source>.<target>.json.
"""

from __future__ import annotations

import json
import statistics
from contextlib import contextmanager
from typing import Any, Iterator

import ancient_language_tts as alt
from ancient_language_tts import rule_based
from ancient_language_tts.llm import client

from harness import OUT, _rounded, load_texts

SENTENCES = 10            # the first N sentences of data/<source>/texts.json
TIER = "high"             # must match tests/test_<code>.py, or the cache misses
EFFORT = "low"            # must match tests/test_<code>.py, or the cache misses
ALLOW_LLM_CALLS = False   # False: a cache miss is refused and printed, never paid for

STEPS = ("text_to_ipa", "ipa_to_respelling", "text_to_respelling")


# ---------------------------------------------------------------- tests
# (source, target) as in tests/test_<code>.py: those pairs' answers are cached.


def test_ang():
    run("ang", "nl")


def test_eme():
    run("eme", "en")


def test_enm():
    run("enm", "nl")


def test_gem_pro():
    run("gem-pro", "nl")


def test_grc():
    run("grc", "el")


def test_ine_pro():
    run("ine-pro", "uk")


def test_lat_ecc():
    run("lat-ecc", "it")


def test_sla_pro():
    run("sla-pro", "uk")


# ---------------------------------------------------------------- run


def run(source: str, target: str) -> dict:
    """Compare the rules with the LLM on one pair, print the report, and write it."""
    texts = load_texts(source, SENTENCES)
    with cache_only() as misses:
        rows = [compare(source, target, i, text) for i, text in enumerate(texts)]
    report = {
        "settings": {"source": source, "target": target, "sentences": len(rows),
                     "tier": TIER, "effort": EFFORT, "ground_truth": "llm"},
        "overall": {step: summarize(rows, step) for step in STEPS},
        "rule_targets": rule_based.engine(source).targets(),
        "invalid_rule_ipa": [
            {"index": r["index"], "error": r["text_to_ipa"]["invalid"]}
            for r in rows if "invalid" in r.get("text_to_ipa", {})
        ],
        "llm_cache_misses": misses,
        "sentences": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"rules.{source}.{target}.json"
    path.write_text(json.dumps(_rounded(report), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_report(report)
    print(f"\nreport: {path}")
    return report


# ---------------------------------------------------------------- distance


def levenshtein(a: str, b: str) -> int:
    """Edits (insert, delete, substitute) that turn `a` into `b`."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,               # delete ca
                current[j - 1] + 1,            # insert cb
                previous[j - 1] + (ca != cb),  # substitute
            ))
        previous = current
    return previous[-1]


def cer(hypothesis: str, reference: str) -> float:
    """Character error rate of `hypothesis` against `reference`."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return levenshtein(hypothesis, reference) / len(reference)


# ---------------------------------------------------------------- LLM, cache only


class NotCached(RuntimeError):
    pass


@contextmanager
def cache_only() -> Iterator[list[str]]:
    """Answer LLM calls from the cache only; yield the list of misses.

    `client.ask` swallows a model's failure and tries the next one, and the
    ensemble keeps the first line when a rewrite fails, so a miss would not
    always raise. Every miss is recorded here and printed with the report.
    """
    misses: list[str] = []
    if ALLOW_LLM_CALLS:
        yield misses
        return

    def refuse(model: str, output_type: Any, *args: Any, **kwargs: Any) -> Any:
        misses.append(f"{model} → {output_type.__name__}")
        raise NotCached(f"{model}: answer not cached, and ALLOW_LLM_CALLS is off")

    original = client._agent
    client._agent = refuse
    try:
        yield misses
    finally:
        client._agent = original


# ---------------------------------------------------------------- comparison


def compare(source: str, target: str, index: int, text: str) -> dict:
    """One sentence: the LLM and rule outputs of each step, and their CER."""
    row: dict[str, Any] = {"index": index, "text": text}
    # The LLM path exactly as harness._transcribe calls it, so it hits the cache.
    try:
        pieces = alt.to_ipa(text, source, method="llm", tier=TIER, effort=EFFORT)
        llm_ipa = alt.ipa_tokens.render(alt.chunks.join_ipa(pieces))
        llm_respelling = alt.respell_ipa(pieces, source, target, method="llm", tier=TIER, effort=EFFORT)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row

    rule_ipa, invalid = rule_ipa_line(text, source)
    row["text_to_ipa"] = score(rule_ipa, llm_ipa)
    if invalid:
        row["text_to_ipa"]["invalid"] = invalid
    if rule_based.has(source, target):
        row["ipa_to_respelling"] = score(
            alt.respell_ipa(pieces, source, target, method="rules"), llm_respelling)
        row["text_to_respelling"] = score(
            alt.respell(text, source, target, method="rules"), llm_respelling)
    return row


def rule_ipa_line(text: str, source: str) -> tuple[str, str | None]:
    """The rule engine's IPA line, and why it is not valid IPA for `source` (None when it is).

    `alt.to_ipa(method="rules")` raises on a token outside data/<source>/phonemes.json;
    here the raw line is still scored, and the reason is reported.
    """
    line = rule_based.engine(source).to_ipa(text)
    try:
        return alt.ipa_tokens.render(alt.ipa_tokens.parse(line, source)), None
    except alt.ipa_tokens.IpaParseError as exc:
        return line, str(exc)


def score(hypothesis: str, reference: str) -> dict:
    return {
        "llm": reference,
        "rules": hypothesis,
        "edits": levenshtein(hypothesis, reference),
        "length": len(reference),
        "cer": cer(hypothesis, reference),
    }


def summarize(rows: list[dict], step: str) -> dict | None:
    rows = [r for r in rows if step in r]
    if not rows:
        return None
    edits = sum(r[step]["edits"] for r in rows)
    length = sum(r[step]["length"] for r in rows)
    scores = [r[step]["cer"] for r in rows]
    return {
        "sentences": len(rows),
        "cer_pooled": edits / length if length else 0.0,
        "cer_mean": statistics.fmean(scores),
        "cer_median": statistics.median(scores),
        "cer_worst": max(scores),
        "exact": sum(1 for s in scores if s == 0),
        "edits": edits,
        "length": length,
    }


# ---------------------------------------------------------------- output


def print_report(report: dict) -> None:
    s = report["settings"]
    print(f"\n=== rules vs LLM: {s['source']} → {s['target']}  "
          f"({s['sentences']} sentences, tier {s['tier']}, effort {s['effort']}) ===")
    for step in STEPS:
        o = report["overall"][step]
        if o is None:
            print(f"  {step:<20} no rules into {s['target']} "
                  f"(rule targets: {', '.join(report['rule_targets'])})")
            continue
        print(f"  {step:<20} CER pooled {o['cer_pooled']:.3f}  mean {o['cer_mean']:.3f}  "
              f"median {o['cer_median']:.3f}  worst {o['cer_worst']:.3f}  "
              f"exact {o['exact']}/{o['sentences']}")
    if report["llm_cache_misses"]:
        print(f"\n  {len(report['llm_cache_misses'])} LLM answers were not cached and were not "
              f"requested (run tests/test_{s['source'].replace('-', '_')}.py first, "
              f"or set ALLOW_LLM_CALLS):")
        for miss in report["llm_cache_misses"]:
            print(f"    {miss}")
    if report["invalid_rule_ipa"]:
        print(f"\n  the rule IPA of {len(report['invalid_rule_ipa'])} sentences has tokens "
              f"outside data/{s['source']}/phonemes.json")
    for row in report["sentences"]:
        print(f"\n  #{row['index'] + 1}  {row['text']}")
        if "error" in row:
            print(f"    ERROR  {row['error']}")
            continue
        for step in STEPS:
            if step not in row:
                continue
            r = row[step]
            print(f"    {step:<20} {r['cer']:.3f}")
            print(f"      llm    {r['llm']}")
            print(f"      rules  {r['rules']}")
            if "invalid" in r:
                print(f"      INVALID  {r['invalid']}")


if __name__ == "__main__":
    for test in (test_ang, test_eme, test_enm, test_gem_pro, test_grc,
                 test_ine_pro, test_lat_ecc, test_sla_pro):
        test()
