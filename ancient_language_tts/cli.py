"""Command line. One subcommand per step of the pipeline, and `say` for all of them.

    ancient-language-tts say "Arma virumque cano" -l lat-ecc -o out/arma.mp3
    ancient-language-tts say "Arma virumque cano" -l lat-ecc -o out/arma.mp3 --attempts 3
    ancient-language-tts translate "I sing of war and of a man" -l lat-ecc --from en
    ancient-language-tts normalize "Arma uirumque cano" -l lat-ecc
    ancient-language-tts ipa "Arma virumque cano" -l lat-ecc
    ancient-language-tts respell "Caesar" -l lat-ecc -m it --rules
    ancient-language-tts respell-ipa "ˈpʰi.los" -l grc -m el
    ancient-language-tts speak "Cèssar" -m it -o out/caesar.mp3
    ancient-language-tts languages
    ancient-language-tts check "ˈar.ma viˈrum.kʷɛ ˈka.nɔ" out/arma.mp3 -l lat-ecc
    ancient-language-tts prompt respell -l lat-ecc -m it

`-l/--language` is the ancient language and `-m/--voice-language` the
modern language the voice reads in (default: the language's own). A text
argument that is a path to a .txt or .md file is read as UTF-8, `-` reads
standard input, and anything else is the text itself. The nearest `.env` at
or above the current folder is read, so the two keys can live there.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from . import api, chunks, ipa_tokens, languages
from .config import EFFORTS, TIERS


def _load_text(value: str) -> str:
    if value == "-":
        return sys.stdin.read()
    path = Path(value)
    looks_like_path = path.suffix.lower() in {".txt", ".md"} or value.startswith(("./", ".\\", "/", "\\"))
    if path.is_file():
        return path.read_text(encoding="utf-8-sig")
    if looks_like_path or (path.suffix.lower() in {".txt", ".md"} and not path.exists()):
        raise ValueError(f"no such file: {path}")
    return value


def _dump(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _cache_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {"cache_dir": args.cache_dir, "cache": False if args.no_cache else None}


def _llm_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "tier": args.tier,
        "effort": args.effort,
        "openrouter_api_key": args.openrouter_key,
        "models": args.models,
        "max_chars": args.max_chars,
        **_cache_settings(args),
    }


def _speech_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "voice": args.voice,
        "seed": args.seed,
        "elevenlabs_api_key": args.elevenlabs_key,
        "elevenlabs_model": args.elevenlabs_model,
        **_cache_settings(args),
    }


# ---------------------------------------------------------------- commands


def _say(args: argparse.Namespace) -> int:
    reading = api.say(
        _load_text(args.text),
        args.language,
        args.voice_language,
        method=args.method,
        output=args.out,
        attempts_count=args.attempts_count,
        **{**_llm_settings(args), **_speech_settings(args)},
    )
    if args.json:
        payload: dict[str, Any] = {
            "text": reading.text,
            "language": reading.language,
            "voice_language": reading.voice_language,
            "method": reading.method,
            "ipa": str(reading.ipa),
            "respelling": reading.respelling,
            "path": args.out,
            "bytes": len(reading.audio),
        }
        if reading.report is not None:
            payload["report"] = reading.report.as_dict()
            payload["takes"] = [{"seed": t.seed, "mismatch": t.report.mismatch} for t in reading.takes]
        _dump(payload)
    else:
        print(f"ipa         {reading.ipa}")
        print(f"respelling  {reading.respelling}")
        print(f"audio       {args.out} ({len(reading.audio)} bytes)")
        if reading.report is not None:
            best = next(t for t in reading.takes if t.audio is reading.audio)
            scores = ", ".join(f"{t.report.mismatch:.3f}" for t in reading.takes)
            print(f"heard       {reading.report.heard}")
            print(f"mismatch    {reading.report.mismatch:.3f} (seed {best.seed}; takes: {scores})")
    return 0


def _translate(args: argparse.Namespace) -> int:
    print(api.translate(_load_text(args.text), args.language, written_in=args.written_in, **_llm_settings(args)))
    return 0


def _normalize(args: argparse.Namespace) -> int:
    print(api.normalize(_load_text(args.text), args.language, **_llm_settings(args)))
    return 0


def _ipa(args: argparse.Namespace) -> int:
    ipa = api.to_ipa(_load_text(args.text), args.language, method=args.method, **_llm_settings(args))
    if args.format == "chunks":
        print(json.dumps(ipa, ensure_ascii=False))
    elif args.format == "tokens":
        print(json.dumps(ipa.tokens, ensure_ascii=False))
    else:
        print(ipa)
    return 0


def _respell(args: argparse.Namespace) -> int:
    print(api.respell(
        _load_text(args.text), args.language, args.voice_language, method=args.method, **_llm_settings(args)
    ))
    return 0


def _respell_ipa(args: argparse.Namespace) -> int:
    print(api.respell_ipa(
        _ipa_chunks(args), args.language, args.voice_language, method=args.method, **_llm_settings(args)
    ))
    return 0


def _ipa_chunks(args: argparse.Namespace) -> list[chunks.Chunk]:
    """The chunks `ipa --format chunks` printed, or chunks cut from an IPA line and `--text`."""
    loaded = _load_text(args.ipa)
    if loaded.lstrip().startswith("["):
        try:
            data = json.loads(loaded)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, list) and data and all(isinstance(item, dict) for item in data):
            return chunks.ensure(data)
    tokens = ipa_tokens.parse(loaded, args.language)
    text = _load_text(args.text) if args.text else ""
    pieces, aligned = chunks.from_ipa(tokens, text)
    if text.strip() and not aligned:
        if len(pieces) > 1:
            logging.getLogger("ancient_language_tts").warning(
                "--text and the IPA have different sentences; the pieces are "
                "respelled without the text. Pass the chunks `ipa --format chunks` prints instead."
            )
        else:
            pieces = [{"text": text.strip(), "ipa": tokens}]
    return pieces or [{"text": text.strip(), "ipa": tokens}]


def _speak(args: argparse.Namespace) -> int:
    audio = api.speak(_load_text(args.text), args.voice_language, output=args.out, **_speech_settings(args))
    _dump({"path": args.out, "bytes": len(audio), "voice_language": languages.modern(args.voice_language).code})
    return 0


def _check(args: argparse.Namespace) -> int:
    report = api.check(_ipa_chunks(args), args.audio, args.language)
    if args.json:
        _dump(report.as_dict())
    else:
        print(report)
    return 0


def _languages(args: argparse.Namespace) -> int:
    if args.json:
        _dump({
            "languages": [
                {
                    **item.as_dict(),
                    "default_voice_language": item.default_voice_language,
                    "voice_languages": item.voice_languages,
                    "rule_voice_languages": item.rule_voice_languages,
                }
                for item in languages.ANCIENT
            ],
            "voice_languages": [item.as_dict() for item in languages.MODERN],
        })
        return 0
    print("languages")
    for item in languages.ANCIENT:
        have = ", ".join(item.voice_languages) or "(none)"
        ruled = ", ".join(item.rule_voice_languages) or "(none)"
        print(
            f"  {item.code:<10} {item.name:<24} {item.era:<44} "
            f"voice: {item.default_voice_language:<4} llm: {have:<8} rules: {ruled}"
        )
    print("voice languages")
    for item in languages.MODERN:
        print(f"  {item.code:<10} {item.name:<24} voice: {item.voice_name} ({item.voice_id})")
    return 0


def _prompt(args: argparse.Namespace) -> int:
    print(api.prompt(args.step, args.language, args.voice_language))
    return 0


# ---------------------------------------------------------------- parser


def _options() -> dict[str, argparse.ArgumentParser]:
    """Option groups shared by the subcommands, as parent parsers."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-v", "--verbose", action="count", default=argparse.SUPPRESS,
        help="-v for each step, -vv for every prompt",
    )

    language = argparse.ArgumentParser(add_help=False)
    language.add_argument("-l", "--language", required=True, help="ancient language: a code (lat-ecc) or a name")

    voice_language = argparse.ArgumentParser(add_help=False)
    voice_language.add_argument(
        "-m", "--voice-language", help="modern language the voice reads in (default: the language's own)"
    )

    method = argparse.ArgumentParser(add_help=False)
    method.add_argument(
        "--rules", dest="method", action="store_const", const="rules", default="llm",
        help="use the deterministic rule engine: no LLM calls",
    )

    cache = argparse.ArgumentParser(add_help=False)
    cache.add_argument("--cache-dir", help="answer and audio cache (default .cache/ancient-language-tts)")
    cache.add_argument("--no-cache", action="store_true", help="ignore and do not write the caches")

    llm = argparse.ArgumentParser(add_help=False)
    group = llm.add_argument_group("LLM")
    group.add_argument("--tier", choices=TIERS, help="LLM cost tier (default high)")
    group.add_argument(
        "--effort",
        choices=EFFORTS,
        help="how the tier is used (default ultra): ultra (every model, improve, cross-score), high "
        "(every model, improve, first model scores), medium (every model, first model scores), low "
        "(first model, improve), basic (first model only)",
    )
    group.add_argument("--models", help="comma-separated OpenRouter LLM ids, replacing the tier list")
    group.add_argument("--openrouter-key", help="OpenRouter key (default: OPENROUTER_API_KEY)")
    group.add_argument("--max-chars", type=int, help="source characters one IPA call may see (default 1000)")

    speech = argparse.ArgumentParser(add_help=False)
    group = speech.add_argument_group("speech")
    group.add_argument("--voice", help="ElevenLabs voice id (default: the voice language's voice)")
    group.add_argument("--seed", type=int, help="best-effort repeatable take, 0 to 4294967295")
    group.add_argument("--elevenlabs-key", help="ElevenLabs key (default: ELEVENLABS_API_KEY)")
    group.add_argument("--elevenlabs-model", help="ElevenLabs model (default eleven_v4)")

    return {
        "common": common,
        "language": language,
        "voice_language": voice_language,
        "method": method,
        "cache": cache,
        "llm": llm,
        "speech": speech,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ancient-language-tts",
        description="Text-to-speech for ancient languages, through a modern voice.",
    )
    parser.add_argument("-v", "--verbose", action="count", default=0, help="-v for each step, -vv for every prompt")
    sub = parser.add_subparsers(dest="command", required=True)
    o = _options()
    text_help = "the passage, a UTF-8 .txt file, or - for standard input"

    p = sub.add_parser(
        "say", help="ancient text → IPA → respelling → audio, in one go",
        parents=[o["common"], o["language"], o["voice_language"], o["method"], o["llm"], o["speech"], o["cache"]],
    )
    p.add_argument("text", help=text_help)
    p.add_argument("-o", "--out", required=True, help="audio file to write")
    p.add_argument(
        "--attempts", dest="attempts_count", type=int, metavar="N",
        help="speak N takes, hear each back, keep the one closest to the IPA (needs the [check] extra)",
    )
    p.add_argument("--json", action="store_true", help="print the IPA, respelling, and file as JSON")
    p.set_defaults(run=_say)

    p = sub.add_parser(
        "translate", help="modern text → ancient text, transcreated (LLM only)",
        parents=[o["common"], o["language"], o["llm"], o["cache"]],
    )
    p.add_argument("text", help=text_help)
    p.add_argument(
        "--from", dest="written_in",
        help="the passage's language, a code or a name (default: the model identifies it)",
    )
    p.set_defaults(run=_translate)

    p = sub.add_parser(
        "normalize", help="ancient text in any convention → our spelling standard (LLM only)",
        parents=[o["common"], o["language"], o["llm"], o["cache"]],
    )
    p.add_argument("text", help=text_help)
    p.set_defaults(run=_normalize)

    p = sub.add_parser(
        "ipa", help="ancient text → IPA",
        parents=[o["common"], o["language"], o["method"], o["llm"], o["cache"]],
    )
    p.add_argument("text", help=text_help)
    p.add_argument(
        "--format", choices=("line", "tokens", "chunks"), default="line",
        help="line (default), tokens (the token list as JSON), or chunks ({text, ipa} per piece "
        "as JSON, for respell-ipa)",
    )
    p.set_defaults(run=_ipa)

    p = sub.add_parser(
        "respell", help="ancient text → modern spelling",
        parents=[o["common"], o["language"], o["voice_language"], o["method"], o["llm"], o["cache"]],
    )
    p.add_argument("text", help=text_help)
    p.set_defaults(run=_respell)

    p = sub.add_parser(
        "respell-ipa", help="IPA → modern spelling",
        parents=[o["common"], o["language"], o["voice_language"], o["method"], o["llm"], o["cache"]],
    )
    p.add_argument("ipa", help="the IPA line, the JSON `ipa --format chunks` prints, a UTF-8 file of either, or -")
    p.add_argument("--text", help="the original passage, for word boundaries")
    p.set_defaults(run=_respell_ipa)

    p = sub.add_parser(
        "speak", help="speak text that is already in a modern spelling",
        parents=[o["common"], o["speech"], o["cache"]],
    )
    p.add_argument("text", help="the modern-language spelling, a UTF-8 .txt file, or -")
    p.add_argument("-m", "--voice-language", required=True, help="modern language of the spelling, e.g. it")
    p.add_argument("-o", "--out", required=True, help="audio file to write")
    p.set_defaults(run=_speak)

    p = sub.add_parser(
        "check", help="hear an audio file and compare it with the IPA it should say (needs [check])",
        parents=[o["common"], o["language"]],
    )
    p.add_argument("ipa", help="the IPA line, the JSON `ipa --format chunks` prints, a UTF-8 file of either, or -")
    p.add_argument("audio", help="the audio file to hear")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.set_defaults(run=_check, text=None)

    p = sub.add_parser("languages", help="list the languages, voice languages, and bundled pairs",
                       parents=[o["common"]])
    p.add_argument("--json", action="store_true", help="print the list as JSON")
    p.set_defaults(run=_languages)

    p = sub.add_parser(
        "prompt", help="print the system prompt of one LLM step",
        parents=[o["common"], o["language"], o["voice_language"]],
    )
    p.add_argument("step", nargs="?", choices=api.PROMPT_STEPS, default="ipa",
                   help="ipa (default), respell, or normalize")
    p.set_defaults(run=_prompt)
    return parser


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass
    args = build_parser().parse_args(argv)
    level = logging.WARNING
    if args.verbose == 1:
        level = logging.INFO
    elif args.verbose >= 2:
        level = logging.DEBUG
    logging.basicConfig(level=level, format="%(message)s", stream=sys.stderr)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("pydantic_ai").setLevel(logging.WARNING)
    try:
        return args.run(args)
    except (RuntimeError, ValueError, ImportError, OSError) as exc:
        print(f"ancient-language-tts: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
